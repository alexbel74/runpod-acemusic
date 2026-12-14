"""
RunPod GPU Serverless Handler for ACE Music v1 Flash (serverless/acemusic/handler.py).

Supports both:
  - Instrumental BGM generation for Reels (duration=35, lyrics="[Instrumental]")
  - Full vocal songs in 30 languages including Russian (duration=None for natural outro)

Uses /runpod-volume/acemusic_data when a RunPod Network Volume is attached so the
~8.6 GB weights download once and persist across cold starts.

Input JSON:
  - action: "health" | "generate" (default "generate")
  - prompt: str (style / instruments / mood / tempo)
  - lyrics: str (optional; omit or "[Instrumental]" for pure BGM)
  - duration: int | None (optional seconds, max 600; omit for natural song ending)
  - format: "mp3" | "flac" | "wav" (default "mp3")
  - seed: int | None (optional)
  - upload_url: str | None (optional S3 presigned PUT URL)

Output JSON:
  { "status": "ok", "audio_base64": "..." | "uploaded": true, "meta": { ... } }
"""

from __future__ import annotations

import base64
import os
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict

import requests
import runpod

ACE_BIN = "/root/.local/bin/acemusic"
_INIT_LOCK = threading.Lock()
_SERVICE_READY = False


def _configure_storage_env() -> Dict[str, str]:
    env = dict(os.environ)
    vol = Path("/runpod-volume")
    if vol.exists() and vol.is_dir():
        data_dir = vol / "acemusic_data"
        cache_dir = vol / "acemusic_cache"
        data_dir.mkdir(parents=True, exist_ok=True)
        cache_dir.mkdir(parents=True, exist_ok=True)
        env["XDG_DATA_HOME"] = str(data_dir)
        env["XDG_CACHE_HOME"] = str(cache_dir)
    return env


def _ensure_service_ready() -> Dict[str, str]:
    global _SERVICE_READY
    env = _configure_storage_env()
    with _INIT_LOCK:
        if _SERVICE_READY:
            # Verify resident service is still alive
            chk = subprocess.run([ACE_BIN, "ps"], env=env, capture_output=True, text=True, timeout=15)
            if chk.returncode == 0 and "No ACE Music service" not in (chk.stdout + chk.stderr):
                return env
            _SERVICE_READY = False

        print("[acemusic] Ensuring Python/vLLM GPU runtime is set up on volume...", flush=True)
        su = subprocess.run([ACE_BIN, "setup"], env=env, capture_output=True, text=True, timeout=600)
        if su.returncode != 0:
            raise RuntimeError(f"acemusic setup failed:\n{(su.stdout + su.stderr)[-1200:]}")

        print("[acemusic] Ensuring models are downloaded...", flush=True)
        dl = subprocess.run([ACE_BIN, "download"], env=env, capture_output=True, text=True, timeout=900)
        if dl.returncode != 0:
            print(f"[acemusic] download output: {(dl.stdout + dl.stderr)[-800:]}", flush=True)

        print("[acemusic] Starting resident GPU service...", flush=True)
        t0 = time.time()
        st = subprocess.run([ACE_BIN, "service", "start"], env=env, capture_output=True, text=True, timeout=600)
        print(f"[acemusic] service start rc={st.returncode} in {time.time() - t0:.1f}s", flush=True)
        if st.returncode != 0:
            raise RuntimeError(f"acemusic service start failed:\n{(st.stdout + st.stderr)[-1200:]}")
        _SERVICE_READY = True
        return env


def handler(job: Dict[str, Any]) -> Dict[str, Any]:
    t_start = time.time()
    inp = job.get("input") or {}
    action = str(inp.get("action") or "generate").lower()

    if action == "health":
        ver = subprocess.check_output([ACE_BIN, "--version"], text=True, timeout=15).strip()
        return {"status": "ok", "version": ver, "volume": Path("/runpod-volume").exists()}

    prompt = str(inp.get("prompt") or "").strip()
    if not prompt:
        return {"status": "error", "error": "Missing required 'prompt'"}

    lyrics = inp.get("lyrics")
    duration = inp.get("duration")
    fmt = str(inp.get("format") or "mp3").lower().lstrip(".")
    if fmt not in ("mp3", "flac", "wav"):
        fmt = "mp3"
    seed = inp.get("seed")
    upload_url = inp.get("upload_url")

    env = _ensure_service_ready()

    with tempfile.TemporaryDirectory(prefix="acemusic_job_") as tmp:
        tmp_dir = Path(tmp)
        out_audio = tmp_dir / f"track.{fmt}"
        cmd = [ACE_BIN, "run", prompt, "-o", str(out_audio)]
        if lyrics is not None and str(lyrics).strip():
            lyr_path = tmp_dir / "lyrics.txt"
            lyr_path.write_text(str(lyrics), encoding="utf-8")
            cmd.extend(["--lyrics-file", str(lyr_path)])
        if duration is not None:
            dur_int = max(10, min(600, int(duration)))
            cmd.extend(["--duration", str(dur_int)])
        if seed is not None:
            cmd.extend(["--seed", str(int(seed))])

        t_gen = time.time()
        print(f"[acemusic] Running: {prompt[:90]} | duration={duration} | fmt={fmt}", flush=True)
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=360)
        if proc.returncode != 0 or not out_audio.exists():
            tail = ((proc.stdout or "") + "\n" + (proc.stderr or ""))[-1200:]
            raise RuntimeError(f"acemusic run failed (rc={proc.returncode}):\n{tail}")
        gen_sec = round(time.time() - t_gen, 2)

        # Probe actual audio duration
        try:
            dur_out = subprocess.check_output(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(out_audio)],
                text=True,
                timeout=20,
            ).strip()
            actual_dur = round(float(dur_out), 2)
        except Exception:
            actual_dur = float(duration or 0)

        size_kb = round(out_audio.stat().st_size / 1024.0, 1)
        meta = {
            "gen_sec": gen_sec,
            "total_sec": round(time.time() - t_start, 2),
            "duration_sec": actual_dur,
            "format": fmt,
            "size_kb": size_kb,
        }

        if upload_url:
            ctype = "audio/mpeg" if fmt == "mp3" else ("audio/flac" if fmt == "flac" else "audio/wav")
            with out_audio.open("rb") as f:
                r = requests.put(upload_url, data=f, headers={"Content-Type": ctype}, timeout=(10, 60))
                r.raise_for_status()
            return {"status": "ok", "uploaded": True, "meta": meta}

        return {
            "status": "ok",
            "audio_base64": base64.b64encode(out_audio.read_bytes()).decode("ascii"),
            "meta": meta,
        }


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
