FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PATH="/root/.local/bin:${PATH}" \
    HF_HUB_ENABLE_HF_TRANSFER=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl ca-certificates ffmpeg libsndfile1 python3 python3-pip git unzip xz-utils \
    && rm -rf /var/lib/apt/lists/*

RUN pip3 install --no-cache-dir --upgrade pip && \
    pip3 install --no-cache-dir runpod requests

# Install ACE Music v1 Flash CLI binary + pre-bake its isolated Python/vLLM/PyTorch runtime
RUN curl -fsSL https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/latest/download/install.sh -o /tmp/install_ace.sh && \
    ACEMUSIC_SKIP_DOWNLOAD=1 sh /tmp/install_ace.sh || true && \
    ls -la /root/.local/bin/acemusic && \
    /root/.local/bin/acemusic --version && \
    /root/.local/bin/acemusic setup && \
    rm -f /tmp/install_ace.sh

WORKDIR /app
COPY handler.py /app/handler.py

CMD ["python3", "-u", "/app/handler.py"]
