FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    PATH=/venv/bin:$PATH HF_HOME=/cache/huggingface G2PW_DIR=/cache/G2PWModel \
    XDG_CACHE_HOME=/cache NUMBA_CACHE_DIR=/cache/numba OMP_NUM_THREADS=2 \
    STATS_FILE_PATH=/state/breezyvoice-stats.json PIP_NO_CACHE_DIR=1
WORKDIR /breezyvoice
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates python3.10-venv ffmpeg libsndfile1 libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && python3.10 -m venv /venv \
    && pip install pip==25.3 setuptools==80.9.0 wheel==0.45.1

COPY requirements-web.txt requirements-server.txt ./
ARG TORCH_VARIANT=cpu
RUN case "$TORCH_VARIANT" in cpu|cu124) ;; *) exit 1 ;; esac \
    && pip install --index-url "https://download.pytorch.org/whl/$TORCH_VARIANT" torch==2.6.0 torchaudio==2.6.0 \
    && pip install --no-build-isolation -r requirements-server.txt \
    && pip check \
    && groupadd -g 10001 breezy && useradd -m -u 10001 -g 10001 breezy \
    && install -d -m 0750 -o breezy -g breezy /cache /state

COPY api.py accounts.py single_inference.py ./
COPY cosyvoice ./cosyvoice
COPY third_party/Matcha-TTS/matcha ./third_party/Matcha-TTS/matcha
COPY utils ./utils
COPY data/example.wav ./data/example.wav
COPY web ./web

USER 10001:10001
RUN python -c "import api, ttsfrd, single_inference, matcha.utils.audio, cosyvoice.flow.decoder, cosyvoice.dataset.processor" \
    && python -c "import api; assert len(api.VOICES) == 6 and all((api.VOICE_DIR / (key + '.wav')).is_file() for key in api.VOICES)"
EXPOSE 8080
CMD ["python", "api.py"]
