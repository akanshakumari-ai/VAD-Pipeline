ARG PYTHON_VERSION=3.11

# ---------------------------------------------------------------------------
# Stage 1: Build virtual environment with CPU-only PyTorch & dependencies
# ---------------------------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim AS builder

ARG INSTALL_WHISPER=false

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

RUN python -m venv "${VIRTUAL_ENV}" \
    && pip install --upgrade pip setuptools wheel

# Install CPU-only PyTorch/torchaudio first to avoid pulling multi-GB CUDA wheels
RUN pip install \
    --index-url https://download.pytorch.org/whl/cpu \
    "torch>=2.1.0" \
    "torchaudio>=2.1.0"

# Install remaining runtime dependencies (cached independently of source edits)
RUN pip install \
    "silero-vad>=5.1.2" \
    "numpy>=1.24.0" \
    "onnxruntime>=1.16.0" \
    "soundfile>=0.12.1"

# Optional: local Whisper transcription support (--transcribe / UI checkbox)
RUN if [ "${INSTALL_WHISPER}" = "true" ]; then \
        pip install "faster-whisper>=1.0.0"; \
    fi

WORKDIR /build

# Install the interview-vad package without re-resolving pinned deps
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-deps .

# ---------------------------------------------------------------------------
# Stage 2: Minimal, non-root runtime image
# ---------------------------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim AS runtime

ARG APP_UID=10001
ARG APP_GID=10001

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    APP_HOST=0.0.0.0 \
    APP_PORT=8000 \
    LOG_LEVEL=INFO \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    HF_HOME=/home/appuser/.cache/huggingface \
    TORCH_HOME=/home/appuser/.cache/torch

# Install only required system runtime libraries (ffmpeg includes ffprobe)
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        ffmpeg \
        libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

# Create dedicated non-root user and writable directories (named volume inherits owner)
RUN groupadd --gid "${APP_GID}" appuser \
    && useradd --uid "${APP_UID}" --gid "${APP_GID}" --create-home --shell /usr/sbin/nologin appuser \
    && mkdir -p \
        /app/data/uploads \
        /app/data/reports \
        /home/appuser/.cache/huggingface \
        /home/appuser/.cache/torch \
    && chown -R appuser:appuser /app /home/appuser

COPY --from=builder --chown=appuser:appuser /opt/venv /opt/venv

WORKDIR /app
USER appuser

# Default to ONNX runtime on CPU (faster startup, lower RAM, avoids PyTorch JIT removal)
ENV VAD_USE_ONNX=true

EXPOSE 8000
STOPSIGNAL SIGTERM

HEALTHCHECK --interval=15s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import os, urllib.request; port = os.environ.get('APP_PORT', '8000'); urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=4)"

# Use exec so interview-vad-ui becomes PID 1 and handles SIGTERM gracefully
CMD ["sh", "-c", "if [ \"${VAD_USE_ONNX}\" = \"true\" ]; then exec interview-vad-ui --host \"${APP_HOST}\" --port \"${APP_PORT}\" --log-level \"${LOG_LEVEL}\" --onnx; else exec interview-vad-ui --host \"${APP_HOST}\" --port \"${APP_PORT}\" --log-level \"${LOG_LEVEL}\"; fi"]
