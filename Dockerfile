# syntax=docker/dockerfile:1
# One image for web + worker. Code only: models and data arrive
# through volumes (see compose.yaml), so this image never contains
# recordings or model weights.
#
# Base is Ubuntu 24.04 (Python 3.12, ffmpeg 6.1) on purpose: the
# pipeline shells out to ffmpeg/ffprobe and its filters, so version
# parity matters more than image size.

FROM ubuntu:24.04 AS base

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PATH="/opt/venv/bin:$PATH" \
    CUDA_VISIBLE_DEVICES="" \
    HF_HUB_OFFLINE=1 \
    TOKENIZERS_PARALLELISM=false

ARG APT_MIRROR=
RUN if [ -n "$APT_MIRROR" ]; then sed -i "s|http://archive.ubuntu.com/ubuntu|$APT_MIRROR|g; s|http://security.ubuntu.com/ubuntu|$APT_MIRROR|g" /etc/apt/sources.list.d/ubuntu.sources; fi \
 && apt-get update \
 && apt-get install -y --no-install-recommends \
      python3 python3-venv ca-certificates \
      ffmpeg libgomp1 libsndfile1 \
 && rm -rf /var/lib/apt/lists/* \
 && python3 -m venv /opt/venv

# ---- dependency layer (the expensive one; keep it above the code copy) ----
# torch/torchaudio are the +cpu builds, which only exist on the
# PyTorch CPU index; without it pip would pull the CUDA wheels or
# fail outright.
FROM base AS deps
ARG PIP_INDEX_URL=https://pypi.org/simple
ENV PIP_INDEX_URL=${PIP_INDEX_URL}
WORKDIR /app
COPY requirements.lock.txt requirements-web.txt requirements-constraints.txt ./
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install \
      --extra-index-url https://download.pytorch.org/whl/cpu \
      -c requirements-constraints.txt \
      -r requirements.lock.txt \
      -r requirements-web.txt

# ---- runtime ----
FROM deps AS runtime
ARG UID=10001
ARG GID=10001
RUN groupadd -g "$GID" app && useradd -u "$UID" -g "$GID" -M -s /bin/false app

WORKDIR /app
COPY voiceprint/ voiceprint/
COPY scripts/ scripts/
COPY README.md LICENSE THIRD_PARTY_NOTICES.md ./
# COPY keeps the modes from your checkout. A clone under a tight umask
# (027 and friends) gives 640 files, and the container user then can't
# read its own code. Make the code readable no matter how it arrived.
RUN chmod -R a+rX /app/voiceprint /app/scripts /app/README.md /app/LICENSE /app/THIRD_PARTY_NOTICES.md

# Mount points must exist and be writable where the app writes:
# .runtime (database, audio, queues) and .cache (model caches).
# models/ is mounted read-only; scripts/download-models.py fills it.
RUN mkdir -p /app/.runtime/tmp /app/.runtime/processing \
             /app/models /app/.cache \
 && chown -R "$UID:$GID" /app/.runtime /app/.cache

USER ${UID}:${GID}
EXPOSE 8653
# No default command on purpose: Compose picks web or worker.
