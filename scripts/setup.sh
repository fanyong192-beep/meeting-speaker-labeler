#!/bin/sh
# First-run setup: create ./data with the right owner and a .env that
# runs the containers as you. Without this, Docker creates ./data as
# root and the container user cannot write to it.
set -eu
cd "$(dirname "$0")/.."

# tmp/ especially: gunicorn wants it before the app gets a chance to
# create it, and the volume mount hides the copy inside the image.
mkdir -p data/runtime/tmp data/runtime/processing data/runtime/originals data/models data/cache

if [ -f .env ]; then
    echo ".env already exists; leaving it alone."
else
    sed -e "s/^VOICEPRINT_UID=.*/VOICEPRINT_UID=$(id -u)/" \
        -e "s/^VOICEPRINT_GID=.*/VOICEPRINT_GID=$(id -g)/" \
        .env.example > .env
    chmod 600 .env
    echo "Wrote .env (containers will run as $(id -u):$(id -g), port on 127.0.0.1:8653)."
fi

echo "Next:"
echo "  python3 scripts/download-models.py --accept-model-licenses"
echo "  docker compose up -d --build"
echo "Then open http://127.0.0.1:8653"
