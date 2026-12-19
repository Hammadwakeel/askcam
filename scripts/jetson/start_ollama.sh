#!/usr/bin/env bash
# Start the pinned Ollama container on a Jetson (JetPack 6 / L4T R36) with safe memory settings.
#   LLAMA_ARG_CACHE_RAM=0  disables llama-server's RAM prompt cache. Ollama 0.40 runs llama-server as
#                          its runner; with the default cache every distinct image prompt kept ~125 MB
#                          of KV state, and 18 requests exhausted the 8 GB board (see results/README).
#   --memory 5g            caps host-side memory of the container.
set -euo pipefail
IMAGE="ollama/ollama@sha256:f9a92abdf334d4b28a0f4549ba42b155382ed8cfb154e9a88411daa61fad8c60"  # 0.40.24
ROOT="${ASKCAM_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"  # repo root (not $HOME: this runs under sudo)
mkdir -p "$ROOT/models/ollama"
docker rm -f askcam-ollama >/dev/null 2>&1 || true
docker run -d --name askcam-ollama --runtime nvidia --memory 5g --memory-swap 5g \
  -e NVIDIA_VISIBLE_DEVICES=all -e OLLAMA_NUM_PARALLEL=1 -e OLLAMA_MAX_LOADED_MODELS=1 \
  -e OLLAMA_KEEP_ALIVE=10m -e LLAMA_ARG_CACHE_RAM=0 \
  -p 127.0.0.1:11434:11434 -v "$ROOT/models/ollama:/root/.ollama" "$IMAGE"
for i in $(seq 1 30); do curl -sf localhost:11434/api/version && break; sleep 1; done
echo
