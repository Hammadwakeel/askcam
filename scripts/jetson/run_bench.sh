#!/usr/bin/env bash
# Benchmark every VLM on this Jetson, one model at a time (needs start_ollama.sh first).
#   bash scripts/jetson/run_bench.sh results/raw/$(hostname) qwen3-vl:2b-instruct moondream gemma3:4b
set -uo pipefail
cd "$(dirname "$0")/../.."
DOCKER="docker"; docker info >/dev/null 2>&1 || DOCKER="sudo -n docker"  # run as a normal user
OUT="$1"; shift
mkdir -p "$OUT"
nvpmodel -q > "$OUT/nvpmodel.txt" 2>&1 || true
cat /etc/nv_tegra_release > "$OUT/l4t.txt" 2>&1 || true
for m in "$@"; do
  $DOCKER exec askcam-ollama ollama show "$m" > /dev/null 2>&1 || $DOCKER exec askcam-ollama ollama pull "$m" > /dev/null
  python3 bench/bench_vlm.py --model "$m" --out "$OUT" > "$OUT/$(echo "$m" | tr ':/' '__').stdout.txt" 2>&1
  echo "$m rc=$?" >> "$OUT/done.txt"
done
