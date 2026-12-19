#!/usr/bin/env bash
# Benchmark every VLM on this Jetson, one model at a time (needs start_ollama.sh first).
#   bash scripts/jetson/run_bench.sh results/raw/$(hostname) qwen3-vl:2b-instruct moondream gemma3:4b
set -uo pipefail
OUT="$1"; shift
mkdir -p "$OUT"
nvpmodel -q > "$OUT/nvpmodel.txt" 2>&1 || true
cat /etc/nv_tegra_release > "$OUT/l4t.txt" 2>&1 || true
for m in "$@"; do
  docker exec askcam-ollama ollama pull "$m" > /dev/null
  python3 bench/bench_vlm.py --model "$m" --out "$OUT" > "$OUT/$(echo "$m" | tr ':/' '__').stdout.txt" 2>&1
  echo "$m rc=$?" >> "$OUT/done.txt"
done
