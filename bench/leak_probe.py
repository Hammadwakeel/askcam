"""Memory-growth probe for an Ollama VLM on Jetson, with a safety guard.

Sends N image requests (distinct images) and records, after each request, MemAvailable, swap used
and the RSS of the Ollama runner process. Aborts (and unloads the model) as soon as MemAvailable
drops below --min-avail-mb or swap grows by more than --max-swap-growth-mb, so a leaking runtime
cannot exhaust the shared CPU/GPU memory of the board.

    python3 bench/leak_probe.py --model qwen3-vl:2b-instruct -n 30 --out results/raw/leak
"""

from __future__ import annotations

import argparse
import base64
import json
import subprocess
import time
import urllib.request
from pathlib import Path


def meminfo() -> dict:
    d = {}
    for line in open("/proc/meminfo"):
        k, v = line.split(":")
        d[k] = int(v.split()[0]) // 1024
    return {
        "avail_mb": d["MemAvailable"],
        "swap_used_mb": d["SwapTotal"] - d["SwapFree"],
        "nvmap_mb": d.get("NvMapMemUsed"),
    }


def runner_rss_mb() -> int | None:
    out = subprocess.run(["ps", "-eo", "rss,args"], capture_output=True, text=True).stdout
    rss = [int(line.split()[0]) for line in out.splitlines()[1:] if "ollama runner" in line]
    return sum(rss) // 1024 if rss else None


def post(url, body, timeout=600):
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:11434")
    ap.add_argument("--eval", default="bench/vqa_eval_60.json")
    ap.add_argument("--images", default="data/vqa_images")
    ap.add_argument("-n", type=int, default=30)
    ap.add_argument("--num-predict", type=int, default=16)
    ap.add_argument("--min-avail-mb", type=int, default=1000)
    ap.add_argument("--max-swap-growth-mb", type=int, default=300)
    ap.add_argument("--out", default="results/raw/leak")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    items = json.loads(Path(args.eval).read_text())["items"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = args.model.replace(":", "_").replace("/", "_") + (f"_{args.tag}" if args.tag else "")
    log = open(out / f"{tag}.leak.jsonl", "w")
    base = meminfo()
    post(f"{args.url}/api/generate", {"model": args.model, "prompt": "", "keep_alive": "10m"})
    loaded = meminfo()
    rec = {"i": -1, "stage": "loaded", **loaded, "runner_rss_mb": runner_rss_mb(), "baseline": base}
    log.write(json.dumps(rec) + "\n")
    print(rec, flush=True)
    aborted = None
    for i in range(args.n):
        it = items[i % len(items)]
        img = base64.b64encode((Path(args.images) / f"{it['image_id']}.jpg").read_bytes()).decode()
        t0 = time.perf_counter()
        r = post(
            f"{args.url}/api/chat",
            {
                "model": args.model,
                "stream": False,
                "keep_alive": "10m",
                "messages": [
                    {"role": "user", "content": it["question"] + "\nAnswer with one word.", "images": [img]}
                ],
                "options": {"temperature": 0, "seed": 0, "num_predict": args.num_predict, "num_ctx": 4096},
            },
        )
        m = meminfo()
        rec = {
            "i": i,
            "total_s": round(time.perf_counter() - t0, 3),
            **m,
            "runner_rss_mb": runner_rss_mb(),
            "prompt_tokens": r.get("prompt_eval_count"),
            "answer": r.get("message", {}).get("content", "")[:40],
        }
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(rec, flush=True)
        if m["avail_mb"] < args.min_avail_mb:
            aborted = f"MemAvailable {m['avail_mb']} MB < {args.min_avail_mb} MB"
        elif m["swap_used_mb"] - base["swap_used_mb"] > args.max_swap_growth_mb:
            aborted = f"swap grew {m['swap_used_mb'] - base['swap_used_mb']} MB"
        if aborted:
            break
    post(f"{args.url}/api/generate", {"model": args.model, "keep_alive": 0})
    time.sleep(3)
    end = meminfo()
    summary = {
        "model": args.model,
        "tag": args.tag,
        "requests": i + 1,
        "aborted": aborted,
        "baseline": base,
        "after_load": loaded,
        "after_unload": end,
    }
    log.write(json.dumps({"summary": summary}) + "\n")
    log.close()
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
