"""Benchmark one Ollama VLM on a Jetson: latency, decode speed, memory, power and VQA accuracy.

Runs on the Jetson host with the standard library only (no packages installed into system Python),
against an Ollama server in a docker container, while ``tegrastats`` samples every 200 ms.

Phases (all requests: temperature 0, seed 0, num_ctx 4096, streaming):

1. idle      - model unloaded, 8 s of tegrastats -> idle RAM and board power baseline
2. load      - cold load (empty prompt) -> load time
3. warmup    - 2 image requests, discarded
4. vqa       - the 60 eval questions, one image each, "answer with a single word or number",
               num_predict 16 -> accuracy, TTFT with one image
5. caption   - first 10 eval images, "describe this image in detail", num_predict 128
               -> decode tokens/s on longer outputs
6. text      - 3 text-only event-log summaries (what the agent's search_events step sends)

TTFT is measured on the client (request sent -> first non-empty streamed token), so it includes
image decoding, vision encoding and prompt prefill. Decode tokens/s = eval_count / eval_duration
from Ollama. Peak memory = max tegrastats RAM used during phases 2-6 minus the idle baseline (the
iGPU shares system RAM, so this covers weights, KV cache and the vision encoder). Board power =
mean VDD_IN over the vqa+caption phases.

    python3 bench/bench_vlm.py --model qwen3-vl:2b --out results/raw/worker2
"""

from __future__ import annotations

import argparse
import atexit
import base64
import json
import re
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vqa_score import clean_prediction, contains_match, exact_match, vqa_accuracy  # noqa: E402

VQA_PROMPT = "{question}\nAnswer the question using a single word or number."
# "plain" = the bare question (moondream's documented format; it returns an empty answer for VQA_PROMPT)
PROMPTS = {"instruct": VQA_PROMPT, "plain": "{question}"}
CAPTION_PROMPT = "Describe this image in detail."
TEXT_PROMPT = (
    "You are AskCam, a camera assistant. Below is a log of what the camera saw, one line per keyframe, "
    "as [HH:MM:SS] caption (detector counts). Using ONLY this log, answer the question in at most three "
    "sentences and cite the times you rely on in [HH:MM:SS] format.\n\nLog:\n"
    "[10:00:05] An empty loading dock with a closed roller door. \n"
    "[10:00:31] A white delivery truck backs up to the loading dock. (1 truck)\n"
    "[10:00:52] Two workers unload boxes from the truck onto a pallet. (2 person, 1 truck)\n"
    "[10:01:10] A forklift carries a pallet into the warehouse. (1 person)\n"
    "[10:01:40] The dock is empty again; boxes are stacked by the door.\n\n"
    "Question: {q}\nAnswer:"
)
TEXT_QS = [
    "What happened in the last two minutes?",
    "When did the truck arrive?",
    "Is the dock clear now?",
]

RE_RAM = re.compile(r"RAM (\d+)/(\d+)MB")
RE_VDD = re.compile(r"VDD_IN (\d+)mW")
RE_GPU = re.compile(r"GR3D_FREQ (\d+)%")


class Tegrastats:
    """Reads ``tegrastats --interval 200`` in a thread; each sample is tagged with the current phase."""

    def __init__(self, interval_ms: int = 200, log_path: Path | None = None):
        self.samples: list[dict] = []
        self.phase = "start"
        self.log = open(log_path, "w") if log_path else None
        self.proc = subprocess.Popen(
            ["tegrastats", "--interval", str(interval_ms)], stdout=subprocess.PIPE, text=True, bufsize=1
        )
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()
        atexit.register(self.stop)  # the child process would outlive an aborted run otherwise

    def _read(self):
        for line in self.proc.stdout:
            s = {"t": time.time(), "phase": self.phase}
            if m := RE_RAM.search(line):
                s["ram_mb"] = int(m.group(1))
                s["ram_total_mb"] = int(m.group(2))
            if m := RE_VDD.search(line):
                s["vdd_in_mw"] = int(m.group(1))
            if m := RE_GPU.search(line):
                s["gpu_pct"] = int(m.group(1))
            self.samples.append(s)
            if self.log:
                self.log.write(f"{s['t']:.3f} {self.phase} {line}")

    def stop(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            self.proc.wait(timeout=5)
        if self.log and not self.log.closed:
            self.log.close()

    def stat(self, phases, key, fn):
        vals = [s[key] for s in self.samples if s["phase"] in phases and key in s]
        return fn(vals) if vals else None


def post(url: str, body: dict, timeout: float = 600) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def get(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.loads(r.read())


def chat_stream(url: str, model: str, prompt: str, image: bytes | None, num_predict: int) -> dict:
    msg = {"role": "user", "content": prompt}
    if image is not None:
        msg["images"] = [base64.b64encode(image).decode()]
    body = {
        "model": model,
        "messages": [msg],
        "stream": True,
        "keep_alive": "10m",
        "think": False,
        "options": {"temperature": 0, "seed": 0, "num_predict": num_predict, "num_ctx": 4096},
    }
    req = urllib.request.Request(
        f"{url}/api/chat", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    t0 = time.perf_counter()
    ttft = None
    parts, final, thinking = [], {}, ""
    try:
        resp = urllib.request.urlopen(req, timeout=600)
    except urllib.error.HTTPError as e:
        if e.code == 400 and "think" in e.read().decode(errors="ignore"):
            body.pop("think")
            req = urllib.request.Request(
                f"{url}/api/chat",
                data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json"},
            )
            t0 = time.perf_counter()
            resp = urllib.request.urlopen(req, timeout=600)
        else:
            raise
    with resp:
        for line in resp:
            if not line.strip():
                continue
            m = json.loads(line)
            piece = m.get("message", {}).get("content", "")
            thinking += m.get("message", {}).get("thinking", "") or ""
            if piece:
                if ttft is None:
                    ttft = time.perf_counter() - t0
                parts.append(piece)
            if m.get("done"):
                final = m
    total = time.perf_counter() - t0
    ec, ed = final.get("eval_count"), final.get("eval_duration")
    pc, pd = final.get("prompt_eval_count"), final.get("prompt_eval_duration")
    return {
        "text": "".join(parts).strip(),
        "ttft_s": ttft,
        "total_s": total,
        "prompt_tokens": pc,
        "prompt_cached_tokens": final.get("prompt_eval_cached_count"),
        "thinking_chars": len(thinking),
        "prompt_eval_s": pd / 1e9 if pd else None,
        "gen_tokens": ec,
        "decode_s": ed / 1e9 if ed else None,
        "decode_tps": ec / (ed / 1e9) if ec and ed else None,
        "load_s": (final.get("load_duration") or 0) / 1e9,
    }


def mem_available_mb() -> int:
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) // 1024
    return -1


class MemoryGuardError(RuntimeError):
    pass


def guard(min_avail_mb: int) -> None:
    """Abort before the shared CPU/GPU memory runs out (an earlier run exhausted it and reset the board)."""
    avail = mem_available_mb()
    if 0 <= avail < min_avail_mb:
        raise MemoryGuardError(f"MemAvailable {avail} MB < {min_avail_mb} MB")


def pct(vals, q):
    vals = sorted(v for v in vals if v is not None)
    if not vals:
        return None
    k = (len(vals) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(vals) - 1)
    return vals[lo] + (vals[hi] - vals[lo]) * (k - lo)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:11434")
    ap.add_argument("--eval", default="bench/vqa_eval_60.json")
    ap.add_argument("--images", default="data/vqa_images")
    ap.add_argument("--out", default="results/raw")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--caption-n", type=int, default=10)
    ap.add_argument("--min-avail-mb", type=int, default=800)
    ap.add_argument("--prompt-style", choices=sorted(PROMPTS), default="instruct")
    args = ap.parse_args()
    try:
        run(args)
    finally:  # never leave a model resident on a shared board, also after a guard abort or error
        try:
            post(f"{args.url}/api/generate", {"model": args.model, "keep_alive": 0})
        except Exception as e:  # noqa: BLE001
            print(f"unload failed: {e}", file=sys.stderr)


def run(args) -> None:
    host = socket.gethostname()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = args.model.replace(":", "_").replace("/", "_") + (
        "" if args.prompt_style == "instruct" else f"_{args.prompt_style}"
    )
    vqa_prompt = PROMPTS[args.prompt_style]
    spec = json.loads(Path(args.eval).read_text())
    items = spec["items"]
    warm = spec["warmup"]
    if args.limit:
        items = items[: args.limit]
    img = {it["image_id"]: (Path(args.images) / f"{it['image_id']}.jpg").read_bytes() for it in items + warm}
    version = get(f"{args.url}/api/version")["version"]
    nvp = subprocess.run(["nvpmodel", "-q"], capture_output=True, text=True).stdout.strip().splitlines()
    rows_path = out / f"{tag}.requests.jsonl"
    rows = open(rows_path, "w")

    def log_row(phase, extra, r):
        row = {"phase": phase, **extra, **r}
        rows.write(json.dumps(row) + "\n")
        rows.flush()
        return row

    # unload everything first
    for m in get(f"{args.url}/api/ps").get("models", []):
        post(f"{args.url}/api/generate", {"model": m["name"], "keep_alive": 0})
    time.sleep(3)
    ts = Tegrastats(200, out / f"{tag}.tegrastats.log")
    ts.phase = "idle"
    time.sleep(8)

    ts.phase = "load"
    t0 = time.perf_counter()
    r = post(f"{args.url}/api/generate", {"model": args.model, "prompt": "", "keep_alive": "10m"})
    load_wall = time.perf_counter() - t0
    ps = get(f"{args.url}/api/ps").get("models", [])

    ts.phase = "warmup"
    for it in warm:  # images outside the eval set, so the prompt cache cannot help timed requests
        chat_stream(args.url, args.model, vqa_prompt.format(question=it["question"]), img[it["image_id"]], 16)

    ts.phase = "vqa"
    vqa = []
    for i, it in enumerate(items):
        guard(args.min_avail_mb)
        r = chat_stream(
            args.url, args.model, vqa_prompt.format(question=it["question"]), img[it["image_id"]], 16
        )
        r["pred"] = clean_prediction(r["text"])
        r["vqa_acc"] = vqa_accuracy(r["text"], it["answers"])
        r["exact"] = exact_match(r["text"], it["majority_answer"])
        r["contains"] = contains_match(r["text"], it["majority_answer"])
        keys = ("question_id", "answer_type", "question", "majority_answer")
        vqa.append(log_row("vqa", {k: it[k] for k in keys}, r))
        print(
            f"[{i + 1}/{len(items)}] {it['question'][:50]!r} -> {r['pred']!r} "
            f"(gt {it['majority_answer']!r}) acc={r['vqa_acc']:.2f} ttft={r['ttft_s']}",
            flush=True,
        )

    ts.phase = "caption"
    cap = []
    for it in items[: args.caption_n]:
        guard(args.min_avail_mb)
        r = chat_stream(args.url, args.model, CAPTION_PROMPT, img[it["image_id"]], 128)
        cap.append(log_row("caption", {"question_id": it["question_id"]}, r))

    ts.phase = "text"
    txt = []
    for q in TEXT_QS:
        r = chat_stream(args.url, args.model, TEXT_PROMPT.format(q=q), None, 96)
        txt.append(log_row("text", {"question": q}, r))
    ps_end = get(f"{args.url}/api/ps").get("models", [])
    ts.phase = "end"
    time.sleep(1)
    ts.stop()
    rows.close()

    idle_ram = ts.stat({"idle"}, "ram_mb", statistics.median)
    peak_ram = ts.stat({"load", "warmup", "vqa", "caption", "text"}, "ram_mb", max)

    def by_type(t):
        sel = [x for x in vqa if x["answer_type"] == t]
        return round(sum(x["vqa_acc"] for x in sel) / len(sel), 4) if sel else None

    summary = {
        "model": args.model,
        "prompt_style": args.prompt_style,
        "host": host,
        "ollama_version": version,
        "nvpmodel": nvp,
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_vqa": len(vqa),
        "load_wall_s": round(load_wall, 2),
        "ollama_ps": [{k: m.get(k) for k in ("name", "size", "size_vram", "details")} for m in ps or ps_end],
        "vqa_acc": round(statistics.mean(x["vqa_acc"] for x in vqa), 4),
        "vqa_acc_by_type": {t: by_type(t) for t in ("yes/no", "number", "other")},
        "exact_match": round(statistics.mean(x["exact"] for x in vqa), 4),
        "contains_match": round(statistics.mean(x["contains"] for x in vqa), 4),
        "empty_answers": sum(1 for x in vqa if not x["text"].strip()),
        "ttft_image_p50_s": pct([x["ttft_s"] for x in vqa], 0.5),
        "ttft_image_p95_s": pct([x["ttft_s"] for x in vqa], 0.95),
        "vqa_total_p50_s": pct([x["total_s"] for x in vqa], 0.5),
        "prompt_tokens_image_median": pct([x["prompt_tokens"] for x in vqa], 0.5),
        "caption_decode_tps_mean": statistics.mean(x["decode_tps"] for x in cap if x["decode_tps"]),
        "caption_gen_tokens_mean": statistics.mean(x["gen_tokens"] or 0 for x in cap),
        "caption_ttft_p50_s": pct([x["ttft_s"] for x in cap], 0.5),
        "caption_total_p50_s": pct([x["total_s"] for x in cap], 0.5),
        "text_ttft_p50_s": pct([x["ttft_s"] for x in txt], 0.5),
        "text_decode_tps_mean": statistics.mean(x["decode_tps"] for x in txt if x["decode_tps"]),
        "idle_ram_mb": idle_ram,
        "peak_ram_mb": peak_ram,
        "peak_ram_delta_mb": (peak_ram - idle_ram) if peak_ram and idle_ram else None,
        "ram_total_mb": ts.stat({"idle"}, "ram_total_mb", max),
        "idle_power_mw": ts.stat({"idle"}, "vdd_in_mw", statistics.mean),
        "active_power_mw_mean": ts.stat({"vqa", "caption"}, "vdd_in_mw", statistics.mean),
        "active_power_mw_max": ts.stat({"vqa", "caption"}, "vdd_in_mw", max),
        "gpu_util_pct_mean": ts.stat({"vqa", "caption"}, "gpu_pct", statistics.mean),
        "tegrastats_samples": len(ts.samples),
        "text_example": txt[0]["text"],
        "caption_example": cap[0]["text"] if cap else None,
    }
    (out / f"{tag}.summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if "example" not in k}, indent=1))


if __name__ == "__main__":
    main()
