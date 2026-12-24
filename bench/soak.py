"""Soak test: run the full AskCam stack for ~1 h and check that memory stays flat.

Runs on the Jetson host (standard library only) next to ``docker compose up``. AskCam captions
keyframes continuously (a steady stream of image requests to the VLM); in addition this script asks
one question every ``--ask-every-s`` seconds, cycling through all four tools. Every ``--sample-s``
seconds it records MemAvailable, swap used, the number of captions and answers. Safety guard: if
MemAvailable drops below ``--min-avail-mb`` it stops the compose stack and exits.

Result: linear fit of MemAvailable over time after a warm-up period (MB per hour).

    python3 bench/soak.py --duration-s 3600 --out results/raw/$(hostname)/soak
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
import urllib.request
from pathlib import Path

QUESTIONS = [
    "What is happening right now?",
    "How many people are there?",
    "What happened in the last minute?",
    "Take a snapshot",
    "How many cars are there?",
    "Is the road blocked?",
]


def meminfo() -> dict:
    d = {}
    for line in open("/proc/meminfo"):
        k, v = line.split(":")
        d[k] = int(v.split()[0]) // 1024
    return {"avail_mb": d["MemAvailable"], "swap_used_mb": d["SwapTotal"] - d["SwapFree"]}


def http(method: str, url: str, body: dict | None = None, timeout: float = 300) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def slope_mb_per_h(points: list[tuple[float, float]]) -> float | None:
    if len(points) < 3:
        return None
    n = len(points)
    mx = sum(t for t, _ in points) / n
    my = sum(v for _, v in points) / n
    sxx = sum((t - mx) ** 2 for t, _ in points)
    sxy = sum((t - mx) * (v - my) for t, v in points)
    return sxy / sxx * 3600 if sxx else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://127.0.0.1:8080")
    ap.add_argument("--duration-s", type=float, default=3600)
    ap.add_argument("--warmup-s", type=float, default=300)
    ap.add_argument("--sample-s", type=float, default=10)
    ap.add_argument("--ask-every-s", type=float, default=60)
    ap.add_argument("--min-avail-mb", type=int, default=800)
    ap.add_argument("--compose-dir", default=".")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "soak.jsonl", "w")
    t_start = time.time()
    next_ask = t_start + 30
    qi = 0
    answers, errors, aborted = [], 0, None
    samples = []
    while (now := time.time()) - t_start < args.duration_s:
        m = meminfo()
        try:
            h = http("GET", f"{args.server}/api/health", timeout=10)
            st = h.get("stats", {})
        except Exception as e:  # noqa: BLE001
            h, st = {}, {"error": str(e)}
        rec = {
            "t": round(now - t_start, 1),
            **m,
            "events": h.get("events"),
            "captions": st.get("captions"),
            "caption_errors": st.get("caption_errors"),
            "answers": len(answers),
        }
        samples.append(rec)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if m["avail_mb"] < args.min_avail_mb:
            aborted = f"MemAvailable {m['avail_mb']} MB < {args.min_avail_mb} MB at t={rec['t']} s"
            subprocess.run(["sudo", "-n", "docker", "compose", "stop"], cwd=args.compose_dir)
            break
        if now >= next_ask:
            q = QUESTIONS[qi % len(QUESTIONS)]
            qi += 1
            try:
                d = http("POST", f"{args.server}/api/ask", {"question": q})
                answers.append(
                    {
                        "t": round(time.time() - t_start, 1),
                        "q": q,
                        "intent": d["intent"],
                        "latency_s": d["latency_s"],
                        "answer": d["answer"][:200],
                    }
                )
                log.write(json.dumps({"answer": answers[-1]}) + "\n")
            except Exception as e:  # noqa: BLE001
                errors += 1
                log.write(json.dumps({"ask_error": str(e)}) + "\n")
            next_ask = time.time() + args.ask_every_s
        time.sleep(max(0.0, args.sample_s - (time.time() - now)))
    after = [(s["t"], s["avail_mb"]) for s in samples if s["t"] >= args.warmup_s]
    first, last = samples[0], samples[-1]
    summary = {
        "duration_s": round(last["t"], 1),
        "aborted": aborted,
        "samples": len(samples),
        "captions_during_soak": (last.get("captions") or 0) - (first.get("captions") or 0),
        "caption_errors_end": last.get("caption_errors"),
        "answers": len(answers),
        "ask_errors": errors,
        "answer_latency_s_max": max((a["latency_s"] for a in answers), default=None),
        "avail_mb_start": first["avail_mb"],
        "avail_mb_end": last["avail_mb"],
        "avail_mb_min_after_warmup": min((v for _, v in after), default=None),
        "avail_mb_max_after_warmup": max((v for _, v in after), default=None),
        "avail_slope_mb_per_h_after_warmup": slope_mb_per_h(after),
        "swap_used_mb_start": first["swap_used_mb"],
        "swap_used_mb_end": last["swap_used_mb"],
        "warmup_s": args.warmup_s,
    }
    log.write(json.dumps({"summary": summary}) + "\n")
    log.close()
    (out / "soak_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
