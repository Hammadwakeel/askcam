"""End-to-end agent benchmark against a running AskCam server (the real Jetson pipeline).

Waits until the event memory has at least ``--min-events`` keyframe captions, then asks a fixed
question script ``--rounds`` times and records every answer (intent, tools, agent latency, VLM time
to first token, citations). Also snapshots /api/health (captioning stats) before and after.

    python bench/bench_agent.py --server http://<jetson-ip>:8080 --out results/raw/agent
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import httpx

QUESTIONS = [
    "What is happening right now?",
    "How many people are there?",
    "How many cars are there?",
    "Is the road blocked?",
    "What happened in the last minute?",
    "When did we last see a taxi?",
    "Take a snapshot",
]


def pct(vals, q):
    vals = sorted(v for v in vals if v is not None)
    if not vals:
        return None
    k = (len(vals) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(vals) - 1)
    return vals[lo] + (vals[hi] - vals[lo]) * (k - lo)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://localhost:8080")
    ap.add_argument("--out", default="results/raw/agent")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--min-events", type=int, default=6)
    ap.add_argument("--gap-s", type=float, default=4.0, help="pause between questions (lets captioning run)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    c = httpx.Client(base_url=args.server, timeout=300)
    while (h := c.get("/api/health").json())["events"] < args.min_events:
        print(f"waiting for events: {h['events']}/{args.min_events}", flush=True)
        time.sleep(5)
    health_before = h
    rows = []
    with open(out / "agent_session.jsonl", "w", encoding="utf-8") as f:
        for r in range(args.rounds):
            for q in QUESTIONS:
                t0 = time.perf_counter()
                resp = c.post("/api/ask", json={"question": q})
                rtt = time.perf_counter() - t0
                resp.raise_for_status()
                d = resp.json()
                row = {"round": r, "question": q, "rtt_s": rtt, **d}
                f.write(json.dumps(row) + "\n")
                f.flush()
                rows.append(row)
                print(f"[{r}] {q!r} -> {d['intent']} {d['latency_s']:.2f}s :: {d['answer'][:90]}", flush=True)
                time.sleep(args.gap_s)
    health_after = c.get("/api/health").json()
    events = c.get("/api/events", params={"limit": 500}).json()
    by_intent = {}
    for row in rows:
        by_intent.setdefault(row["intent"], []).append(row)
    summary = {
        "server": "jetson",
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_questions": len(rows),
        "health_before": health_before,
        "health_after": health_after,
        "n_events": len(events),
        "caption_latency_s_p50": pct([e.get("caption_latency_s") for e in events], 0.5),
        "caption_latency_s_p95": pct([e.get("caption_latency_s") for e in events], 0.95),
        "by_intent": {
            k: {
                "n": len(v),
                "latency_s_p50": pct([x["latency_s"] for x in v], 0.5),
                "latency_s_p95": pct([x["latency_s"] for x in v], 0.95),
                "vlm_ttft_s_p50": pct([x.get("vlm_ttft_s") for x in v], 0.5),
                "rtt_s_p50": pct([x["rtt_s"] for x in v], 0.5),
                "tools": sorted({t["name"] for x in v for t in x["tool_calls"]}),
            }
            for k, v in by_intent.items()
        },
        "all_latency_s_mean": statistics.mean(x["latency_s"] for x in rows),
    }
    (out / "agent_events.json").write_text(json.dumps(events, indent=1), encoding="utf-8")
    (out / "agent_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary["by_intent"], indent=1))


if __name__ == "__main__":
    main()
