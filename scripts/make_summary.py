"""Generate results/summary.md from the raw benchmark logs under results/raw/ (no hand-typed numbers).

python scripts/make_summary.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"
sys.path.insert(0, str(ROOT / "bench"))
from vqa_score import contains_match, exact_match, vqa_accuracy  # noqa: E402

EVAL = {
    it["question_id"]: it for it in json.loads((ROOT / "bench" / "vqa_eval_60.json").read_text())["items"]
}


def rescore(rows: list[dict]) -> dict:
    """Score every model from its raw answers with the current rules (bench/vqa_score.py)."""
    acc, ex, co, by = [], [], [], {}
    for r in rows:
        it = EVAL[r["question_id"]]
        a = vqa_accuracy(r["text"], it["answers"])
        acc.append(a)
        ex.append(exact_match(r["text"], it["majority_answer"]))
        co.append(contains_match(r["text"], it["majority_answer"]))
        by.setdefault(it["answer_type"], []).append(a)
    mean = lambda v: sum(v) / len(v) if v else None  # noqa: E731
    return {
        "vqa_acc": mean(acc),
        "exact_match": mean(ex),
        "contains_match": mean(co),
        "vqa_acc_by_type": {k: mean(v) for k, v in by.items()},
        "empty_answers": sum(1 for r in rows if not r["text"].strip()),
        "n_vqa": len(rows),
    }


LICENCES = {
    "qwen3-vl:2b-instruct": "Apache-2.0 (Qwen3-VL-2B-Instruct)",
    "moondream": "Apache-2.0 (moondream2, 2024 release in Ollama)",
    "moondream (plain prompt)": "Apache-2.0 (moondream2, 2024 release in Ollama)",
    "gemma3:4b": "Gemma Terms of Use (Gemma 3 4B IT)",
}
MODEL_ORDER = ["qwen3-vl:2b-instruct", "gemma3:4b", "moondream", "moondream (plain prompt)"]


def f(v, nd=2, unit=""):
    if v is None:
        return "n/a"
    if isinstance(v, (int, float)):
        return f"{v:.{nd}f}{unit}"
    return str(v)


def load_vlm() -> dict[str, dict[str, dict]]:
    out: dict[str, dict[str, dict]] = {}
    for p in sorted(RAW.glob("dfl-worker*/*.summary.json")):
        d = json.loads(p.read_text())
        req = p.with_name(p.name.replace(".summary.json", ".requests.jsonl"))
        rows = [json.loads(x) for x in req.read_text().splitlines()]
        d.update(rescore([r for r in rows if r["phase"] == "vqa"]))
        caps = [r for r in rows if r["phase"] == "caption"]
        tps = [c["decode_tps"] for c in caps if c.get("decode_tps")]
        d["caption_tps_min"], d["caption_tps_max"] = (min(tps), max(tps)) if tps else (None, None)
        key = d["model"] + (
            "" if d.get("prompt_style", "instruct") == "instruct" else f" ({d['prompt_style']} prompt)"
        )
        out.setdefault(p.parent.name, {})[key] = d
    return out


def vlm_tables(data) -> list[str]:
    lines = []
    for host, models in data.items():
        any_m = next(iter(models.values()))
        lines += [
            f"### {host} ({' / '.join(any_m['nvpmodel'][:1])}, Ollama {any_m['ollama_version']})",
            "",
            "| model | quant | size in memory (Ollama) | load s | TTFT 1 image p50 / p95 s | VQA answer p50 s "
            "| decode tok/s mean (min-max), 10 captions | text-only decode tok/s | peak RAM above idle MB "
            "| board peak RAM MB | idle / active board power W | GPU util % |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for m in [x for x in MODEL_ORDER if x in models]:
            d = models[m]
            ps = (d.get("ollama_ps") or [{}])[0]
            q = (ps.get("details") or {}).get("quantization_level", "?")
            size = ps.get("size")
            vram = ps.get("size_vram")
            size_s = (
                f"{size / 1e9:.2f} GB" + ("" if size == vram else f" ({vram / 1e9:.2f} GB on GPU)")
                if size
                else "?"
            )
            lines.append(
                f"| {m} | {q} | {size_s} | {f(d['load_wall_s'], 1)} | {f(d['ttft_image_p50_s'])} / "
                f"{f(d['ttft_image_p95_s'])} | {f(d['vqa_total_p50_s'])} | {f(d['caption_decode_tps_mean'], 1)} ({f(d['caption_tps_min'], 1)}-{f(d['caption_tps_max'], 1)}) | "
                f"{f(d['text_decode_tps_mean'], 1)} | {f(d['peak_ram_delta_mb'], 0)} | {f(d['peak_ram_mb'], 0)} / "
                f"{f(d['ram_total_mb'], 0)} | {f(d['idle_power_mw'] / 1000, 1)} / "
                f"{f(d['active_power_mw_mean'] / 1000, 1)} | {f(d['gpu_util_pct_mean'], 0)} |"
            )
        lines += [
            "",
            "| model | VQA accuracy (n) | yes/no | number | other | exact match | contains match | empty answers | licence |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for m in [x for x in MODEL_ORDER if x in models]:
            d = models[m]
            bt = d["vqa_acc_by_type"]
            lines.append(
                f"| {m} | {f(d['vqa_acc'] * 100, 1)}% ({d['n_vqa']}) | {f(bt['yes/no'] * 100, 1)}% | "
                f"{f(bt['number'] * 100, 1)}% | {f(bt['other'] * 100, 1)}% | {f(d['exact_match'] * 100, 1)}% | "
                f"{f(d['contains_match'] * 100, 1)}% | {d['empty_answers']} | "
                f"{LICENCES.get(m, '?')} |"
            )
        lines.append("")
    return lines


def agent_tables() -> list[str]:
    lines = []
    for p in sorted(RAW.glob("agent*/agent_summary.json")) + sorted(RAW.glob("*/agent/agent_summary.json")):
        d = json.loads(p.read_text())
        hb = d["health_before"]
        lines += [
            f"### {p.parent.relative_to(RAW).as_posix()} (VLM {hb.get('vlm_model')}, detector {hb.get('detector')}, "
            f"{d['n_questions']} questions, {d['date']})",
            "",
            f"Background captioning: {d['n_events']} keyframe captions, caption latency p50 "
            f"{f(d['caption_latency_s_p50'])} s / p95 {f(d['caption_latency_s_p95'])} s.",
            "",
            "| intent | tools | n | agent latency p50 / p95 s | VLM TTFT p50 s | HTTP round trip p50 s |",
            "|---|---|---|---|---|---|",
        ]
        for k, v in d["by_intent"].items():
            lines.append(
                f"| {k} | {', '.join(v['tools'])} | {v['n']} | {f(v['latency_s_p50'])} / {f(v['latency_s_p95'])} | "
                f"{f(v['vlm_ttft_s_p50'])} | {f(v['rtt_s_p50'])} |"
            )
        lines.append("")
    return lines


def detector_tables() -> list[str]:
    lines = []
    for p in sorted(RAW.glob("*/detector_bench.json")):
        d = json.loads(p.read_text())
        lines += [
            f"### {p.parent.name}: {d['note']}",
            "",
            "| model | input | provider | latency p50 / p95 ms | frames |",
            "|---|---|---|---|---|",
        ]
        for r in d["results"]:
            lines.append(
                f"| {r['model']} | {r['input']} | {r['provider']} | {f(r['p50_ms'], 1)} / {f(r['p95_ms'], 1)} | "
                f"{r['n']} |"
            )
        lines.append("")
    return lines


def soak_tables() -> list[str]:
    lines = []
    for p in sorted(RAW.glob("*/soak/soak_summary.json")):
        d = json.loads(p.read_text())
        lines += [
            f"### {p.parent.parent.name}: full stack (`docker compose up`), {d['duration_s'] / 60:.0f} min",
            "",
            "| captions | questions answered / errors | max answer latency s | MemAvailable start / end MB "
            "| min / max after warm-up MB | slope after warm-up MB/h | swap start / end MB | aborted |",
            "|---|---|---|---|---|---|---|---|",
            f"| {d['captions_during_soak']} | {d['answers']} / {d['ask_errors']} | {f(d['answer_latency_s_max'])} | "
            f"{d['avail_mb_start']} / {d['avail_mb_end']} | {d['avail_mb_min_after_warmup']} / "
            f"{d['avail_mb_max_after_warmup']} | {f(d['avail_slope_mb_per_h_after_warmup'], 1)} | "
            f"{d['swap_used_mb_start']} / {d['swap_used_mb_end']} | {d['aborted'] or 'no'} |",
            "",
        ]
    return lines


def main() -> None:
    data = load_vlm()
    lines = [
        "# AskCam benchmark summary",
        "",
        "Generated by `scripts/make_summary.py` from the raw logs in `results/raw/`. Do not edit by hand.",
        "",
        "## 1. VLMs on Jetson Orin Nano 8 GB (Ollama, Q4 GGUF, GPU)",
        "",
        "Protocol: `bench/bench_vlm.py`. 60 VQAv2 val questions (`bench/vqa_eval_60.json`), one COCO image "
        "each, greedy decoding, `num_ctx` 4096; TTFT measured on the client (includes image encode + prefill); "
        "decode tok/s from Ollama's eval counters over 10 captions of up to 128 tokens; memory and power from "
        "`tegrastats` at 200 ms (board totals: CPU + GPU share the 8 GB). Power is VDD_IN (whole module input). "
        "'Peak RAM above idle' is relative to the board's idle RAM before the model loaded; idle RAM differs "
        "between units because worker3's (idle) research service kept ~1.7 GB resident.",
        "",
        *vlm_tables(data),
        "## 2. Agent end to end (AskCam running on the Jetson)",
        "",
        *agent_tables(),
        "## 3. Detector for `count(object)`",
        "",
        *detector_tables(),
        "## 4. Soak test (memory growth)",
        "",
        "`bench/soak.py`: AskCam captions keyframes continuously and answers one question per minute; "
        "MemAvailable is sampled every 10 s; slope is a least-squares fit after a 5 min warm-up.",
        "",
        *soak_tables(),
    ]
    out = ROOT / "results" / "summary.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
