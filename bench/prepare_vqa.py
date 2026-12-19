"""Build the fixed 60-question VQAv2 evaluation subset and download its COCO images.

Source: VQAv2 validation split (https://visualqa.org/download.html), annotations licensed CC BY 4.0;
images are COCO val2014 (https://cocodataset.org, Flickr images under their own licences) and are
downloaded at eval time, never committed.

Sampling (fixed, no model in the loop): seed 2026, 20 questions per answer type
(yes/no, number, other), at most one question per image.

    python bench/prepare_vqa.py --raw data/vqav2_raw --out bench/vqa_eval_60.json --images data/vqa_images
"""

from __future__ import annotations

import argparse
import json
import random
import urllib.request
import zipfile
from pathlib import Path

PER_TYPE = 20
SEED = 2026
COCO_URL = "http://images.cocodataset.org/val2014/COCO_val2014_{:012d}.jpg"


def load_json_from_zip(path: Path) -> dict:
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.endswith(".json"))
        with z.open(name) as f:
            return json.load(f)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/vqav2_raw")
    ap.add_argument("--out", default="bench/vqa_eval_60.json")
    ap.add_argument("--images", default="data/vqa_images")
    ap.add_argument("--skip-download", action="store_true")
    args = ap.parse_args()
    raw = Path(args.raw)
    qs = load_json_from_zip(raw / "v2_Questions_Val_mscoco.zip")["questions"]
    anns = load_json_from_zip(raw / "v2_Annotations_Val_mscoco.zip")["annotations"]
    q_by_id = {q["question_id"]: q for q in qs}
    anns.sort(key=lambda a: a["question_id"])  # deterministic order before shuffling
    rng = random.Random(SEED)
    rng.shuffle(anns)
    picked: dict[str, list] = {"yes/no": [], "number": [], "other": []}
    used_images: set[int] = set()
    for a in anns:
        t = a["answer_type"]
        if len(picked[t]) >= PER_TYPE or a["image_id"] in used_images:
            continue
        q = q_by_id[a["question_id"]]
        picked[t].append(
            {
                "question_id": a["question_id"],
                "image_id": a["image_id"],
                "image_url": COCO_URL.format(a["image_id"]),
                "question": q["question"],
                "answer_type": t,
                "question_type": a["question_type"],
                "majority_answer": a["multiple_choice_answer"],
                "answers": [x["answer"] for x in a["answers"]],
            }
        )
        used_images.add(a["image_id"])
        if all(len(v) >= PER_TYPE for v in picked.values()):
            break
    items = picked["yes/no"] + picked["number"] + picked["other"]
    # two extra images (not in the eval set) used only to warm up the model before timing
    warmup = []
    for a in anns:
        if a["image_id"] not in used_images:
            warmup.append(
                {
                    "image_id": a["image_id"],
                    "image_url": COCO_URL.format(a["image_id"]),
                    "question": q_by_id[a["question_id"]]["question"],
                }
            )
            used_images.add(a["image_id"])
        if len(warmup) == 2:
            break
    out = {
        "name": "vqav2-val-60",
        "source": "VQAv2 validation (https://visualqa.org), annotations CC BY 4.0; images COCO val2014",
        "sampling": f"seed {SEED}, {PER_TYPE} per answer type, one question per image",
        "items": items,
        "warmup": warmup,
    }
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"wrote {len(items)} items to {args.out}")
    if args.skip_download:
        return
    img_dir = Path(args.images)
    img_dir.mkdir(parents=True, exist_ok=True)
    for it in items + warmup:
        dst = img_dir / f"{it['image_id']}.jpg"
        if not dst.exists():
            urllib.request.urlretrieve(it["image_url"], dst)
    print(f"images in {img_dir}")


if __name__ == "__main__":
    main()
