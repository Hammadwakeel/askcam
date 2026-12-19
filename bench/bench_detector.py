"""Time the YOLOX detectors used by count(object) on frames of the demo feed.

Run inside the AskCam container on the Jetson (ONNX Runtime CPU wheel, same as production):

    docker compose run --rm askcam python bench/bench_detector.py --out results/raw/<host>
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import cv2
import numpy as np

from askcam.detector import YoloxDetector


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="media_in/camera.mp4")
    ap.add_argument("--models", nargs="*", default=["models/yolox_tiny.onnx", "models/yolox_s.onnx"])
    ap.add_argument("-n", type=int, default=100)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cap = cv2.VideoCapture(args.video)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for idx in np.linspace(0, total - 2, args.n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, img = cap.read()
        if ok:
            frames.append(img)
    results = []
    for m in args.models:
        det = YoloxDetector(m)
        for img in frames[:5]:  # warm-up
            det.detect(img)
        lat, persons = [], []
        for img in frames:
            t = time.perf_counter()
            r = det.detect(img)
            lat.append((time.perf_counter() - t) * 1000)
            persons.append(r.count(["person"]))
        results.append(
            {
                "model": Path(m).name,
                "input": f"{det.input_hw[1]}x{det.input_hw[0]}",
                "provider": det.provider,
                "n": len(lat),
                "p50_ms": float(np.percentile(lat, 50)),
                "p95_ms": float(np.percentile(lat, 95)),
                "mean_persons_per_frame": float(np.mean(persons)),
            }
        )
        print(results[-1], flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    note = (
        f"{platform.machine()} CPU, ONNX Runtime, 1280x720 frames of the demo feed (letterboxed), "
        f"pre+post-processing included"
    )
    (out / "detector_bench.json").write_text(json.dumps({"note": note, "results": results}, indent=1))


if __name__ == "__main__":
    main()
