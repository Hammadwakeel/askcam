"""Download runtime assets: YOLOX ONNX weights (checksum-verified) and the demo camera feed.

The demo feed joins two Pexels clips (Pexels License, see media/SOURCES.md) into one 1280x720,
25 fps file, emulating a PTZ camera that tours two presets. Raw clips are never committed.
"""

from __future__ import annotations

import hashlib
import logging
import shutil
import urllib.request
from pathlib import Path

log = logging.getLogger("askcam.assets")

YOLOX_RELEASE = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0"
DETECTORS = {
    # name: (url, sha256) - official Megvii YOLOX release, Apache-2.0
    "yolox_s": (
        f"{YOLOX_RELEASE}/yolox_s.onnx",
        "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063",
    ),
    "yolox_tiny": (
        f"{YOLOX_RELEASE}/yolox_tiny.onnx",
        "427cc366d34e27ff7a03e2899b5e3671425c262ea2291f88bb942bc1cc70b0f7",
    ),
}
DEMO_CLIPS = [
    # (file, url, seconds to use) - Pexels License
    (
        "pexels_5631418_intersection.mp4",
        "https://videos.pexels.com/video-files/5631418/5631418-hd_1280_720_25fps.mp4",
        None,
    ),
    (
        "pexels_20597684_mall_atrium.mp4",
        "https://videos.pexels.com/video-files/20597684/20597684-hd_1920_1080_30fps.mp4",
        45.0,
    ),
]
UA = {"User-Agent": "Mozilla/5.0 (askcam asset fetcher)"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dst: Path, expected_sha256: str | None = None, timeout: float = 120.0) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and (expected_sha256 is None or sha256(dst) == expected_sha256):
        return dst
    tmp = dst.with_suffix(dst.suffix + ".part")
    log.info("downloading %s", url)
    with (
        urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r,
        open(tmp, "wb") as f,
    ):
        shutil.copyfileobj(r, f)
    if expected_sha256 and sha256(tmp) != expected_sha256:
        tmp.unlink()
        raise ValueError(f"checksum mismatch for {url}")
    tmp.replace(dst)
    return dst


def fetch_detector(name: str, models_dir: Path) -> Path:
    url, digest = DETECTORS[name]
    return download(url, models_dir / f"{name}.onnx", digest)


def build_demo_feed(raw_dir: Path, out: Path, size=(1280, 720), fps: float = 25.0) -> Path:
    """Download the two demo clips and join them (resized, resampled to ``fps``) into ``out``."""
    import cv2

    if out.exists():
        return out
    paths = [(download(url, raw_dir / name), limit) for name, url, limit in DEMO_CLIPS]
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for path, limit in paths:
        cap = cv2.VideoCapture(str(path))
        src_fps = cap.get(cv2.CAP_PROP_FPS) or fps
        n_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if limit:
            n_src = min(n_src, int(limit * src_fps))
        n_out = int(n_src / src_fps * fps)
        idx_src, frame = -1, None
        for k in range(n_out):
            want = int(k * src_fps / fps)
            while idx_src < want:
                ok, frame = cap.read()
                if not ok:
                    break
                idx_src += 1
            if frame is None:
                break
            writer.write(cv2.resize(frame, size, interpolation=cv2.INTER_AREA))
        cap.release()
    writer.release()
    return out
