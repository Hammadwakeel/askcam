"""Scene-change keyframe sampler.

A frame becomes a keyframe when it differs enough from the previous keyframe (scene change), or when
too much time has passed since the previous keyframe (heartbeat), but never more often than
``min_interval_s``. The difference score is the larger of

* the mean absolute difference of a blurred 64x36 grayscale thumbnail (0..1), and
* the Bhattacharyya distance between coarse 4x4x4 colour histograms (0..1),

so both motion inside a fixed view (people arriving) and cuts/camera moves (new colours) count.
Only numpy is used, so the sampler is cheap (~1-3 ms per 1080p frame on a Jetson CPU at the
default check rate) and testable without OpenCV.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

THUMB_W, THUMB_H = 64, 36


@dataclass
class SampleDecision:
    keyframe: bool
    score: float
    reason: str  # "first" | "scene_change" | "heartbeat" | "too_soon" | "static"


def _resize_area(gray: np.ndarray, w: int, h: int) -> np.ndarray:
    """Block-mean resize (area interpolation) to exactly (h, w); crops the remainder."""
    H, W = gray.shape[:2]
    by, bx = max(H // h, 1), max(W // w, 1)
    g = gray[: by * h, : bx * w]
    if g.shape[0] < h or g.shape[1] < w:  # tiny input: nearest-neighbour upsample
        ys = (np.arange(h) * H // h).clip(0, H - 1)
        xs = (np.arange(w) * W // w).clip(0, W - 1)
        return gray[ys][:, xs].astype(np.float32)
    return g.reshape(h, by, w, bx, *g.shape[2:]).mean(axis=(1, 3)).astype(np.float32)


def frame_signature(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (blurred gray thumbnail in 0..1, normalised 64-bin colour histogram)."""
    if image.ndim == 2:
        image = np.stack([image] * 3, axis=-1)
    img = image[::4, ::4] if image.shape[0] >= 360 else image  # subsample big frames first
    thumb = _resize_area(img.astype(np.float32), THUMB_W, THUMB_H)  # (36, 64, 3), BGR
    gray = (0.114 * thumb[..., 0] + 0.587 * thumb[..., 1] + 0.299 * thumb[..., 2]) / 255.0
    # 3x3 box blur to suppress sensor noise / compression flicker
    p = np.pad(gray, 1, mode="edge")
    gray = sum(p[dy : dy + THUMB_H, dx : dx + THUMB_W] for dy in range(3) for dx in range(3)) / 9.0
    q = (thumb // 64).astype(np.int32).clip(0, 3)  # 4 levels per channel
    idx = q[..., 0] * 16 + q[..., 1] * 4 + q[..., 2]
    hist = np.bincount(idx.ravel(), minlength=64).astype(np.float32)
    hist /= max(hist.sum(), 1.0)
    return gray.astype(np.float32), hist


def scene_score(sig_a, sig_b) -> float:
    gray_a, hist_a = sig_a
    gray_b, hist_b = sig_b
    mad = float(np.abs(gray_a - gray_b).mean())
    bc = float(np.sqrt(hist_a * hist_b).sum())
    bhatt = float(np.sqrt(max(0.0, 1.0 - min(bc, 1.0))))
    return max(mad, bhatt)


class KeyframeSampler:
    def __init__(self, threshold: float = 0.18, min_interval_s: float = 2.0, max_interval_s: float = 20.0):
        if min_interval_s < 0 or max_interval_s <= 0 or min_interval_s > max_interval_s:
            raise ValueError("need 0 <= min_interval_s <= max_interval_s and max_interval_s > 0")
        self.threshold = threshold
        self.min_interval_s = min_interval_s
        self.max_interval_s = max_interval_s
        self._last_sig = None
        self._last_ts: float | None = None
        self.n_keyframes = 0

    def reset(self) -> None:
        self._last_sig = None
        self._last_ts = None

    def consider(self, image: np.ndarray, ts: float) -> SampleDecision:
        """Decide whether the frame at time ``ts`` (seconds) is a keyframe; updates state if so."""
        if self._last_sig is None:
            return self._accept(frame_signature(image), ts, 1.0, "first")
        elapsed = ts - self._last_ts
        if elapsed < self.min_interval_s:
            return SampleDecision(False, 0.0, "too_soon")
        sig = frame_signature(image)
        score = scene_score(self._last_sig, sig)
        if score >= self.threshold:
            return self._accept(sig, ts, score, "scene_change")
        if elapsed >= self.max_interval_s:
            return self._accept(sig, ts, score, "heartbeat")
        return SampleDecision(False, score, "static")

    def _accept(self, sig, ts: float, score: float, reason: str) -> SampleDecision:
        self._last_sig = sig
        self._last_ts = ts
        self.n_keyframes += 1
        return SampleDecision(True, score, reason)
