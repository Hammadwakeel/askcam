"""Camera pipeline: grabber -> keyframe sampler -> (detector + VLM caption) -> event memory.

User questions have priority over background captioning: while the agent is answering, the
captioner holds its pending keyframe and retries afterwards (newer keyframes replace older pending
ones, so the memory never lags far behind the camera).
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

from .grabber import Frame, FrameGrabber
from .memory import EventMemory
from .sampler import KeyframeSampler

log = logging.getLogger("askcam.pipeline")

CAPTION_PROMPT = (
    "Describe this security camera frame in one sentence of at most 30 words: the setting, people "
    "and vehicles (with rough numbers) and what they are doing. No speculation."
)


class SnapshotStore:
    def __init__(self, directory: Path | None, max_side: int = 640):
        self.dir = Path(directory) if directory else None
        self.max_side = max_side
        if self.dir:
            self.dir.mkdir(parents=True, exist_ok=True)

    def save(self, frame: Frame) -> str | None:
        if self.dir is None:
            return None
        import cv2

        name = time.strftime("%Y%m%d-%H%M%S", time.localtime(frame.ts)) + f"-{frame.index:07d}.jpg"
        path = self.dir / name
        if not path.exists():
            img = frame.image
            h, w = img.shape[:2]
            s = self.max_side / max(h, w)
            if s < 1:
                img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return name


class CameraPipeline:
    def __init__(
        self,
        grabber: FrameGrabber,
        sampler: KeyframeSampler,
        vlm,
        detector,
        memory: EventMemory,
        snapshots: SnapshotStore,
        check_hz: float = 5.0,
        caption: bool = True,
    ):
        self.grabber = grabber
        self.sampler = sampler
        self.vlm = vlm
        self.detector = detector
        self.memory = memory
        self.snapshots = snapshots
        self.check_period = 1.0 / check_hz
        self.caption_enabled = caption
        self.question_active = threading.Event()
        self._pending: tuple[Frame, object] | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.stats = {
            "keyframes": 0,
            "captions": 0,
            "caption_errors": 0,
            "last_caption_s": None,
            "last_detector_s": None,
            "deferred": 0,
        }

    def set_busy(self, busy: bool) -> None:
        (self.question_active.set if busy else self.question_active.clear)()

    def start(self) -> CameraPipeline:
        self._thread = threading.Thread(target=self._run, name="pipeline", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=10)

    def _run(self) -> None:
        last_index = -1
        while not self._stop.is_set():
            t_loop = time.monotonic()
            frame = self.grabber.latest()
            if frame is not None and frame.index != last_index:
                last_index = frame.index
                d = self.sampler.consider(frame.image, frame.ts)
                if d.keyframe:
                    self.stats["keyframes"] += 1
                    self._pending = (frame, d)
            if self._pending is not None and self.caption_enabled:
                if self.question_active.is_set():
                    self.stats["deferred"] += 1
                else:
                    pending, self._pending = self._pending, None
                    self._caption(*pending)
            time.sleep(max(0.0, self.check_period - (time.monotonic() - t_loop)))

    def _caption(self, frame: Frame, decision) -> None:
        counts = {}
        if self.detector is not None:
            try:
                det = self.detector.detect(frame.image)
                counts = det.counts()
                self.stats["last_detector_s"] = round(det.latency_s, 4)
            except Exception as e:
                log.warning("detector failed: %s", e)
        t0 = time.perf_counter()
        try:
            r = self.vlm.ask_image(frame.image, CAPTION_PROMPT, max_tokens=64)
            text = r.text
        except Exception as e:
            self.stats["caption_errors"] += 1
            log.warning("caption failed: %s", e)
            return
        dt = time.perf_counter() - t0
        snap = self.snapshots.save(frame)
        self.memory.add(
            frame.ts,
            text,
            counts=counts,
            snapshot=snap,
            reason=decision.reason,
            score=round(decision.score, 4),
            caption_latency_s=round(dt, 3),
            video_pos_s=round(frame.video_pos_s, 2),
        )
        self.stats["captions"] += 1
        self.stats["last_caption_s"] = round(dt, 3)
