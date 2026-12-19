"""Frame grabber for video files and RTSP streams.

Runs a background thread that always holds the most recent frame. File sources can be paced at
their native frame rate and looped, so a recorded clip behaves like a live camera.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass
class Frame:
    image: np.ndarray  # BGR uint8
    ts: float  # wall-clock time (time.time()) when the frame was grabbed
    index: int  # running frame counter since start
    video_pos_s: float  # position inside the source (seconds), useful for file sources


class FrameGrabber:
    def __init__(
        self,
        source: str,
        loop: bool = True,
        realtime: bool = True,
        on_frame: Callable[[Frame], None] | None = None,
        reconnect_s: float = 2.0,
    ):
        self.source = source
        self.loop = loop
        self.realtime = realtime
        self.on_frame = on_frame
        self.reconnect_s = reconnect_s
        self._latest: Frame | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.fps: float = 0.0
        self.frames = 0
        self.ended = False

    @property
    def is_stream(self) -> bool:
        return self.source.lower().startswith(("rtsp://", "rtmp://", "http://", "https://"))

    def latest(self) -> Frame | None:
        with self._lock:
            return self._latest

    def start(self) -> FrameGrabber:
        self._thread = threading.Thread(target=self._run, name="grabber", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)

    def _open(self):
        import cv2

        cap = cv2.VideoCapture(self.source)
        if self.is_stream:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _run(self) -> None:
        import cv2

        cap = self._open()
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        if not (1.0 <= src_fps <= 240.0):
            src_fps = 25.0
        self.fps = src_fps
        period = 1.0 / src_fps
        next_t = time.monotonic()
        while not self._stop.is_set():
            ok, img = cap.read()
            if not ok:
                cap.release()
                if self.is_stream:
                    time.sleep(self.reconnect_s)
                    cap = self._open()
                    continue
                if not self.loop:
                    self.ended = True
                    break
                cap = self._open()
                continue
            pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            frame = Frame(
                image=img,
                ts=time.time(),
                index=self.frames,
                video_pos_s=(pos_ms / 1000.0) if pos_ms else self.frames * period,
            )
            self.frames += 1
            with self._lock:
                self._latest = frame
            if self.on_frame is not None:
                try:
                    self.on_frame(frame)
                except Exception:  # never let a consumer kill the grabber
                    pass
            if self.realtime and not self.is_stream:
                next_t += period
                delay = next_t - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
                else:
                    next_t = time.monotonic()
        cap.release()

    @staticmethod
    def frames_in_source(cap) -> int:
        import cv2

        return int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
