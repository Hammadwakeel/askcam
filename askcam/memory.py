"""Rolling event memory: timestamped keyframe captions, detector counts, embeddings and snapshots.

``search(t0, t1, text)`` filters by time range, then ranks by a hybrid score (cosine similarity of
embeddings + a keyword-overlap bonus). With an empty text it returns the events of the range in
time order (evenly thinned to ``k``), which is what "what happened in the last minute" needs.
"""

from __future__ import annotations

import json
import re
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .embed import _STOP, Embedder, HashEmbedder, _stem

_WORD = re.compile(r"[a-z0-9]+")


def fmt_ts(ts: float) -> str:
    """Local wall-clock time as HH:MM:SS (the citation format used in answers)."""
    return time.strftime("%H:%M:%S", time.localtime(ts))


@dataclass
class Event:
    id: int
    ts: float
    caption: str
    counts: dict = field(default_factory=dict)  # detector class -> count
    snapshot: str | None = None  # file name inside the snapshot dir
    reason: str = ""  # sampler reason (first / scene_change / heartbeat / question)
    score: float = 0.0  # sampler scene score
    caption_latency_s: float | None = None
    video_pos_s: float | None = None

    @property
    def time_str(self) -> str:
        return fmt_ts(self.ts)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["time"] = self.time_str
        return d


@dataclass
class SearchHit:
    event: Event
    score: float


def _keywords(text: str) -> set[str]:
    return {_stem(w) for w in _WORD.findall(text.lower()) if w not in _STOP and len(w) > 1}


class EventMemory:
    def __init__(self, embedder: Embedder | None = None, max_events: int = 2000, data_dir: str | None = None):
        self.embedder = embedder or HashEmbedder()
        self.max_events = max_events
        self._events: deque[Event] = deque(maxlen=max_events)
        self._vecs: deque[np.ndarray] = deque(maxlen=max_events)
        self._lock = threading.Lock()
        self._next_id = 1
        self.data_dir = Path(data_dir) if data_dir else None
        self.snapshot_dir: Path | None = None
        if self.data_dir:
            self.snapshot_dir = self.data_dir / "snapshots"
            self.snapshot_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ write
    def add(
        self, ts: float, caption: str, counts: dict | None = None, snapshot: str | None = None, **meta
    ) -> Event:
        vec = self.embedder.embed([self._index_text(caption, counts or {})])[0]
        with self._lock:
            ev = Event(
                id=self._next_id,
                ts=ts,
                caption=caption.strip(),
                counts=dict(counts or {}),
                snapshot=snapshot,
                **meta,
            )
            self._next_id += 1
            self._events.append(ev)
            self._vecs.append(vec.astype(np.float32))
        if self.data_dir:
            with open(self.data_dir / "events.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(ev.to_dict()) + "\n")
        return ev

    @staticmethod
    def _index_text(caption: str, counts: dict) -> str:
        extra = " ".join(f"{n} {c}" for c, n in counts.items() if n)
        return f"{caption} {extra}".strip()

    # ------------------------------------------------------------------- read
    def __len__(self) -> int:
        return len(self._events)

    def all(self) -> list[Event]:
        with self._lock:
            return list(self._events)

    def get(self, event_id: int) -> Event | None:
        with self._lock:
            return next((e for e in self._events if e.id == event_id), None)

    def latest(self) -> Event | None:
        with self._lock:
            return self._events[-1] if self._events else None

    def search(
        self,
        t0: float | None = None,
        t1: float | None = None,
        text: str = "",
        k: int = 8,
        min_score: float = 0.12,
    ) -> list[SearchHit]:
        """Events with t0 <= ts <= t1, ranked by relevance to ``text`` (time order if text is empty).

        Results are always returned in chronological order so answers read as a timeline.
        """
        with self._lock:
            items = [
                (e, v)
                for e, v in zip(self._events, self._vecs, strict=False)
                if (t0 is None or e.ts >= t0) and (t1 is None or e.ts <= t1)
            ]
        if not items:
            return []
        text = (text or "").strip()
        if not text:
            if len(items) > k:  # thin evenly, always keep the first and last event
                idx = np.linspace(0, len(items) - 1, k).round().astype(int)
                items = [items[i] for i in sorted(set(idx.tolist()))]
            return [SearchHit(e, 1.0) for e, _ in items]
        q = self.embedder.embed([text])[0]
        qk = _keywords(text)
        hits = []
        for e, v in items:
            cos = float(np.dot(q, v))
            ek = _keywords(self._index_text(e.caption, e.counts))
            overlap = len(qk & ek) / len(qk) if qk else 0.0
            score = 0.7 * cos + 0.3 * overlap
            if score >= min_score:
                hits.append(SearchHit(e, score))
        hits.sort(key=lambda h: h.score, reverse=True)
        hits = hits[:k]
        hits.sort(key=lambda h: h.event.ts)
        return hits
