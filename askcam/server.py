"""FastAPI backend: live frame, event log, snapshots and the /api/ask endpoint for the chat UI."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, Response
from pydantic import BaseModel

from .agent import AskAgent
from .memory import EventMemory

STATIC = Path(__file__).parent / "static"
log = logging.getLogger("askcam.server")


class AskRequest(BaseModel):
    question: str


@dataclass
class Runtime:
    agent: AskAgent
    memory: EventMemory
    get_frame: Callable[[], Any]
    snapshot_dir: Path | None = None
    info: dict = field(default_factory=dict)
    stats: Callable[[], dict] = lambda: {}
    history: list = field(default_factory=list)
    ask_lock: threading.Lock = field(default_factory=threading.Lock)


def _with_urls(d: dict) -> dict:
    for c in d.get("citations", []):
        c["snapshot_url"] = f"/api/snapshots/{c['snapshot']}" if c.get("snapshot") else None
    return d


def create_app(rt: Runtime) -> FastAPI:
    app = FastAPI(title="AskCam", version="0.1.0")
    app.state.rt = rt

    @app.get("/", response_class=HTMLResponse)
    def index():
        return (STATIC / "index.html").read_text(encoding="utf-8")

    @app.get("/api/health")
    def health():
        f = rt.get_frame()
        return {
            "ok": True,
            "frame_time": f.ts if f else None,
            "events": len(rt.memory),
            **rt.info,
            "stats": rt.stats(),
        }

    @app.get("/api/frame.jpg")
    def frame(max_side: int = 960):
        f = rt.get_frame()
        if f is None:
            raise HTTPException(503, "no frame yet")
        from .vlm import encode_jpeg

        return Response(
            encode_jpeg(f.image, max_side=max_side, quality=80),
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store", "X-Frame-Time": str(f.ts)},
        )

    @app.get("/api/events")
    def events(limit: int = 50):
        return [e.to_dict() for e in rt.memory.all()[-limit:]][::-1]

    @app.get("/api/snapshots/{name}")
    def snapshot(name: str):
        if rt.snapshot_dir is None or "/" in name or "\\" in name or ".." in name:
            raise HTTPException(404)
        p = rt.snapshot_dir / name
        if not p.is_file():
            raise HTTPException(404)
        return FileResponse(p, media_type="image/jpeg")

    @app.post("/api/ask")
    def ask(req: AskRequest):
        q = req.question.strip()
        if not q:
            raise HTTPException(400, "empty question")
        if len(q) > 500:
            raise HTTPException(400, "question too long")
        with rt.ask_lock:  # one question at a time on an 8 GB device
            ans = rt.agent.ask(q)
        d = _with_urls(ans.to_dict())
        d["asked_at"] = time.time()
        rt.history.append(d)
        log.info("Q=%r intent=%s latency=%.2fs", q, d["intent"], d["latency_s"])
        return d

    @app.get("/api/history")
    def history():
        return rt.history

    return app
