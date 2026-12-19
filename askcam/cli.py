"""Command line: ``askcam serve`` (camera + API + UI) and ``askcam ask`` (query a running server)."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path


def build_runtime(s, fake: bool = False):
    from .agent import AskAgent
    from .detector import FakeDetector, YoloxDetector
    from .embed import HashEmbedder, make_embedder
    from .grabber import FrameGrabber
    from .memory import EventMemory
    from .pipeline import CameraPipeline, SnapshotStore
    from .sampler import KeyframeSampler
    from .server import Runtime
    from .vlm import FakeVLM, OllamaVLM

    data = Path(s.data_dir)
    data.mkdir(parents=True, exist_ok=True)
    if fake:
        vlm, embedder = FakeVLM(), HashEmbedder()
    else:
        vlm = OllamaVLM(
            s.ollama_url,
            s.vlm_model,
            num_ctx=s.vlm_num_ctx,
            timeout_s=s.vlm_timeout_s,
            max_side=s.image_max_side,
        )
        embedder = make_embedder(s.ollama_url, s.embed_model)
    detector = None
    if s.detector == "yolox" and Path(s.detector_model).is_file():
        detector = YoloxDetector(s.detector_model, conf=s.detector_conf)
    elif fake:
        detector = FakeDetector({"person": 2})
    memory = EventMemory(embedder, max_events=s.memory_max_events, data_dir=str(data))
    snapshots = SnapshotStore(memory.snapshot_dir)
    grabber = FrameGrabber(s.source, loop=s.loop, realtime=s.realtime)
    sampler = KeyframeSampler(s.scene_threshold, s.min_interval_s, s.max_interval_s)
    pipeline = CameraPipeline(grabber, sampler, vlm, detector, memory, snapshots)
    agent = AskAgent(
        vlm,
        memory,
        detector,
        get_frame=grabber.latest,
        save_snapshot=snapshots.save,
        on_busy=pipeline.set_busy,
    )
    info = {
        "vlm_model": getattr(vlm, "model", "?"),
        "embedder": type(embedder).__name__,
        "detector": (
            f"YOLOX ({detector.provider})"
            if isinstance(detector, YoloxDetector)
            else type(detector).__name__
            if detector
            else None
        ),
        "source": Path(s.source).name if "://" not in s.source else "rtsp stream",
    }

    def stats():
        return {**pipeline.stats, "grabber_fps": round(grabber.fps, 2), "frames": grabber.frames}

    rt = Runtime(
        ask_queue_timeout_s=s.ask_queue_timeout_s,
        agent=agent,
        memory=memory,
        get_frame=grabber.latest,
        snapshot_dir=memory.snapshot_dir,
        info=info,
        stats=stats,
    )
    return rt, grabber, pipeline


def cmd_serve(args) -> int:
    import uvicorn

    from .config import Settings
    from .server import create_app

    s = Settings.from_env(
        source=args.source,
        vlm_model=args.model,
        ollama_url=args.ollama,
        port=args.port,
        data_dir=args.data_dir,
        detector_model=args.detector_model,
    )
    rt, grabber, pipeline = build_runtime(s, fake=args.fake)
    grabber.start()
    pipeline.start()
    try:
        uvicorn.run(create_app(rt), host=s.host, port=s.port, log_level="info")
    finally:
        pipeline.stop()
        grabber.stop()
    return 0


def cmd_fetch(args) -> int:
    from .assets import build_demo_feed, fetch_detector

    for name in args.detector:
        print("detector:", fetch_detector(name, Path(args.models_dir)))
    if args.demo_feed:
        print("demo feed:", build_demo_feed(Path(args.raw_dir), Path(args.demo_feed)))
    return 0


def cmd_ask(args) -> int:
    import httpx

    r = httpx.post(f"{args.server.rstrip('/')}/api/ask", json={"question": args.question}, timeout=300)
    r.raise_for_status()
    d = r.json()
    if args.json:
        print(json.dumps(d, indent=2))
    else:
        print(d["answer"])
        print(
            f"  intent={d['intent']} latency={d['latency_s']:.2f}s "
            f"tools={[t['name'] for t in d['tool_calls']]}"
        )
        for c in d["citations"]:
            print(f"  [{c['time']}] {c.get('snapshot_url') or ''} {c.get('caption') or ''}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="askcam", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("serve", help="run camera pipeline + API + chat UI")
    sp.add_argument("--source", help="video file or rtsp:// URL")
    sp.add_argument("--model", help="Ollama VLM tag, e.g. qwen3-vl:2b")
    sp.add_argument("--ollama", help="Ollama URL")
    sp.add_argument("--port", type=int)
    sp.add_argument("--data-dir")
    sp.add_argument("--detector-model")
    sp.add_argument("--fake", action="store_true", help="fake VLM (no GPU needed), for UI work")
    sp.set_defaults(func=cmd_serve)
    sf = sub.add_parser("fetch", help="download detector weights (sha256-checked) and the demo feed")
    sf.add_argument("--detector", nargs="*", default=["yolox_tiny"], choices=["yolox_s", "yolox_tiny"])
    sf.add_argument("--models-dir", default="models")
    sf.add_argument("--demo-feed", default="", help="e.g. media_in/camera.mp4 (downloads 2 Pexels clips)")
    sf.add_argument("--raw-dir", default="media_in/raw")
    sf.set_defaults(func=cmd_fetch)
    sa = sub.add_parser("ask", help="ask a running AskCam server")
    sa.add_argument("question")
    sa.add_argument("--server", default="http://localhost:8080")
    sa.add_argument("--json", action="store_true")
    sa.set_defaults(func=cmd_ask)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
