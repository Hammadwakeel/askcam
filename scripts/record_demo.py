"""Record the demo: drive the real AskCam UI (served by the Jetson) in Chrome and screen-record it.

Types each question into the chat box, waits for the Jetson's answer, pauses so it can be read, and
saves Playwright's screen recording plus the server's /api/history (the raw log of this session).
Then encodes media/demo.mp4 (H.264) and media/demo.gif with ffmpeg. No cuts, no speed-up: the
video runs in real time, so the latencies seen on screen are the real ones.

    python scripts/record_demo.py --server http://<jetson-ip>:8080 --ffmpeg <path-to-ffmpeg>
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path

import httpx
from playwright.sync_api import sync_playwright

QUESTIONS = [
    "What is happening right now?",
    "How many cars are there?",
    "Is the road blocked?",
    "What happened in the last minute?",
    "How many people are there?",
    "When did we last see a taxi?",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--ffmpeg", default="ffmpeg")
    ap.add_argument("--out-dir", default="media")
    ap.add_argument("--log-dir", default="results/raw/demo")
    ap.add_argument("--min-events", type=int, default=6)
    ap.add_argument("--read-pause-s", type=float, default=3.0)
    ap.add_argument("--questions", nargs="*", default=QUESTIONS)
    ap.add_argument(
        "--wait-for-scene", default="", help="optional: wait until the latest caption contains this"
    )
    args = ap.parse_args()
    out_dir, log_dir = Path(args.out_dir), Path(args.log_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    tmp = log_dir / "video_tmp"
    shutil.rmtree(tmp, ignore_errors=True)

    c = httpx.Client(base_url=args.server, timeout=30)
    while c.get("/api/health").json()["events"] < args.min_events:
        time.sleep(3)
    if args.wait_for_scene:
        while args.wait_for_scene not in (c.get("/api/events", params={"limit": 1}).json() or [{}])[0].get(
            "caption", ""
        ):
            time.sleep(1)
    n_hist = len(c.get("/api/history").json())

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        ctx = browser.new_context(
            viewport={"width": 1280, "height": 720},
            record_video_dir=str(tmp),
            record_video_size={"width": 1280, "height": 720},
        )
        page = ctx.new_page()
        page.goto(args.server)
        page.wait_for_function("document.getElementById('live').naturalWidth > 0", timeout=30000)
        page.wait_for_timeout(2500)
        for q in args.questions:
            page.click("#q")
            page.keyboard.type(q, delay=35)
            page.wait_for_timeout(300)
            page.keyboard.press("Enter")
            page.wait_for_timeout(300)
            page.wait_for_function("!document.getElementById('send').disabled", timeout=180000)
            page.wait_for_timeout(int(args.read_pause_s * 1000))
        page.wait_for_timeout(1500)
        video_path = page.video.path()
        ctx.close()
        browser.close()

    history = c.get("/api/history").json()[n_hist:]
    (log_dir / "demo_session.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
    webm = Path(video_path)
    mp4 = out_dir / "demo.mp4"
    gif = out_dir / "demo.gif"
    subprocess.run(
        [
            args.ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(webm),
            "-c:v",
            "libx264",
            "-preset",
            "slow",
            "-crf",
            "26",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-an",
            str(mp4),
        ],
        check=True,
    )
    pal = log_dir / "palette.png"
    vf = "fps=6,scale=800:-1:flags=lanczos"
    subprocess.run(
        [
            args.ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(mp4),
            "-vf",
            f"{vf},palettegen=max_colors=96",
            str(pal),
        ],
        check=True,
    )
    subprocess.run(
        [
            args.ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(mp4),
            "-i",
            str(pal),
            "-lavfi",
            f"{vf}[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=4",
            str(gif),
        ],
        check=True,
    )
    shutil.rmtree(tmp, ignore_errors=True)
    pal.unlink(missing_ok=True)
    for f in (mp4, gif):
        print(f, f"{f.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
