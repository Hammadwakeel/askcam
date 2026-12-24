# AskCam: ask your cameras questions, fully offline, on a Jetson Orin Nano

![AskCam demo: questions and answers on a Jetson Orin Nano](media/demo.gif)

AskCam is a vision-language assistant for cameras that runs entirely on an **NVIDIA Jetson Orin Nano 8 GB**.
You type a question ("how many cars are there?", "is the road blocked?", "what happened in the last
minute?") and an agent answers it from the live frame, a fast object detector and a rolling memory of
captioned keyframes. Every answer cites the timestamps of the frames it used and shows those snapshots.
No video leaves the device.

Full demo (real time, no cuts): [`media/demo.mp4`](media/demo.mp4).

## Problem and buyers

Businesses with cameras want answers, not more footage to watch: *is the loading dock blocked? how many
people are queueing? what happened at the gate in the last ten minutes?* Cloud video AI means streaming
private video off-site (bandwidth, privacy law, vendor lock-in). Small vision-language models (VLMs) now fit
on a 15 W edge module, so this can run next to the camera.

Typical buyers: retail and hospitality (queues, occupancy), warehouses and logistics (dock and aisle status),
facilities and security integrators (natural-language search over events), smart-city and parking operators,
and on-premises or air-gapped sites (healthcare, industrial plants) where video cannot leave the building.

## What it does

* **Frame grabber** for files and RTSP streams (reconnects, keeps only the newest frame).
* **Keyframe sampler** (scene-change score from a 64x36 thumbnail difference and a colour-histogram distance,
  plus a heartbeat): only frames that changed are captioned.
* **Rolling event memory**: timestamped keyframe captions, detector counts, text embeddings
  (all-MiniLM via Ollama, or an offline hashing embedder) and snapshots; hybrid search by time range and text.
* **Question-answering agent**, an explicit state machine `ROUTE -> TOOLS -> COMPOSE -> DONE` with four tools:
  * `describe_now(question)`: the VLM looks at the live frame;
  * `count(object)`: YOLOX on the live frame (VLM fallback for objects outside the 80 COCO classes);
  * `search_events(t0, t1, text)`: the event memory, then the VLM summarises only the retrieved log lines;
  * `snapshot()`: saves the live frame.

  The router is deterministic (regexes plus a time-phrase parser: "last 10 minutes", "since 08:30",
  "5 minutes ago"), so tool choice is unit-tested and costs no VLM call. Answers cite `[HH:MM:SS]`;
  citations the VLM invents (times not in the evidence) are removed.
* **FastAPI backend + single-page chat UI** (live frame, event memory, answers with latency and cited
  snapshots), a CLI, and `docker compose up` to run everything on the Jetson.

## Architecture

```mermaid
flowchart LR
  cam[Camera<br/>RTSP or file] --> grab[Frame grabber<br/>latest frame]
  grab --> samp[Keyframe sampler<br/>scene change + heartbeat]
  samp -->|keyframe| det[YOLOX-tiny<br/>ONNX Runtime]
  samp -->|keyframe| cap[VLM caption]
  det --> mem[(Event memory<br/>captions, counts,<br/>embeddings, snapshots)]
  cap --> mem
  ui[Chat UI] -->|question| api[FastAPI /api/ask]
  api --> agent{Agent<br/>ROUTE - TOOLS - COMPOSE}
  agent -->|describe_now| vlm[VLM on Ollama<br/>Jetson GPU]
  agent -->|count| det
  agent -->|search_events| mem
  agent -->|snapshot| grab
  vlm --> agent
  agent -->|answer + cited timestamps + snapshots| ui
  subgraph Jetson Orin Nano 8 GB
    grab
    samp
    det
    cap
    mem
    api
    agent
    vlm
  end
```

User questions have priority: while the agent answers, background captioning pauses and keeps only the
newest pending keyframe.

## Quick start

On a Jetson Orin Nano with JetPack 6 (L4T R36), docker and the NVIDIA container runtime:

```bash
git clone <this repo> askcam && cd askcam
docker compose up -d            # Ollama (GPU) + model pull + AskCam; first start downloads ~2.5 GB
open http://<jetson-ip>:8080    # chat UI
```

Use your own camera with `ASKCAM_SOURCE=rtsp://user:pass@<camera-ip>/stream docker compose up -d`
(keep credentials in an untracked `.env`). Pick another VLM with `ASKCAM_VLM_MODEL=gemma3:4b`.

CLI against a running server:

```bash
askcam ask "how many people are there?" --server http://<jetson-ip>:8080
```

Development on any PC (no GPU: fake VLM, real detector and UI):

```bash
python -m venv .venv && . .venv/bin/activate && pip install -e ".[dev]"
askcam fetch --demo-feed media_in/camera.mp4      # YOLOX-tiny (sha256-checked) + demo clips
askcam serve --fake --source media_in/camera.mp4  # http://localhost:8080
pytest -q && ruff check .
```

Configuration is by `ASKCAM_*` environment variables (see `askcam/config.py`): source, VLM model, sampler
thresholds, VLM timeout (120 s per request), queue timeout (a second question waits at most 30 s, then gets
HTTP 503), ports.

<!-- RESULTS -->

## Limitations

* **Hallucination.** Small VLMs state wrong details with confidence. In the benchmark's event-log summary
  test Qwen3-VL-2B wrote "the dock was empty again at 10:01:10", while the log says a forklift was moving
  at 10:01:10 and the dock was empty at 10:01:40. AskCam reduces the damage by citing timestamps (so a
  user can check the snapshot), dropping invented citations, answering counts with a detector instead of
  the VLM, and telling the VLM to say when it cannot tell, but it does not eliminate it. Do not use it for
  safety-critical decisions without a human check.
* **Latency.** A question that needs the VLM takes seconds, not milliseconds (see the agent table). The
  board answers one question at a time; background captioning pauses meanwhile, so the event memory has
  gaps during busy periods.
* **Counting.** YOLOX-tiny at 416x416 misses small, distant people; counts in wide scenes are lower bounds.
  Objects outside COCO's 80 classes (forklifts, pallets) fall back to a VLM estimate, which is less reliable.
* **Memory is captions.** Search is over one-sentence captions of keyframes, not raw video; anything the
  caption missed cannot be found later. Fast events between keyframes can be missed entirely.
* **Evaluation size.** 60 VQAv2 questions give a coarse comparison (one question changes accuracy by about
  1.7 points), on COCO photos rather than CCTV footage.
* **Runtime pitfall.** Ollama 0.40 runs llama-server, whose RAM prompt cache kept about 125 MB of KV state per
  distinct image prompt; on the 8 GB board 18 image requests exhausted RAM and swap and the board reset.
  The compose file sets `LLAMA_ARG_CACHE_RAM=0` (memory then stays flat; logs in
  `results/raw/incident_2026-12-19/`). Keep it if you change versions.

## Repository layout

```
askcam/        package: grabber, sampler, memory, embed, vlm, detector, agent, pipeline, server, cli, assets
askcam/static/ single-page chat UI
bench/         VLM benchmark, VQA subset + scorer, leak probe, agent and detector benchmarks
scripts/       Jetson helpers, summary generator, demo recorder
tests/         pytest (VLM and detector mocked)
results/       raw benchmark logs + generated summary.md
media/         demo video/GIF and SOURCES.md
docker/        pinned Jetson Dockerfile and requirements
```

## Licences

Code: MIT, see [LICENSE](LICENSE). Models are downloaded at run time and keep their own licences:

| Component | Licence |
|---|---|
| Qwen3-VL-2B-Instruct (default VLM) | Apache-2.0 |
| moondream2 | Apache-2.0 |
| Gemma 3 4B | [Gemma Terms of Use](https://ai.google.dev/gemma/terms) (and prohibited-use policy) |
| all-MiniLM-L6-v2 embeddings | Apache-2.0 |
| YOLOX-tiny / YOLOX-s (Megvii) | Apache-2.0 |
| Ollama | MIT |

Evaluation data (VQAv2 annotations CC BY 4.0, COCO images under Flickr terms) and the demo clips (Pexels
License) are listed with URLs in [`media/SOURCES.md`](media/SOURCES.md); none of the raw inputs are committed.
