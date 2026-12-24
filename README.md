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

## Results (measured on a Jetson Orin Nano 8 GB)

All numbers below are copied from [`results/summary.md`](results/summary.md), which
`scripts/make_summary.py` generates from the raw logs in `results/raw/`. Hardware: Jetson Orin Nano 8 GB,
JetPack 6.0 (L4T R36.3), `nvpmodel` mode **15W**, Ollama 0.40.24 (docker, GPU), unit `dfl-worker2`
unless stated. A second unit (`dfl-worker3`) reproduced the Qwen3-VL numbers (accuracy identical, image
TTFT p50 2.46 s vs 2.48 s, decode 26.5 vs 26.1 tok/s).

### VLM comparison (60 VQAv2 questions, one image each)

| Model (Ollama tag, quant) | VQA accuracy | Exact match | TTFT, 1 image p50 / p95 | Decode tok/s mean (min-max) | Peak RAM above idle | Board power idle / active | Licence |
|---|---|---|---|---|---|---|---|
| **Qwen3-VL-2B-Instruct** (`qwen3-vl:2b-instruct`, Q4_K_M) | **80.7%** | 73.3% | 2.48 / 2.56 s | 26.1 (15.8-30.9) | 3276 MB | 3.1 / 13.9 W | Apache-2.0 |
| Gemma 3 4B (`gemma3:4b`, Q4_K_M) | 65.5% | 55.0% | 2.47 / 2.50 s | 14.4 (14.4-14.5) | 4067 MB | 3.2 / 14.6 W | Gemma Terms of Use |
| moondream2 (`moondream`, Q4_0), shared prompt | 2.0% | 0.0% | 0.80 / 0.82 s | 46.6 (46.4-47.5) | 2108 MB | 3.3 / 14.6 W | Apache-2.0 |
| moondream2, its plain prompt | 18.7% | 15.0% | 0.79 / 0.80 s | 46.6 (46.3-47.0) | 1811 MB | 3.1 / 14.7 W | Apache-2.0 |

Accuracy by answer type, Qwen3-VL / Gemma 3: yes/no 99.5% / 88.0%, number 70.0% / 63.5%, other 72.5% / 45.0%.
moondream returned an empty answer for 52 of 60 questions with the shared prompt and 27 of 60 with the bare
question, so its low score is mostly a format-following failure in this Ollama build, not only weak vision.
Gemma 3 4B could not run on the second unit, which had another 1.7 GB service resident: the benchmark's
memory guard stopped it during warm-up (MemAvailable 799 MB).

**Recommendation: Qwen3-VL-2B-Instruct** (the default). It is the most accurate of the three on this set,
decodes about 1.8x faster than Gemma 3 4B with about 0.8 GB less memory, leaves room for the detector and the
app on the 8 GB board, and is Apache-2.0. Gemma 3 4B brings no accuracy gain here and has the tightest
memory margin. moondream2 is the fastest (0.8 s to first token) but did not follow answer-format instructions
reliably here.

### Agent end to end (AskCam on the Jetson, Qwen3-VL-2B, 21 questions)

| Question type (tool) | Agent latency p50 / p95 | VLM first token p50 |
|---|---|---|
| "How many people / cars?" (`count`, YOLOX-tiny on CPU) | 0.11 / 0.15 s | no VLM call |
| "What is happening right now?", "Is the road blocked?" (`describe_now`) | 4.48 / 5.50 s | 3.26 s |
| "What happened in the last minute?", "When did we last see a taxi?" (`search_events`) | 4.99 / 6.75 s | 2.30 s |
| "Take a snapshot" (`snapshot`) | 0.01 / 0.01 s | no VLM call |

Background keyframe captioning ran during the questions: 26 captions, caption latency p50 3.61 s / p95 4.02 s.

`count` runs YOLOX-tiny (416x416) on the Jetson CPU with ONNX Runtime: 74.8 ms p50 / 81.1 ms p95 per
720p frame including pre/post-processing (YOLOX-s at 640x640: 272.7 / 305.6 ms; 100 frames each).

### Soak test: 1 hour, full stack

`docker compose up` on the Jetson for 60 min. The app captioned 473 keyframes and answered 52 questions
(one per minute, all four tools) with 0 errors; slowest answer 6.47 s. MemAvailable went from 2318 MB to
2226 MB and stayed between 2182 and 2290 MB after a 5 min warm-up (least-squares slope -15.0 MB/h). Swap
went from 40 to 47 MB. That is flat, compared with the roughly 130 MB lost per image request before the
`LLAMA_ARG_CACHE_RAM=0` fix (see Limitations). Log: `results/raw/dfl-worker2/soak/`.

### Evaluation protocol

* **Data**: 60 questions from the VQAv2 validation split, sampled once with seed 2026 (20 yes/no, 20 number,
  20 other; one question per image), their COCO val2014 images, plus 2 separate warm-up images
  (`bench/prepare_vqa.py`, `bench/vqa_eval_60.json`).
* **Prompt**: `"<question>
Answer the question using a single word or number."`, greedy decoding (temperature
  0, seed 0), at most 16 new tokens, `num_ctx` 4096. moondream was also run with the bare question.
* **Scoring** (`bench/vqa_score.py`, same for every model): first line of the reply; yes/no reduced to that
  word; official VQA normalisation (lower case, punctuation, number words to digits, articles). *VQA accuracy*
  is the official metric, the mean over the 10 leave-one-out subsets of min(1, matching humans / 3).
  *Exact match* compares with the majority answer.
* **Latency**: time to first token measured on the client (request sent until the first streamed token),
  so it includes image decode, vision encoder and prefill. Decode tok/s comes from Ollama's counters over
  10 image captions of up to 128 tokens. Models were warmed up on images outside the eval set.
* **Memory and power**: `tegrastats` every 200 ms. RAM is the board total (CPU and GPU share the 8 GB),
  reported as peak minus idle before the model loaded. Power is VDD_IN (whole module), mean over the
  timed phases.
* Raw per-request logs, tegrastats logs and stdout are in `results/raw/dfl-worker2/` and
  `results/raw/dfl-worker3/`.


## Limitations

* **Hallucination.** Small VLMs state wrong details with confidence. In the benchmark's event-log summary
  test Qwen3-VL-2B wrote "the dock was empty again at 10:01:10", while the log says a forklift was moving
  at 10:01:10 and the dock was empty at 10:01:40. AskCam reduces the damage by citing timestamps (so a
  user can check the snapshot), dropping invented citations, answering counts with a detector instead of
  the VLM, and telling the VLM to say when it cannot tell, but it does not eliminate it. Seen live on the
  Jetson (logs in `results/raw/dfl-worker2/agent/` and `.../demo/`): "Is the road blocked?" was answered
  "yes" for a street with traffic moving normally, and also "yes" once while the camera showed the mall
  (once "cannot tell"); mall captions mentioned "a few vehicles" and the detector reported a "train" there.
  Do not use it for safety-critical decisions without a human check.
* **Retrieval.** "When did we last see a taxi?" cited [19:02:18] although a newer caption (19:03:32) also
  mentions a taxi: search ranks by similarity and keeps the top hits, and the VLM picked from those. A
  "last/first occurrence" query type would fix this.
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
