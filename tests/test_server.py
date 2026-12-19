from types import SimpleNamespace

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
from fastapi.testclient import TestClient  # noqa: E402

from askcam.agent import AskAgent  # noqa: E402
from askcam.detector import FakeDetector  # noqa: E402
from askcam.embed import HashEmbedder  # noqa: E402
from askcam.memory import EventMemory  # noqa: E402
from askcam.server import Runtime, create_app  # noqa: E402
from askcam.vlm import FakeVLM  # noqa: E402


@pytest.fixture()
def client(tmp_path):
    mem = EventMemory(HashEmbedder(), data_dir=str(tmp_path))
    frame = SimpleNamespace(image=np.full((360, 640, 3), 128, np.uint8), ts=1_800_000_000.0, index=1)
    snap_dir = mem.snapshot_dir

    def save(f):
        name = "live.jpg"
        cv2.imwrite(str(snap_dir / name), f.image)
        return name

    mem.add(frame.ts - 5, "A truck at the dock.", counts={"truck": 1}, snapshot="live.jpg")
    agent = AskAgent(
        FakeVLM(),
        mem,
        FakeDetector({"person": 2}),
        get_frame=lambda: frame,
        save_snapshot=save,
        clock=lambda: frame.ts,
    )
    rt = Runtime(
        agent=agent,
        memory=mem,
        get_frame=lambda: frame,
        snapshot_dir=snap_dir,
        info={"vlm_model": "fake-vlm"},
    )
    return TestClient(create_app(rt))


def test_index_and_health(client):
    assert "AskCam" in client.get("/").text
    h = client.get("/api/health").json()
    assert h["ok"] and h["events"] == 1 and h["vlm_model"] == "fake-vlm"


def test_frame_jpeg(client):
    r = client.get("/api/frame.jpg")
    assert r.status_code == 200 and r.content[:2] == b"\xff\xd8"


def test_ask_count_returns_snapshot_url(client):
    d = client.post("/api/ask", json={"question": "how many people are there?"}).json()
    assert d["intent"] == "count" and "2 people" in d["answer"]
    url = d["citations"][0]["snapshot_url"]
    assert client.get(url).status_code == 200
    assert len(client.get("/api/history").json()) == 1


def test_ask_validation(client):
    assert client.post("/api/ask", json={"question": "  "}).status_code == 400
    assert client.post("/api/ask", json={"question": "x" * 501}).status_code == 422
    assert client.post("/api/ask", json={}).status_code == 422


def test_busy_returns_503(client):
    rt = client.app.state.rt
    rt.ask_queue_timeout_s = 0.05
    rt.ask_lock.acquire()
    try:
        r = client.post("/api/ask", json={"question": "how many people?"})
    finally:
        rt.ask_lock.release()
    assert r.status_code == 503 and "busy" in r.json()["detail"]


def test_request_id_header(client):
    r = client.get("/api/health", headers={"x-request-id": "abc123"})
    assert r.headers["X-Request-ID"] == "abc123"


def test_unhandled_errors_become_json_500(tmp_path):
    def broken():
        raise RuntimeError("camera exploded")

    rt = Runtime(agent=None, memory=EventMemory(HashEmbedder()), get_frame=broken)
    c = TestClient(create_app(rt), raise_server_exceptions=False)
    r = c.get("/api/health")
    assert r.status_code == 500 and r.json()["detail"] == "internal error: RuntimeError"


def test_snapshot_path_traversal_blocked(client):
    assert client.get("/api/snapshots/..%2F..%2Fevents.jsonl").status_code == 404
    assert client.get("/api/snapshots/missing.jpg").status_code == 404


def test_events_endpoint(client):
    evs = client.get("/api/events").json()
    assert evs[0]["caption"] == "A truck at the dock." and evs[0]["time"]
