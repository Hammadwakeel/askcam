import json

import numpy as np

from askcam.embed import HashEmbedder
from askcam.memory import EventMemory

T0 = 1_800_000_000.0  # fixed epoch for reproducible tests

CAPTIONS = [
    (0, "An empty loading dock with a closed roller door.", {}),
    (20, "A white delivery truck backs up to the loading dock.", {"truck": 1}),
    (40, "Two workers unload boxes from the truck onto a pallet.", {"person": 2, "truck": 1}),
    (60, "A forklift carries a pallet across the warehouse floor.", {"person": 1}),
    (80, "The loading dock is empty again; boxes are stacked by the door.", {}),
    (100, "A man in a yellow vest walks past the parked forklift.", {"person": 1}),
]


def make_memory(tmp_path=None):
    m = EventMemory(HashEmbedder(), data_dir=str(tmp_path) if tmp_path else None)
    for dt, cap, counts in CAPTIONS:
        m.add(T0 + dt, cap, counts=counts, snapshot=f"s{dt}.jpg")
    return m


def test_hash_embedder_is_normalised_and_deterministic():
    e = HashEmbedder()
    a = e.embed(["a truck at the dock", "a truck at the dock"])
    assert np.allclose(a[0], a[1])
    assert np.isclose(np.linalg.norm(a[0]), 1.0)


def test_time_range_filter_is_inclusive_and_chronological():
    m = make_memory()
    hits = m.search(T0 + 20, T0 + 60)
    assert [h.event.caption.split()[1] for h in hits] == ["white", "workers", "forklift"]
    assert [h.event.ts for h in hits] == sorted(h.event.ts for h in hits)


def test_text_search_ranks_relevant_events():
    m = make_memory()
    hits = m.search(text="forklift", k=2)
    caps = [h.event.caption for h in hits]
    assert all("forklift" in c for c in caps)
    assert len(caps) == 2


def test_text_search_uses_detector_counts():
    m = make_memory()
    hits = m.search(text="truck", k=3)
    assert {h.event.id for h in hits} >= {2, 3}


def test_text_and_time_combined():
    m = make_memory()
    hits = m.search(T0 + 50, T0 + 200, text="forklift")
    assert [h.event.id for h in hits] == [4, 6]


def test_irrelevant_query_returns_nothing():
    m = make_memory()
    assert m.search(text="giraffe zebra elephant", min_score=0.3) == []


def test_empty_text_thins_evenly_and_keeps_endpoints():
    m = make_memory()
    hits = m.search(text="", k=3)
    ids = [h.event.id for h in hits]
    assert ids[0] == 1 and ids[-1] == 6 and len(ids) == 3


def test_empty_range():
    m = make_memory()
    assert m.search(T0 + 1000, T0 + 2000, "truck") == []


def test_rolling_window_drops_oldest():
    m = EventMemory(HashEmbedder(), max_events=3)
    for i in range(5):
        m.add(T0 + i, f"event {i}")
    assert [e.caption for e in m.all()] == ["event 2", "event 3", "event 4"]
    assert m.get(1) is None and m.get(5).caption == "event 4"


def test_persists_jsonl(tmp_path):
    make_memory(tmp_path)
    lines = (tmp_path / "events.jsonl").read_text().splitlines()
    assert len(lines) == len(CAPTIONS)
    first = json.loads(lines[0])
    assert first["snapshot"] == "s0.jpg" and "time" in first
