import re
from types import SimpleNamespace

import numpy as np
import pytest

from askcam.agent import AskAgent, extract_count_object, parse_time_range, route, search_text
from askcam.detector import FakeDetector
from askcam.embed import HashEmbedder
from askcam.memory import EventMemory, fmt_ts
from askcam.vlm import FakeVLM

NOW = 1_800_000_000.0


# ------------------------------------------------------------------ routing (no VLM involved)


@pytest.mark.parametrize(
    "question,intent,tool",
    [
        ("What is happening right now?", "describe", "describe_now"),
        ("Is the loading dock blocked?", "describe", "describe_now"),
        ("Is anyone wearing a hard hat?", "describe", "describe_now"),
        ("How many people are waiting?", "count", "count"),
        ("Count the cars in the lot", "count", "count"),
        ("number of trucks at the gate?", "count", "count"),
        ("Describe what happened in the last minute", "search", "search_events"),
        ("When did the truck arrive?", "search", "search_events"),
        ("Did anyone use the forklift in the past 10 minutes?", "search", "search_events"),
        ("Anything unusual since 08:30?", "search", "search_events"),
        ("What happened 5 minutes ago?", "search", "search_events"),
        ("How many people came in the last 5 minutes?", "count_history", "search_events"),
        ("Take a snapshot", "snapshot", "snapshot"),
        ("Save the frame please", "snapshot", "snapshot"),
    ],
)
def test_router_picks_the_right_tool(question, intent, tool):
    plan = route(question, NOW)
    assert plan.intent == intent
    assert [c.name for c in plan.calls] == [tool]


def test_last_minute_range():
    t0, t1, matched = parse_time_range("describe what happened in the last minute", NOW)
    assert (t0, t1) == (NOW - 60, NOW) and "last minute" in matched


@pytest.mark.parametrize(
    "q,seconds",
    [
        ("in the last 10 minutes", 600),
        ("over the past hour", 3600),
        ("the last 30 seconds", 30),
        ("during the last two hours", 7200),
        ("in the past few minutes", 180),
    ],
)
def test_relative_ranges(q, seconds):
    t0, t1, _ = parse_time_range(q, NOW)
    assert t1 == NOW and t0 == pytest.approx(NOW - seconds)


def test_ago_window_and_since():
    t0, t1, _ = parse_time_range("what happened 10 minutes ago", NOW)
    assert t0 < NOW - 600 < t1 <= NOW
    t0, t1, _ = parse_time_range("since 08:30", NOW)
    assert fmt_ts(t0) == "08:30:00" and t1 == NOW


def test_no_time_phrase():
    assert parse_time_range("is the door open?", NOW) is None


@pytest.mark.parametrize(
    "q,obj",
    [
        ("how many people are waiting?", "people"),
        ("how many red cars are there", "cars"),
        ("count the forklifts", "forklifts"),
        ("how many traffic lights are visible", "traffic lights"),
        ("number of trucks at the gate", "trucks"),
    ],
)
def test_count_object_extraction(q, obj):
    assert extract_count_object(q) == obj


def test_search_text_strips_time_and_generic_words():
    assert search_text("describe what happened in the last minute", "in the last minute") == ""
    assert "truck" in search_text("when did the truck arrive?")


# ------------------------------------------------------------------ full agent with fakes


class Clock:
    def __init__(self, t):
        self.t = t

    def __call__(self):
        return self.t


def build(responder=None, counts=None, events=()):
    vlm = FakeVLM(responder)
    mem = EventMemory(HashEmbedder())
    for dt, cap, c in events:
        mem.add(NOW + dt, cap, counts=c, snapshot=f"ev{int(-dt)}.jpg")
    frame = SimpleNamespace(image=np.zeros((360, 640, 3), np.uint8), ts=NOW, index=7)
    snaps = []

    def save(f):
        snaps.append(f.ts)
        return f"live{len(snaps)}.jpg"

    busy = []
    agent = AskAgent(
        vlm,
        mem,
        FakeDetector(counts or {"person": 3, "car": 1}),
        get_frame=lambda: frame,
        save_snapshot=save,
        clock=Clock(NOW),
        on_busy=busy.append,
    )
    return agent, vlm, snaps, busy


EVENTS = [
    (-300, "An empty loading dock.", {}),
    (-50, "A white truck backs up to the loading dock.", {"truck": 1}),
    (-30, "Two workers unload boxes from the truck.", {"person": 2, "truck": 1}),
    (-10, "A forklift moves a pallet into the warehouse.", {"person": 1}),
]


def test_describe_now_uses_vlm_on_live_frame_and_cites_it():
    agent, vlm, snaps, busy = build(lambda p, img: "Yes, a pallet blocks the dock door.")
    a = agent.ask("Is the loading dock blocked?")
    assert a.intent == "describe" and vlm.calls[0]["kind"] == "image"
    assert "Is the loading dock blocked?" in vlm.calls[0]["prompt"]
    assert a.answer.endswith(f"[{fmt_ts(NOW)}]")
    assert a.citations[0].snapshot == "live1.jpg"
    assert a.states == ["ROUTE", "TOOLS", "COMPOSE", "DONE"]
    assert busy == [True, False]  # captioning is paused while answering


def test_count_uses_detector_not_vlm():
    agent, vlm, _, _ = build(counts={"person": 4, "car": 2})
    a = agent.ask("How many people are waiting?")
    assert a.intent == "count" and vlm.calls == []
    assert a.tool_calls[0].result["count"] == 4
    assert "4 people" in a.answer and f"[{fmt_ts(NOW)}]" in a.answer


def test_count_group_alias_sums_classes():
    agent, _, _, _ = build(counts={"car": 2, "truck": 1, "person": 5})
    a = agent.ask("how many vehicles are there?")
    assert a.tool_calls[0].result["count"] == 3


def test_count_unknown_object_falls_back_to_vlm():
    agent, vlm, _, _ = build(lambda p, img: "2 forklifts are visible.")
    a = agent.ask("How many forklifts are there?")
    r = a.tool_calls[0].result
    assert r["method"] == "vlm" and r["count"] == 2 and vlm.calls[0]["kind"] == "image"
    assert "VLM estimate" in a.answer


def test_search_last_minute_summarises_only_events_in_range():
    seen = {}

    def responder(prompt, has_image):
        seen["prompt"] = prompt
        return (
            f"A truck arrived [{fmt_ts(NOW - 50)}], workers unloaded it [{fmt_ts(NOW - 30)}] "
            f"and a forklift moved a pallet [{fmt_ts(NOW - 10)}]."
        )

    agent, vlm, _, _ = build(responder, events=EVENTS)
    a = agent.ask("Describe what happened in the last minute")
    assert a.intent == "search" and vlm.calls[0]["kind"] == "text"
    assert "empty loading dock" not in seen["prompt"]  # 5 minutes old: outside the range
    assert [c.time for c in a.citations] == [fmt_ts(NOW - 50), fmt_ts(NOW - 30), fmt_ts(NOW - 10)]
    assert all(c.snapshot for c in a.citations)


def test_search_removes_invented_citations():
    agent, _, _, _ = build(
        lambda p, img: f"The truck came at [23:59:59] and [{fmt_ts(NOW - 50)}].", events=EVENTS
    )
    a = agent.ask("When did the truck arrive?")
    assert "[23:59:59]" not in a.answer
    assert fmt_ts(NOW - 50) in a.answer
    assert all(c.time in a.answer for c in a.citations)


def test_search_without_citations_gets_sources_appended():
    agent, _, _, _ = build(lambda p, img: "A truck was unloaded.", events=EVENTS)
    a = agent.ask("what happened in the last minute?")
    assert "Sources:" in a.answer and re.search(r"\[\d{2}:\d{2}:\d{2}\]", a.answer)


def test_search_with_empty_memory_does_not_call_vlm():
    agent, vlm, _, _ = build()
    a = agent.ask("What happened in the last 5 minutes?")
    assert vlm.calls == [] and "no recorded events" in a.answer


def test_count_history_uses_stored_counts():
    agent, vlm, _, _ = build(events=EVENTS)
    a = agent.ask("How many workers were there in the last minute?")
    assert a.intent == "count_history" and vlm.calls == []
    assert "at most 2 workers" in a.answer and fmt_ts(NOW - 30) in a.answer


def test_snapshot_tool():
    agent, vlm, snaps, _ = build()
    a = agent.ask("take a snapshot")
    assert a.intent == "snapshot" and snaps == [NOW] and vlm.calls == []
    assert a.citations[0].snapshot == "live1.jpg"


def test_tool_failure_is_reported_not_raised():
    def boom(prompt, has_image):
        raise ConnectionError("ollama down")

    agent, _, _, busy = build(boom)
    a = agent.ask("Is the door open?")
    assert "describe_now tool failed" in a.answer and "ollama down" in a.answer
    assert busy == [True, False]


def test_no_frame_yet():
    agent, _, _, _ = build()
    agent.get_frame = lambda: None
    a = agent.ask("How many people?")
    assert "no camera frame" in a.answer
