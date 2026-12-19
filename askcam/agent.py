"""Question-answering agent: a small explicit state machine with four tools.

    ROUTE ──> TOOLS ──> COMPOSE ──> DONE
      │          │
      │          ├── describe_now(question)   VLM on the live frame
      │          ├── count(object)            YOLOX on the live frame (VLM fallback for non-COCO objects)
      │          ├── search_events(t0, t1, text)  rolling event memory
      │          └── snapshot()               save the live frame
      └── deterministic router (regex + time-phrase parser), so tool choice is testable and costs no
          VLM call; the VLM is only used where it adds information (looking at a frame, summarising
          events).

Every answer cites the timestamps of the frames/events it used as [HH:MM:SS]; citations that the
VLM invents (times not present in the evidence) are removed.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

from .detector import Detector, resolve_classes
from .memory import EventMemory, fmt_ts

# ---------------------------------------------------------------------------- data types


@dataclass
class ToolCall:
    name: str
    args: dict
    result: Any = None
    latency_s: float = 0.0
    error: str | None = None


@dataclass
class Citation:
    ts: float
    time: str
    snapshot: str | None = None
    caption: str = ""
    event_id: int | None = None


@dataclass
class Answer:
    question: str
    answer: str
    intent: str
    tool_calls: list = field(default_factory=list)
    citations: list = field(default_factory=list)
    latency_s: float = 0.0
    vlm_ttft_s: float | None = None
    vlm_model: str = ""
    states: list = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        for tc in d["tool_calls"]:
            if not isinstance(tc["result"], (str, int, float, bool, type(None), dict, list)):
                tc["result"] = str(tc["result"])
        return d


@dataclass
class Plan:
    intent: str  # describe | count | count_history | search | snapshot
    calls: list  # list[ToolCall] (unexecuted)


# ---------------------------------------------------------------------------- routing

_NUM_WORDS = {
    "a": 1,
    "an": 1,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "fifteen": 15,
    "twenty": 20,
    "thirty": 30,
    "few": 3,
    "couple": 2,
}
_UNITS = {
    "s": 1,
    "sec": 1,
    "secs": 1,
    "second": 1,
    "seconds": 1,
    "m": 60,
    "min": 60,
    "mins": 60,
    "minute": 60,
    "minutes": 60,
    "h": 3600,
    "hr": 3600,
    "hrs": 3600,
    "hour": 3600,
    "hours": 3600,
}
_UNIT_RE = r"(seconds?|secs?|minutes?|mins?|hours?|hrs?)"
_QTY_RE = r"(\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten|fifteen|twenty|thirty|few|couple)"

_RE_LAST = re.compile(
    r"\b(?:in|during|over|for|within)?\s*the\s+(?:last|past|previous)\s+"
    rf"(?:{_QTY_RE}\s+)?(?:of\s+)?{_UNIT_RE}\b"
)
_RE_AGO = re.compile(rf"\b{_QTY_RE}\s+{_UNIT_RE}\s+ago\b")
_HHMM = r"(\d{1,2}):(\d{2})(?::(\d{2}))?"
_RE_SINCE = re.compile(rf"\bsince\s+{_HHMM}\b")
_RE_BETWEEN = re.compile(rf"\bbetween\s+{_HHMM}\s+and\s+{_HHMM}\b")
_RE_RECENT = re.compile(r"\b(recently|just now|a moment ago|lately)\b")
_RE_TODAY = re.compile(r"\b(today|so far|all day)\b")
_RE_PAST_WORDS = re.compile(
    r"\b(happened|happen|earlier|before|history|ago|was there|were there|"
    r"did (?:a|an|the|any|anyone|someone|somebody|anybody|he|she|they|it)|"
    r"has (?:anyone|someone|anybody)|have (?:any|there)|when did|when was|when were|"
    r"what time|at what time|last time|first time|appeared|arrived|"
    r"left (?:the|through|at|from)|entered|came|went)\b"
)
_RE_SNAPSHOT = re.compile(
    r"\b(snapshot|screenshot|take a (?:photo|picture)|"
    r"capture (?:a |the )?(?:frame|image|photo|picture)|save (?:a |the )?(?:frame|image))\b"
)
_RE_COUNT = re.compile(r"\b(how many|count|number of)\b")
_OBJ_END = r"(?=\s+(?:{})\b|\?|$|[.,!])"
_RE_HOW_MANY_OBJ = re.compile(
    r"\bhow many\s+([a-z ]+?)"
    + _OBJ_END.format(
        "are|is|were|was|do|does|did|can|could|in|on|at|there|have|has|waiting|standing|"
        "walking|sitting|visible|right|now|currently|inside|near|by|of"
    )
)
_RE_COUNT_OBJ = re.compile(
    r"\b(?:count|number of)\s+(?:the\s+|all\s+(?:the\s+)?|of\s+)?([a-z ]+?)"
    + _OBJ_END.format(
        "are|is|in|on|at|there|that|who|which|waiting|standing|visible|right|now|currently|inside|near|by"
    )
)
_GENERIC = set(
    "what whats happened happen happening going on describe summarize summarise summary events event "
    "activity anything something tell me show give overview occur occurred has have been there was "
    "were did do does camera scene so far today recently just now please can you could i".split()
)


def _qty(tok: str | None) -> float:
    if tok is None:
        return 1.0
    return float(tok) if tok.isdigit() else float(_NUM_WORDS.get(tok, 1))


def _today_at(now: float, h: str, m: str, s: str | None) -> float:
    lt = time.localtime(now)
    return time.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday, int(h), int(m), int(s or 0), 0, 0, -1))


def parse_time_range(q: str, now: float) -> tuple[float, float, str] | None:
    """Return (t0, t1, matched_text) for time phrases in a lower-cased question, else None."""
    m = _RE_BETWEEN.search(q)
    if m:
        a = _today_at(now, *m.group(1, 2, 3))
        b = _today_at(now, *m.group(4, 5, 6))
        return min(a, b), max(a, b), m.group(0)
    m = _RE_SINCE.search(q)
    if m:
        return _today_at(now, *m.group(1, 2, 3)), now, m.group(0)
    m = _RE_LAST.search(q)
    if m:
        return now - _qty(m.group(1)) * _UNITS[m.group(2)], now, m.group(0)
    m = _RE_AGO.search(q)
    if m:
        delta = _qty(m.group(1)) * _UNITS[m.group(2)]
        win = max(30.0, 0.25 * delta)
        return now - delta - win, min(now, now - delta + win), m.group(0)
    m = _RE_RECENT.search(q)
    if m:
        return now - 120.0, now, m.group(0)
    m = _RE_TODAY.search(q)
    if m:
        lt = time.localtime(now)
        return time.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday, 0, 0, 0, 0, 0, -1)), now, m.group(0)
    return None


def extract_count_object(q: str) -> str | None:
    """'how many people are waiting?' -> 'people'; 'count the red cars' -> 'cars'."""
    m = _RE_HOW_MANY_OBJ.search(q) or _RE_COUNT_OBJ.search(q)
    if not m:
        return None
    words = [w for w in m.group(1).split() if w not in {"the", "a", "an", "of", "all"}]
    if not words:
        return None
    for i in range(len(words)):  # prefer the longest resolvable suffix ("traffic light")
        cand = " ".join(words[i:])
        if resolve_classes(cand):
            return cand
    return words[-1]


def search_text(q: str, matched_time: str = "") -> str:
    """Strip the time phrase and generic question words; '' means 'everything in the range'."""
    if matched_time:
        q = q.replace(matched_time, " ")
    words = re.findall(r"[a-z0-9]+", q)
    keep = [
        w
        for w in words
        if w not in _GENERIC
        and w
        not in {
            "the",
            "a",
            "an",
            "in",
            "of",
            "last",
            "past",
            "minute",
            "minutes",
            "hour",
            "anyone",
            "someone",
            "any",
            "when",
            "time",
            "at",
            "to",
            "is",
            "are",
            "it",
        }
    ]
    return " ".join(keep)


def route(question: str, now: float) -> Plan:
    q = question.lower().strip()
    tr = parse_time_range(q, now)
    is_past = tr is not None or bool(_RE_PAST_WORDS.search(q))
    if _RE_SNAPSHOT.search(q):
        return Plan("snapshot", [ToolCall("snapshot", {})])
    if _RE_COUNT.search(q):
        obj = extract_count_object(q) or "people"
        if is_past:
            t0, t1, matched = tr if tr else (None, now, "")
            return Plan(
                "count_history",
                [ToolCall("search_events", {"t0": t0, "t1": t1, "text": obj, "count_object": obj})],
            )
        return Plan("count", [ToolCall("count", {"object": obj})])
    if is_past:
        t0, t1, matched = tr if tr else (None, now, "")
        return Plan(
            "search", [ToolCall("search_events", {"t0": t0, "t1": t1, "text": search_text(q, matched)})]
        )
    return Plan("describe", [ToolCall("describe_now", {"question": question})])


# ---------------------------------------------------------------------------- prompts

DESCRIBE_PROMPT = (
    "You are AskCam, an assistant that watches a fixed security camera. Answer the question about "
    "this camera frame in one or two short sentences. Only state what is visible; if the image does "
    "not show it, say you cannot tell.\nQuestion: {question}"
)
COUNT_FALLBACK_PROMPT = (
    "Count the {obj} visible in this camera frame. Reply with a number first, then at most one short "
    "sentence. If there are none, reply 0."
)
SEARCH_PROMPT = (
    "You are AskCam, a camera assistant. Below is a log of what the camera saw, one line per keyframe, "
    "as [HH:MM:SS] caption (detector counts). Using ONLY this log, answer the question in at most three "
    "sentences and cite the times you rely on in [HH:MM:SS] format. If the log does not contain the "
    "answer, say so.\n\nLog:\n{log}\n\nQuestion: {question}\nAnswer:"
)
_CITE_RE = re.compile(r"\[(\d{2}:\d{2}:\d{2})\]")


# ---------------------------------------------------------------------------- agent


class AskAgent:
    def __init__(
        self,
        vlm,
        memory: EventMemory,
        detector: Detector | None,
        get_frame: Callable[[], Any],
        save_snapshot: Callable[[Any], str | None],
        clock: Callable[[], float] = time.time,
        on_busy: Callable[[bool], None] | None = None,
    ):
        self.vlm = vlm
        self.memory = memory
        self.detector = detector
        self.get_frame = get_frame  # -> Frame (image, ts) or None
        self.save_snapshot = save_snapshot  # Frame -> snapshot file name
        self.clock = clock
        self.on_busy = on_busy or (lambda busy: None)

    # -- public ---------------------------------------------------------------------------
    def ask(self, question: str) -> Answer:
        t0 = time.perf_counter()
        self.on_busy(True)
        try:
            states = ["ROUTE"]
            plan = route(question, self.clock())
            ans = Answer(
                question=question, answer="", intent=plan.intent, vlm_model=getattr(self.vlm, "model", "")
            )
            states.append("TOOLS")
            for call in plan.calls:
                self._run_tool(call, ans)
                ans.tool_calls.append(call)
            states.append("COMPOSE")
            self._compose(plan, ans)
            states.append("DONE")
            ans.states = states
        finally:
            self.on_busy(False)
        ans.latency_s = time.perf_counter() - t0
        return ans

    # -- tools ----------------------------------------------------------------------------
    def _run_tool(self, call: ToolCall, ans: Answer) -> None:
        t = time.perf_counter()
        try:
            fn = getattr(self, f"tool_{call.name}")
            call.result = fn(ans, **call.args)
        except Exception as e:  # report tool failures in the answer instead of crashing
            call.error = f"{type(e).__name__}: {e}"
        call.latency_s = time.perf_counter() - t

    def _live(self, ans: Answer):
        frame = self.get_frame()
        if frame is None:
            raise RuntimeError("no camera frame available yet")
        snap = self.save_snapshot(frame)
        ans.citations.append(Citation(ts=frame.ts, time=fmt_ts(frame.ts), snapshot=snap))
        return frame

    def tool_describe_now(self, ans: Answer, question: str) -> dict:
        frame = self._live(ans)
        r = self.vlm.ask_image(frame.image, DESCRIBE_PROMPT.format(question=question))
        ans.vlm_ttft_s = r.ttft_s
        return {
            "text": r.text,
            "frame_time": fmt_ts(frame.ts),
            "vlm_s": round(r.total_s, 3),
            "ttft_s": r.ttft_s,
        }

    def tool_count(self, ans: Answer, object: str) -> dict:
        frame = self._live(ans)
        classes = resolve_classes(object)
        if classes and self.detector is not None:
            det = self.detector.detect(frame.image)
            n = det.count(classes)
            return {
                "object": object,
                "classes": classes,
                "count": n,
                "method": "detector",
                "detector_s": round(det.latency_s, 4),
                "frame_time": fmt_ts(frame.ts),
            }
        r = self.vlm.ask_image(frame.image, COUNT_FALLBACK_PROMPT.format(obj=object), max_tokens=40)
        ans.vlm_ttft_s = r.ttft_s
        m = re.search(r"\d+", r.text)
        return {
            "object": object,
            "classes": None,
            "count": int(m.group()) if m else None,
            "method": "vlm",
            "text": r.text,
            "frame_time": fmt_ts(frame.ts),
        }

    def tool_search_events(
        self, ans: Answer, t0: float | None, t1: float | None, text: str, count_object: str | None = None
    ) -> dict:
        query = "" if count_object else text
        hits = self.memory.search(t0, t1, query, k=12 if count_object else 8)
        for h in hits:
            e = h.event
            ans.citations.append(
                Citation(ts=e.ts, time=e.time_str, snapshot=e.snapshot, caption=e.caption, event_id=e.id)
            )
        return {
            "t0": fmt_ts(t0) if t0 else None,
            "t1": fmt_ts(t1) if t1 else None,
            "text": text,
            "n_hits": len(hits),
            "event_ids": [h.event.id for h in hits],
        }

    def tool_snapshot(self, ans: Answer) -> dict:
        frame = self._live(ans)
        return {"frame_time": fmt_ts(frame.ts), "snapshot": ans.citations[-1].snapshot}

    # -- compose --------------------------------------------------------------------------
    def _compose(self, plan: Plan, ans: Answer) -> None:
        call = plan.calls[0]
        if call.error:
            ans.answer = f"Sorry, the {call.name} tool failed: {call.error}"
            return
        res = call.result
        if plan.intent == "snapshot":
            ans.answer = f"Snapshot saved [{res['frame_time']}]."
        elif plan.intent == "describe":
            ans.answer = f"{res['text']} [{res['frame_time']}]"
        elif plan.intent == "count":
            obj, n = res["object"], res["count"]
            if res["method"] == "detector":
                ans.answer = f"I count {n} {obj} in the live frame [{res['frame_time']}] (YOLOX detector)."
            elif n is None:
                ans.answer = f"I could not count {obj}: {res['text']} [{res['frame_time']}]"
            else:
                ans.answer = (
                    f"About {n} {obj} in the live frame [{res['frame_time']}] (VLM estimate; "
                    f"'{obj}' is not a detector class)."
                )
        elif plan.intent == "count_history":
            self._compose_count_history(call, ans)
        elif plan.intent == "search":
            self._compose_search(call, ans)

    def _range_text(self, call: ToolCall) -> str:
        r = call.result
        if r["t0"]:
            return f"between {r['t0']} and {r['t1']}"
        return "so far"

    def _compose_count_history(self, call: ToolCall, ans: Answer) -> None:
        obj = call.args["count_object"]
        classes = resolve_classes(obj) or [obj]
        evs = [c for c in ans.citations if c.event_id is not None]
        if not evs:
            ans.answer = f"I have no recorded keyframes {self._range_text(call)}."
            return
        counts = []
        for c in evs:
            e = self.memory.get(c.event_id)
            n = sum((e.counts or {}).get(k, 0) for k in classes) if e else 0
            counts.append((n, c))
        n_max, c_max = max(counts, key=lambda x: x[0])
        n_min, c_min = min(counts, key=lambda x: x[0])
        ans.citations = [c_max] + ([c_min] if c_min is not c_max else [])
        ans.answer = (
            f"Across {len(evs)} keyframes {self._range_text(call)}, the detector saw at most "
            f"{n_max} {obj} [{c_max.time}] and at least {n_min} [{c_min.time}]."
        )

    def _compose_search(self, call: ToolCall, ans: Answer) -> None:
        evs = [c for c in ans.citations if c.event_id is not None]
        if not evs:
            what = f" matching '{call.args['text']}'" if call.args.get("text") else ""
            ans.answer = f"I have no recorded events{what} {self._range_text(call)}."
            return
        lines = []
        for c in evs:
            e = self.memory.get(c.event_id)
            cnt = ", ".join(f"{v} {k}" for k, v in sorted((e.counts or {}).items())) if e else ""
            lines.append(f"[{c.time}] {c.caption}" + (f" ({cnt})" if cnt else ""))
        r = self.vlm.ask_text(SEARCH_PROMPT.format(log="\n".join(lines), question=ans.question))
        ans.vlm_ttft_s = r.ttft_s
        valid = {c.time for c in evs}
        text = _CITE_RE.sub(lambda m: m.group(0) if m.group(1) in valid else "", r.text).strip()
        text = re.sub(r"\s+([.,;])", r"\1", re.sub(r"\s{2,}", " ", text))
        cited = set(_CITE_RE.findall(text))
        if not cited:  # the model gave no (valid) citation: cite the evidence it was given
            text = f"{text} Sources: " + " ".join(f"[{c.time}]" for c in evs[:4])
            cited = {c.time for c in evs[:4]}
        ans.citations = [c for c in evs if c.time in cited] or evs
        ans.answer = text
