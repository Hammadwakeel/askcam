"""Vision-language model clients.

``OllamaVLM`` streams from Ollama's ``/api/chat`` and measures time to first token on the client;
Ollama's own counters give prompt (image + text) tokens, generated tokens and decode speed.
``FakeVLM`` is a deterministic stand-in for tests and for running the UI without a GPU.
"""

from __future__ import annotations

import base64
import json
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

ImageLike = bytes | np.ndarray


def encode_jpeg(image: ImageLike, max_side: int = 768, quality: int = 85) -> bytes:
    """BGR ndarray -> JPEG bytes (resized so the longest side is ``max_side``); bytes pass through."""
    if isinstance(image, (bytes, bytearray)):
        return bytes(image)
    import cv2

    h, w = image.shape[:2]
    s = max_side / max(h, w)
    if s < 1.0:
        image = cv2.resize(image, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return buf.tobytes()


@dataclass
class VLMResult:
    text: str
    ttft_s: float | None = None  # client-side time to first generated token
    total_s: float = 0.0
    prompt_tokens: int | None = None
    gen_tokens: int | None = None
    decode_tps: float | None = None
    model: str = ""
    raw: dict = field(default_factory=dict)


class OllamaVLM:
    def __init__(
        self,
        url: str = "http://localhost:11434",
        model: str = "qwen3-vl:2b",
        num_ctx: int = 4096,
        timeout_s: float = 120.0,
        max_side: int = 768,
        keep_alive: str = "30m",
    ):
        import httpx

        self.url = url.rstrip("/")
        self.model = model
        self.num_ctx = num_ctx
        self.max_side = max_side
        self.keep_alive = keep_alive
        self._client = httpx.Client(timeout=timeout_s)
        self.lock = threading.Lock()  # one generation at a time (8 GB device)

    def _chat(self, messages: list, max_tokens: int, temperature: float) -> VLMResult:
        body = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "keep_alive": self.keep_alive,
            "think": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                "num_ctx": self.num_ctx,
                "seed": 0,
            },
        }
        t0 = time.perf_counter()
        ttft = None
        parts: list[str] = []
        final: dict = {}
        with self.lock:
            with self._client.stream("POST", f"{self.url}/api/chat", json=body) as r:
                if r.status_code == 400 and "think" in body:
                    # older Ollama / non-thinking model: retry without the think flag
                    r.read()
                    body.pop("think")
                    return self._chat_plain(body, t0)
                r.raise_for_status()
                for line in r.iter_lines():
                    if not line:
                        continue
                    msg = json.loads(line)
                    piece = msg.get("message", {}).get("content", "")
                    if piece:
                        if ttft is None:
                            ttft = time.perf_counter() - t0
                        parts.append(piece)
                    if msg.get("done"):
                        final = msg
        return self._result("".join(parts), ttft, time.perf_counter() - t0, final)

    def _chat_plain(self, body: dict, t0: float) -> VLMResult:
        ttft = None
        parts: list[str] = []
        final: dict = {}
        with self._client.stream("POST", f"{self.url}/api/chat", json=body) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line:
                    continue
                msg = json.loads(line)
                piece = msg.get("message", {}).get("content", "")
                if piece:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    parts.append(piece)
                if msg.get("done"):
                    final = msg
        return self._result("".join(parts), ttft, time.perf_counter() - t0, final)

    def _result(self, text: str, ttft, total: float, final: dict) -> VLMResult:
        gen = final.get("eval_count")
        dur = final.get("eval_duration")
        tps = (gen / (dur / 1e9)) if gen and dur else None
        return VLMResult(
            text=text.strip(),
            ttft_s=ttft,
            total_s=total,
            prompt_tokens=final.get("prompt_eval_count"),
            gen_tokens=gen,
            decode_tps=tps,
            model=self.model,
            raw={k: v for k, v in final.items() if k != "message"},
        )

    def ask_image(
        self, image: ImageLike, prompt: str, max_tokens: int = 96, temperature: float = 0.0
    ) -> VLMResult:
        b64 = base64.b64encode(encode_jpeg(image, self.max_side)).decode()
        return self._chat([{"role": "user", "content": prompt, "images": [b64]}], max_tokens, temperature)

    def ask_text(self, prompt: str, max_tokens: int = 160, temperature: float = 0.0) -> VLMResult:
        return self._chat([{"role": "user", "content": prompt}], max_tokens, temperature)


class FakeVLM:
    """Deterministic VLM for tests: ``responder(prompt, has_image) -> str``; records every call."""

    def __init__(self, responder: Callable[[str, bool], str] | None = None, model: str = "fake-vlm"):
        self.responder = responder or self._default
        self.model = model
        self.calls: list[dict] = []
        self.lock = threading.Lock()

    @staticmethod
    def _default(prompt: str, has_image: bool) -> str:
        return "A loading dock with two people." if has_image else "Summary of the events."

    def ask_image(
        self, image: ImageLike, prompt: str, max_tokens: int = 96, temperature: float = 0.0
    ) -> VLMResult:
        self.calls.append({"kind": "image", "prompt": prompt})
        return VLMResult(text=self.responder(prompt, True), ttft_s=0.01, total_s=0.02, model=self.model)

    def ask_text(self, prompt: str, max_tokens: int = 160, temperature: float = 0.0) -> VLMResult:
        self.calls.append({"kind": "text", "prompt": prompt})
        return VLMResult(text=self.responder(prompt, False), ttft_s=0.01, total_s=0.02, model=self.model)
