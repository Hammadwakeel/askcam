"""Text embedders for the event memory.

* ``OllamaEmbedder`` calls a small embedding model (default ``all-minilm``, Apache-2.0, 23M params)
  served by the same Ollama container as the VLM.
* ``HashEmbedder`` is an offline fallback (and the test embedder): signed feature hashing of word
  unigrams, bigrams and character trigrams. No model download, deterministic.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from typing import Protocol

import numpy as np

_WORD = re.compile(r"[a-z0-9]+")
_STOP = set(
    "a an the of in on at to is are was were be been and or with for this that it its there"
    " any some what which who how did does do has have had".split()
)


def _norm(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def _stem(w: str) -> str:
    for suf in ("ing", "es", "s"):
        if len(w) > len(suf) + 2 and w.endswith(suf):
            return w[: -len(suf)]
    return w


class Embedder(Protocol):
    dim: int

    def embed(self, texts: Sequence[str]) -> np.ndarray: ...


class HashEmbedder:
    def __init__(self, dim: int = 512):
        self.dim = dim

    def _features(self, text: str) -> list[str]:
        words = [_stem(w) for w in _WORD.findall(text.lower()) if w not in _STOP]
        feats = [f"w:{w}" for w in words]
        feats += [f"b:{a}_{b}" for a, b in zip(words, words[1:], strict=False)]
        for w in words:
            padded = f"#{w}#"
            feats += [f"c:{padded[i : i + 3]}" for i in range(len(padded) - 2)]
        return feats

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for f in self._features(t):
                h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "little")
                weight = 2.0 if f.startswith("w:") else 1.0 if f.startswith("b:") else 0.3
                out[i, h % self.dim] += weight if (h >> 63) & 1 else -weight
            out[i] = _norm(out[i])
        return out


class OllamaEmbedder:
    def __init__(self, url: str, model: str = "all-minilm", timeout_s: float = 30.0):
        import httpx

        self.url = url.rstrip("/")
        self.model = model
        self._client = httpx.Client(timeout=timeout_s)
        self.dim = len(self.embed(["probe"])[0])

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        r = self._client.post(f"{self.url}/api/embed", json={"model": self.model, "input": list(texts)})
        r.raise_for_status()
        arr = np.asarray(r.json()["embeddings"], dtype=np.float32)
        return np.stack([_norm(v) for v in arr]) if len(arr) else arr


def make_embedder(url: str, model: str) -> Embedder:
    """Return an Ollama embedder, or the hashing fallback if no model is set or it is unreachable."""
    if model:
        try:
            return OllamaEmbedder(url, model)
        except Exception:
            pass
    return HashEmbedder()
