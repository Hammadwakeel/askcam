"""Runtime settings, read from environment variables (ASKCAM_*) with CLI overrides."""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields


def _env(name: str, default):
    raw = os.environ.get(f"ASKCAM_{name.upper()}")
    if raw is None:
        return default
    if isinstance(default, bool):
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    if isinstance(default, int):
        return int(raw)
    if isinstance(default, float):
        return float(raw)
    return raw


@dataclass
class Settings:
    # camera
    source: str = "media_in/camera.mp4"  # file path or rtsp:// URL
    loop: bool = True  # loop file sources (simulated live camera)
    realtime: bool = True  # pace file sources at their native FPS
    # keyframe sampler
    scene_threshold: float = 0.18  # combined scene-change score that triggers a keyframe
    min_interval_s: float = 2.0  # never caption more often than this
    max_interval_s: float = 20.0  # caption at least this often, even in a static scene
    # VLM (Ollama HTTP API)
    ollama_url: str = "http://localhost:11434"
    vlm_model: str = "qwen3-vl:2b"
    embed_model: str = "all-minilm"  # "" -> offline hashing embedder
    vlm_num_ctx: int = 4096
    vlm_timeout_s: float = 120.0
    # detector
    detector: str = "yolox"  # "yolox" (ONNX) or "none"
    detector_model: str = "models/yolox_s.onnx"
    detector_conf: float = 0.35
    # memory
    data_dir: str = "data/run"
    memory_max_events: int = 2000
    # server
    host: str = "0.0.0.0"
    port: int = 8080
    # misc
    image_max_side: int = 768  # frames sent to the VLM are resized to this longest side
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_env(cls, **overrides) -> Settings:
        kwargs = {}
        for f in fields(cls):
            if f.name == "extra":
                continue
            kwargs[f.name] = _env(f.name, f.default)
        kwargs.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**kwargs)
