import numpy as np
import pytest

from askcam.sampler import KeyframeSampler, frame_signature, scene_score


def solid(color, h=720, w=1280):
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:] = color
    return img


def with_box(base, x0, y0, x1, y1, color=(255, 255, 255)):
    img = base.copy()
    img[y0:y1, x0:x1] = color
    return img


def noisy(img, rng, sigma=3):
    noise = rng.normal(0, sigma, img.shape).astype(np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def test_first_frame_is_keyframe():
    s = KeyframeSampler()
    d = s.consider(solid((40, 40, 40)), 0.0)
    assert d.keyframe and d.reason == "first"


def test_identical_frames_are_not_keyframes_until_heartbeat():
    s = KeyframeSampler(threshold=0.15, min_interval_s=1, max_interval_s=10)
    img = solid((60, 80, 100))
    assert s.consider(img, 0.0).keyframe
    for t in (1.0, 3.0, 9.9):
        d = s.consider(img, t)
        assert not d.keyframe and d.reason == "static"
    d = s.consider(img, 10.0)
    assert d.keyframe and d.reason == "heartbeat"


def test_scene_cut_triggers_keyframe():
    s = KeyframeSampler(threshold=0.15, min_interval_s=1, max_interval_s=60)
    s.consider(solid((20, 20, 20)), 0.0)
    d = s.consider(solid((200, 180, 40)), 2.0)
    assert d.keyframe and d.reason == "scene_change" and d.score > 0.5


def test_min_interval_suppresses_bursts():
    s = KeyframeSampler(threshold=0.1, min_interval_s=2, max_interval_s=60)
    s.consider(solid((0, 0, 0)), 0.0)
    d = s.consider(solid((255, 255, 255)), 0.5)
    assert not d.keyframe and d.reason == "too_soon"
    assert s.consider(solid((255, 255, 255)), 2.0).keyframe


def test_sensor_noise_is_ignored_but_large_object_counts():
    rng = np.random.default_rng(0)
    base = solid((90, 90, 90))
    s = KeyframeSampler(threshold=0.08, min_interval_s=0, max_interval_s=1e9)
    s.consider(noisy(base, rng), 0.0)
    for t in range(1, 20):
        assert not s.consider(noisy(base, rng), float(t)).keyframe
    # an object covering ~16% of the view appears (e.g. a truck backing into a dock)
    big = with_box(base, 400, 200, 912, 520, color=(250, 250, 250))
    d = s.consider(noisy(big, rng), 20.0)
    assert d.keyframe and d.reason == "scene_change"


def test_scene_score_is_symmetric_and_bounded():
    a = frame_signature(solid((10, 200, 30)))
    b = frame_signature(with_box(solid((10, 200, 30)), 0, 0, 640, 720, (200, 10, 10)))
    s1, s2 = scene_score(a, b), scene_score(b, a)
    assert s1 == pytest.approx(s2)
    assert 0.0 <= s1 <= 1.0
    assert scene_score(a, a) == pytest.approx(0.0, abs=1e-6)


def test_small_and_grayscale_inputs():
    s = KeyframeSampler(min_interval_s=0)
    assert s.consider(np.zeros((20, 30), dtype=np.uint8), 0).keyframe
    d = s.consider(np.full((20, 30), 255, dtype=np.uint8), 1)
    assert d.keyframe


def test_invalid_intervals():
    with pytest.raises(ValueError):
        KeyframeSampler(min_interval_s=10, max_interval_s=5)
