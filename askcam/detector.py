"""Fast object detector for the ``count(object)`` tool.

Uses Megvii YOLOX (Apache-2.0) exported to ONNX and run with ONNX Runtime, so the whole repo stays
permissively licensed (Ultralytics YOLO is AGPL-3.0). Pre/post-processing follows the official
``demo/ONNXRuntime/onnx_inference.py`` of YOLOX (letterbox with value 114, raw BGR 0-255 input, grid
decoding, class-wise NMS).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol

import numpy as np

COCO_CLASSES = (
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
)

# words people use -> detector classes (a group counts the sum of its classes)
ALIASES = {
    "person": ["person"],
    "people": ["person"],
    "persons": ["person"],
    "worker": ["person"],
    "workers": ["person"],
    "man": ["person"],
    "men": ["person"],
    "woman": ["person"],
    "women": ["person"],
    "pedestrian": ["person"],
    "pedestrians": ["person"],
    "customer": ["person"],
    "customers": ["person"],
    "visitor": ["person"],
    "visitors": ["person"],
    "shopper": ["person"],
    "shoppers": ["person"],
    "staff": ["person"],
    "employee": ["person"],
    "employees": ["person"],
    "child": ["person"],
    "children": ["person"],
    "kid": ["person"],
    "kids": ["person"],
    "vehicle": ["car", "truck", "bus", "motorcycle"],
    "vehicles": ["car", "truck", "bus", "motorcycle"],
    "car": ["car"],
    "cars": ["car"],
    "truck": ["truck"],
    "trucks": ["truck"],
    "lorry": ["truck"],
    "van": ["car", "truck"],
    "vans": ["car", "truck"],
    "bus": ["bus"],
    "buses": ["bus"],
    "bike": ["bicycle", "motorcycle"],
    "bikes": ["bicycle", "motorcycle"],
    "bicycle": ["bicycle"],
    "bicycles": ["bicycle"],
    "motorcycle": ["motorcycle"],
    "motorcycles": ["motorcycle"],
    "motorbike": ["motorcycle"],
    "dog": ["dog"],
    "dogs": ["dog"],
    "cat": ["cat"],
    "cats": ["cat"],
    "bag": ["backpack", "handbag", "suitcase"],
    "bags": ["backpack", "handbag", "suitcase"],
    "suitcase": ["suitcase"],
    "suitcases": ["suitcase"],
    "chair": ["chair"],
    "chairs": ["chair"],
    "bottle": ["bottle"],
    "bottles": ["bottle"],
    "laptop": ["laptop"],
    "laptops": ["laptop"],
    "phone": ["cell phone"],
    "phones": ["cell phone"],
    "bench": ["bench"],
    "benches": ["bench"],
    "umbrella": ["umbrella"],
    "umbrellas": ["umbrella"],
}


def resolve_classes(obj: str) -> list[str] | None:
    """Map a user word ("workers", "vehicles", "traffic light") to detector classes, or None."""
    o = obj.strip().lower()
    if o in ALIASES:
        return ALIASES[o]
    if o in COCO_CLASSES:
        return [o]
    if o.endswith("s") and o[:-1] in COCO_CLASSES:
        return [o[:-1]]
    return None


@dataclass
class Detection:
    cls: str
    conf: float
    box: tuple  # x1, y1, x2, y2 in original image pixels


@dataclass
class DetectionResult:
    detections: list
    latency_s: float

    def count(self, classes: list[str]) -> int:
        return sum(1 for d in self.detections if d.cls in classes)

    def counts(self) -> dict:
        out: dict = {}
        for d in self.detections:
            out[d.cls] = out.get(d.cls, 0) + 1
        return out


class Detector(Protocol):
    def detect(self, image: np.ndarray) -> DetectionResult: ...


def _nms(boxes: np.ndarray, scores: np.ndarray, thr: float) -> list[int]:
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1 + 1) * np.maximum(0.0, yy2 - yy1 + 1)
        iou = inter / (areas[i] + areas[order[1:]] - inter)
        order = order[1:][iou <= thr]
    return keep


class YoloxDetector:
    def __init__(self, model_path: str, conf: float = 0.35, nms: float = 0.45, providers: list | None = None):
        import onnxruntime as ort

        avail = ort.get_available_providers()
        providers = providers or [
            p
            for p in ("TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider")
            if p in avail
        ]
        self.session = ort.InferenceSession(model_path, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        shape = self.session.get_inputs()[0].shape  # [1, 3, H, W]
        self.input_hw = (int(shape[2]), int(shape[3]))
        self.conf = conf
        self.nms = nms
        self.provider = self.session.get_providers()[0]
        self._grids, self._strides = self._make_grids(self.input_hw)

    @staticmethod
    def _make_grids(hw):
        grids, strides = [], []
        for s in (8, 16, 32):
            h, w = hw[0] // s, hw[1] // s
            xv, yv = np.meshgrid(np.arange(w), np.arange(h))
            grids.append(np.stack((xv, yv), 2).reshape(1, -1, 2))
            strides.append(np.full((1, h * w, 1), s))
        return np.concatenate(grids, 1), np.concatenate(strides, 1)

    def _preprocess(self, img: np.ndarray):
        import cv2

        H, W = self.input_hw
        r = min(H / img.shape[0], W / img.shape[1])
        resized = cv2.resize(
            img, (int(img.shape[1] * r), int(img.shape[0] * r)), interpolation=cv2.INTER_LINEAR
        )
        padded = np.full((H, W, 3), 114, dtype=np.uint8)
        padded[: resized.shape[0], : resized.shape[1]] = resized
        return np.ascontiguousarray(padded.transpose(2, 0, 1)[None].astype(np.float32)), r

    def detect(self, image: np.ndarray) -> DetectionResult:
        t0 = time.perf_counter()
        x, r = self._preprocess(image)
        out = self.session.run(None, {self.input_name: x})[0][0]  # (N, 85)
        out[:, :2] = (out[:, :2] + self._grids[0]) * self._strides[0]
        out[:, 2:4] = np.exp(out[:, 2:4]) * self._strides[0]
        scores_all = out[:, 4:5] * out[:, 5:]
        cls_ids = scores_all.argmax(1)
        scores = scores_all[np.arange(len(cls_ids)), cls_ids]
        m = scores >= self.conf
        boxes_c, scores, cls_ids = out[m, :4], scores[m], cls_ids[m]
        boxes = np.empty_like(boxes_c)
        boxes[:, 0] = boxes_c[:, 0] - boxes_c[:, 2] / 2
        boxes[:, 1] = boxes_c[:, 1] - boxes_c[:, 3] / 2
        boxes[:, 2] = boxes_c[:, 0] + boxes_c[:, 2] / 2
        boxes[:, 3] = boxes_c[:, 1] + boxes_c[:, 3] / 2
        boxes /= r
        dets = []
        for c in np.unique(cls_ids):
            idx = np.where(cls_ids == c)[0]
            for k in _nms(boxes[idx], scores[idx], self.nms):
                j = idx[k]
                dets.append(
                    Detection(COCO_CLASSES[int(c)], float(scores[j]), tuple(float(v) for v in boxes[j]))
                )
        return DetectionResult(dets, time.perf_counter() - t0)


class FakeDetector:
    """Returns a fixed set of detections (tests / no-detector mode)."""

    def __init__(self, counts: dict | None = None):
        self._counts = counts or {}

    def detect(self, image: np.ndarray) -> DetectionResult:
        dets = [Detection(c, 0.9, (0, 0, 1, 1)) for c, n in self._counts.items() for _ in range(n)]
        return DetectionResult(dets, 0.0)
