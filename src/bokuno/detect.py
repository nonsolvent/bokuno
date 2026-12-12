"""Text line detection: the model's DBNet detector and DB post-processing.

Follows the model author's reference (examples/onnx_openvino.py in the model repo).
Output: one Line per text line, as a rotated rectangle in page pixels.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import pyclipper

LONG_SIDE = 960  # the author's recommended input size
THRESH = 0.15  # binarisation threshold
BOX_THRESH = 0.25  # minimum mean probability inside a line
UNCLIP_RATIO = 1.5  # README value; the example script says 1.4
MIN_SIDE = 3  # in detector pixels

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass
class Line:
    quad: np.ndarray  # 4x2 float32, page pixels: the rotated rectangle's corners
    score: float
    center: tuple[float, float]
    length: float  # along the text
    thickness: float  # across the text
    angle: float  # degrees, direction of the text's long axis, 0 = horizontal
    vertical: bool
    text: str = ""
    text_score: float = 0.0

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        xs, ys = self.quad[:, 0], self.quad[:, 1]
        return float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())


def input_size(h: int, w: int) -> tuple[int, int]:
    if max(h, w) / min(h, w) > 2:  # long strip: the pixel budget of a 3:4 page
        ratio = min(1.0, (0.75 * LONG_SIDE * LONG_SIDE / (h * w)) ** 0.5)
    else:
        ratio = LONG_SIDE / max(h, w)
    rh = max(int(round(h * ratio / 32) * 32), 32)
    rw = max(int(round(w * ratio / 32) * 32), 32)
    return rh, rw


def preprocess(img: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
    """BGR page → NCHW float input. Returns the input and its (h, w)."""
    rh, rw = input_size(*img.shape[:2])
    x = cv2.resize(img, (rw, rh)).astype(np.float32) / 255.0
    x = (x - MEAN) / STD
    return x.transpose(2, 0, 1)[None], (rh, rw)


def _box_score(pred: np.ndarray, pts: np.ndarray) -> float:
    h, w = pred.shape
    b = pts.astype(np.int32)
    x0, x1 = np.clip([b[:, 0].min(), b[:, 0].max()], 0, w - 1)
    y0, y1 = np.clip([b[:, 1].min(), b[:, 1].max()], 0, h - 1)
    mask = np.zeros((y1 - y0 + 1, x1 - x0 + 1), dtype=np.uint8)
    cv2.fillPoly(mask, [(b - [x0, y0]).reshape(-1, 1, 2)], 1)
    return float(cv2.mean(pred[y0 : y1 + 1, x0 : x1 + 1], mask)[0])


def _unclip(pts: np.ndarray, ratio: float) -> np.ndarray | None:
    x, y = pts[:, 0].astype(np.float64), pts[:, 1].astype(np.float64)
    area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    perimeter = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1).sum()
    if area <= 0 or perimeter <= 0:
        return None
    offset = pyclipper.PyclipperOffset()
    offset.AddPath(pts.tolist(), pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
    paths = offset.Execute(area * ratio / perimeter)
    return np.asarray(paths[0], dtype=np.float32) if len(paths) == 1 else None


def make_line(quad: np.ndarray, score: float) -> Line:
    (cx, cy), (rw, rh), _ = cv2.minAreaRect(quad.astype(np.float32))
    e1, e2 = quad[1] - quad[0], quad[2] - quad[1]
    long_edge = e1 if np.linalg.norm(e1) >= np.linalg.norm(e2) else e2
    angle = float(np.degrees(np.arctan2(long_edge[1], long_edge[0])))
    angle = (angle + 90) % 180 - 90  # -90..90, 0 = horizontal
    vertical = abs(angle) > 45
    return Line(
        quad=quad.astype(np.float32),
        score=score,
        center=(float(cx), float(cy)),
        length=float(max(rw, rh)),
        thickness=float(min(rw, rh)),
        angle=angle,
        vertical=vertical,
    )


def order_quad(box: np.ndarray, vertical: bool) -> np.ndarray:
    """Corners in mokuro's order: top-left, top-right, bottom-right, bottom-left (page frame)."""
    s = box.sum(axis=1)
    d = box[:, 1] - box[:, 0]
    return np.array([box[np.argmin(s)], box[np.argmin(d)], box[np.argmax(s)], box[np.argmax(d)]], dtype=np.float32)


def postprocess(pred: np.ndarray, page_hw: tuple[int, int]) -> list[Line]:
    """Probability map (input size) → lines in page pixels."""
    H, W = page_hw
    rh, rw = pred.shape
    contours, _ = cv2.findContours(((pred > THRESH) * 255).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    lines = []
    for cnt in contours:
        pts = cnt.reshape(-1, 2)
        if len(pts) < 4:
            continue
        score = _box_score(pred, pts)
        if score < BOX_THRESH:
            continue
        expanded = _unclip(pts, UNCLIP_RATIO)
        if expanded is None or len(expanded) == 0:
            continue
        rect = cv2.minAreaRect(expanded)
        if min(rect[1]) < MIN_SIDE:
            continue
        box = cv2.boxPoints(rect)
        box[:, 0] = np.clip(box[:, 0] * W / rw, 0, W)
        box[:, 1] = np.clip(box[:, 1] * H / rh, 0, H)
        line = make_line(box, score)
        line.quad = order_quad(box, line.vertical)
        lines.append(line)
    return lines


class Detector:
    def __init__(self, session):
        self.session = session
        self.input_name = session.get_inputs()[0].name

    def __call__(self, img: np.ndarray) -> list[Line]:
        x, _ = preprocess(img)
        pred = self.session.run(None, {self.input_name: x})[0][0, 0]
        return postprocess(np.asarray(pred, dtype=np.float32), img.shape[:2])
