"""Text recognition: crops each line upright and reads it with the model's CTC recognizer."""

from __future__ import annotations

import re
import unicodedata

import cv2
import numpy as np

from .detect import Line

HEIGHT = 48  # the recognizer's input height
MIN_WIDTH = 16
BATCH_SIZE = 8  # lines per run on the CPU; lines are sorted by width so padding stays small
CUDA_BATCH_SIZE = 32  # on a GPU, bigger batches pay off; untested (no GPU here)
CUDA_WIDTH_STEP = 64  # on a GPU, batch widths are rounded up to this, so fewer shapes are planned


def crop_line(img: np.ndarray, line: Line) -> np.ndarray:
    """Warps the line's rotated rectangle to an upright image, text running left to right.

    Vertical lines end up turned 90° counter-clockwise (the column's top on the left),
    which is how the model was trained (the author's example rotates them the same way).
    """
    tl, tr, br, bl = line.quad
    if line.vertical:
        src = np.array([tr, br, bl, tl], dtype=np.float32)
    else:
        src = np.array([tl, tr, br, bl], dtype=np.float32)
    w = max(int(round(max(np.linalg.norm(src[1] - src[0]), np.linalg.norm(src[2] - src[3])))), 1)
    h = max(int(round(max(np.linalg.norm(src[3] - src[0]), np.linalg.norm(src[2] - src[1])))), 1)
    dst = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
    m = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def _input_width(crop: np.ndarray) -> int:
    h, w = crop.shape[:2]
    return max(MIN_WIDTH, int(round(HEIGHT * w / max(1, h))))


def _normalise(crop: np.ndarray, width: int) -> np.ndarray:
    x = cv2.resize(crop, (width, HEIGHT)).astype(np.float32) / 255.0
    return ((x - 0.5) / 0.5).transpose(2, 0, 1)


def ctc_decode(probs: np.ndarray, vocab: list[str]) -> tuple[str, float]:
    """Greedy CTC: best class per step, repeats merged, blanks dropped. Score = mean kept probability."""
    idx = probs.argmax(axis=-1)
    best = probs.max(axis=-1)
    keep = idx != 0
    keep[1:] &= idx[1:] != idx[:-1]
    chars = [vocab[i] for i in idx[keep] if i < len(vocab)]
    score = float(best[keep].mean()) if keep.any() else 0.0
    return "".join(chars), score


def _softmax(x: np.ndarray) -> np.ndarray:
    if x.min() >= -0.01 and x.max() <= 1.01:  # already probabilities
        return x
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


_HALF_KANA = re.compile("[｡-ﾟ]+")


def postprocess_text(text: str) -> str:
    """The same clean-up manga-ocr applies, so text looks like mokuro's.

    Whitespace removed, … → ..., runs of ・ or . → that many dots, then half-width
    characters to full-width (jaconv.h2z with ascii and digits: '.' becomes '．').
    """
    text = "".join(text.split())
    text = text.replace("…", "...")
    text = re.sub("[・.]{2,}", lambda m: (m.end() - m.start()) * ".", text)
    text = _HALF_KANA.sub(lambda m: unicodedata.normalize("NFKC", m.group()), text)
    return "".join(chr(ord(c) + 0xFEE0) if "!" <= c <= "~" else c for c in text)


class Recognizer:
    def __init__(self, session, vocab: list[str], batch_size: int | None = None, width_step: int = 1):
        self.session = session
        self.vocab = vocab
        self.batch_size = max(1, batch_size or BATCH_SIZE)
        self.width_step = max(1, width_step)
        self.input_name = session.get_inputs()[0].name

    def read_crops(self, crops: list[np.ndarray]) -> list[tuple[str, float]]:
        widths = [_input_width(c) for c in crops]
        order = sorted(range(len(crops)), key=widths.__getitem__)
        results: list[tuple[str, float]] = [("", 0.0)] * len(crops)
        for start in range(0, len(order), self.batch_size):
            batch = order[start : start + self.batch_size]
            width = max(widths[i] for i in batch)
            width = -(-width // self.width_step) * self.width_step
            # Padding is 0 after normalisation (mid grey), as PaddleOCR pads.
            x = np.zeros((len(batch), 3, HEIGHT, width), dtype=np.float32)
            for row, i in enumerate(batch):
                x[row, :, :, : widths[i]] = _normalise(crops[i], widths[i])
            out = _softmax(np.asarray(self.session.run(None, {self.input_name: x})[0], dtype=np.float32))
            for row, i in enumerate(batch):
                text, score = ctc_decode(out[row], self.vocab)
                results[i] = (postprocess_text(text), score)
        return results

    def __call__(self, img: np.ndarray, lines: list[Line]) -> None:
        """Fills line.text and line.text_score in place."""
        crops = [crop_line(img, line) for line in lines]
        for line, (text, score) in zip(lines, self.read_crops(crops)):
            line.text, line.text_score = text, score
