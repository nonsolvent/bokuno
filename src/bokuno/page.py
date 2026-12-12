"""One page: image in, a mokuro page dict out."""

from __future__ import annotations

import os

import cv2
import numpy as np

from . import __version__, models
from .detect import Detector
from .layout import Block, layout
from .recognize import CUDA_BATCH_SIZE, CUDA_WIDTH_STEP, Recognizer

FORMAT_VERSION = __version__  # the "version" fields name bokuno's version, not mokuro's


class InvalidImage(Exception):
    def __init__(self, path):
        super().__init__(f"Can't read image (animated, damaged or unsupported): {path}")
        self.path = path

    def __reduce__(self):  # arrives intact from a worker process
        return InvalidImage, (self.path,)


def imread(path: str | os.PathLike) -> np.ndarray | None:
    """cv2.imread that works with non-ASCII paths on Windows."""
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def block_dict(block: Block) -> dict:
    x0, y0, x1, y1 = block.bbox
    return {
        "box": [int(np.floor(x0)), int(np.floor(y0)), int(np.ceil(x1)), int(np.ceil(y1))],
        "vertical": block.vertical,
        "font_size": block.font_size,
        "lines_coords": [[[round(float(x), 1), round(float(y), 1)] for x, y in line.quad] for line in block.lines],
        "lines": [line.text for line in block.lines],
    }


class PageOcr:
    def __init__(
        self, model_dir=None, threads: int | None = None, batch_size: int | None = None, device: str = "auto"
    ):
        paths = models.model_paths(model_dir)
        det = models.session(paths.det, threads, device)
        # Both models on the same device: if the detector ended up on the CPU, so does the recognizer.
        self.device = models.session_device(det)
        rec = models.session(paths.rec, threads, self.device)
        cuda = self.device == "cuda"
        self.detector = Detector(det)
        self.recognizer = Recognizer(
            rec,
            models.load_vocab(paths.dict),
            batch_size=batch_size or (CUDA_BATCH_SIZE if cuda else None),
            width_step=CUDA_WIDTH_STEP if cuda else 1,
        )

    def ocr_image(self, img: np.ndarray) -> dict:
        h, w = img.shape[:2]
        lines = self.detector(img)
        self.recognizer(img, lines)
        blocks = layout(lines, h)
        return {
            "version": FORMAT_VERSION,
            "img_width": w,
            "img_height": h,
            "blocks": [block_dict(b) for b in blocks],
        }

    def __call__(self, path: str | os.PathLike) -> dict:
        img = imread(path)
        if img is None:
            raise InvalidImage(path)
        return self.ocr_image(img)
