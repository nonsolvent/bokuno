"""Layout: drops furigana and noise, groups lines into blocks (about one per speech bubble), orders them.

The model only gives lines; a .mokuro page needs blocks. Every threshold here is in units
of line thickness (text size), so the rules don't depend on page resolution.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from .detect import Line

# Noise
MIN_TEXT_SCORE = 0.5  # a line read with less confidence than this ...
SHORT_TEXT = 1  # ... and this many characters or fewer is dropped

# Furigana: a kana-only line much thinner than the line it sits beside.
FURIGANA_MAX_RATIO = 0.62  # thickness relative to the neighbour (rule used in the Kavita fork)
FURIGANA_MAX_GAP = 0.5  # gap to the neighbour, in neighbour thicknesses
_KANA = re.compile(r"^[ぁ-ゟ゠-ヿー・゛゜]+$")

# Grouping: two lines join one block when all of these hold.
MAX_THICKNESS_RATIO = 1.5  # similar text size
MAX_GAP = 1.0  # gap between them across the text, in thicknesses
MIN_OVERLAP = 0.3  # overlap along the text, relative to the shorter line ...
MAX_START_SHIFT = 1.5  # ... or their starts (top / left) within this many thicknesses

# Block font size: line thickness times this. Our boxes are tighter than
# comic-text-detector's; on the sample pages mokuro's font_size was about 1.1x ours.
FONT_SCALE = 1.1

# Reading order: blocks are sorted top to bottom in bands this fraction of the page high,
# right to left within a band.
ORDER_BAND = 1 / 8


@dataclass
class Block:
    lines: list[Line] = field(default_factory=list)
    vertical: bool = True

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        boxes = np.array([line.bbox for line in self.lines])
        return boxes[:, 0].min(), boxes[:, 1].min(), boxes[:, 2].max(), boxes[:, 3].max()

    @property
    def font_size(self) -> int:
        return int(round(float(np.median([line.thickness for line in self.lines])) * FONT_SCALE))


def _span(line: Line, axis: int) -> tuple[float, float]:
    """Line's extent on page axis 0 (x) or 1 (y)."""
    x0, y0, x1, y1 = line.bbox
    return (x0, x1) if axis == 0 else (y0, y1)


def _across(a: Line) -> int:
    """Page axis across the text: x for vertical lines, y for horizontal ones."""
    return 0 if a.vertical else 1


def _gap(a: Line, b: Line, axis: int) -> float:
    a0, a1 = _span(a, axis)
    b0, b1 = _span(b, axis)
    return max(b0 - a1, a0 - b1, 0.0)


def _overlap(a: Line, b: Line, axis: int) -> float:
    a0, a1 = _span(a, axis)
    b0, b1 = _span(b, axis)
    return max(0.0, min(a1, b1) - max(a0, b0))


def is_noise(line: Line) -> bool:
    return not line.text or (line.text_score < MIN_TEXT_SCORE and len(line.text) <= SHORT_TEXT)


def is_furigana(line: Line, others: list[Line]) -> bool:
    if not _KANA.match(line.text):
        return False
    across = _across(line)
    along = 1 - across
    for other in others:
        if other is line or other.vertical != line.vertical:
            continue
        if line.thickness > FURIGANA_MAX_RATIO * other.thickness:
            continue
        if _gap(line, other, across) > FURIGANA_MAX_GAP * other.thickness:
            continue
        if _overlap(line, other, along) <= 0:
            continue
        # Furigana sits right of vertical text and above horizontal text.
        if line.vertical and line.center[0] > other.center[0]:
            return True
        if not line.vertical and line.center[1] < other.center[1]:
            return True
    return False


def joins(a: Line, b: Line) -> bool:
    if a.vertical != b.vertical:
        return False
    ta, tb = a.thickness, b.thickness
    if max(ta, tb) > MAX_THICKNESS_RATIO * min(ta, tb):
        return False
    t = max(ta, tb)
    across = _across(a)
    along = 1 - across
    if _gap(a, b, across) > MAX_GAP * t:
        return False
    overlap = _overlap(a, b, along) / max(1.0, min(a.length, b.length))
    start_shift = abs(_span(a, along)[0] - _span(b, along)[0])
    return overlap >= MIN_OVERLAP or start_shift <= MAX_START_SHIFT * t


def group(lines: list[Line]) -> list[Block]:
    parent = list(range(len(lines)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(lines)):
        for j in range(i + 1, len(lines)):
            if joins(lines[i], lines[j]):
                parent[find(i)] = find(j)

    groups: dict[int, list[Line]] = {}
    for i, line in enumerate(lines):
        groups.setdefault(find(i), []).append(line)

    blocks = []
    for members in groups.values():
        vertical = members[0].vertical
        if vertical:  # columns right to left
            members.sort(key=lambda l: -l.center[0])
        else:  # rows top to bottom
            members.sort(key=lambda l: l.center[1])
        blocks.append(Block(members, vertical))
    return blocks


def order(blocks: list[Block], page_height: int) -> list[Block]:
    band = max(1.0, page_height * ORDER_BAND)

    def key(block: Block):
        x0, y0, x1, _ = block.bbox
        return (int(y0 // band), -x1)

    return sorted(blocks, key=key)


def layout(lines: list[Line], page_height: int) -> list[Block]:
    lines = [line for line in lines if not is_noise(line)]
    lines = [line for line in lines if not is_furigana(line, lines)]
    return order(group(lines), page_height)
