"""Where each line's text goes: one rule for the .mokuro and the viewer.

Readers of .mokuro files such as Mokuro Reader place every line on its `lines_coords` quad
and size it from the quad: the character pitch along the line (its length over its
characters), never more than the quad is thick, one size for the lines of a balloon. A
tilted quad is drawn tilted. So bokuno writes each line as an upright rectangle (same
centre, length and thickness as the detected one) and caps its thickness at
MAX_FONT_SIZE, which caps the size those readers draw. The viewer lays lines out from the
same rectangles by the same rules (`layout_block`), so both show the same text.

Standard library only: the app's manager writes the viewer without numpy.
"""

from __future__ import annotations

import math

# Text larger than this (page pixels) is drawn at this size: big sound effects would
# otherwise cover the dialogue around them. Smaller text keeps its detected size.
MAX_FONT_SIZE = 40

# One size per balloon. A line whose size is below this share of the block's is small print
# (an aside) and keeps its own size.
SMALL_SHARE = 0.7
# A line takes the block's size when its rectangle can carry it: at most this much over its
# own pitch, and this much over its thickness.
PITCH_SLACK = 1.15
THICKNESS_SLACK = 1.2
# Letter spacing outside this range (in em) means the text and its rectangle disagree (a
# misread, or a rectangle around more than the text): such a line is drawn unspaced.
MIN_SPACING_EM = -0.35
MAX_SPACING_EM = 1.5
# The lines of a balloon are set at one step from character to character. The step comes
# from the lines with at least this many characters (all of them when none is that long), and
# a line takes it when, at that step, its text would end within PITCH_SLACK_CELLS characters
# (or PITCH_SLACK_SHARE of its length) of where its rectangle ends. Lines in another size
# (an aside, a heading) settle on a step of their own.
SHARED_PITCH_MIN_CELLS = 4
PITCH_SLACK_CELLS = 0.75
PITCH_SLACK_SHARE = 0.02
# A line whose inset-corrected length keeps less than this share of its text has no usable
# insets (a lone 。).
MIN_CELL_SHARE = 0.25

# How much of its em a glyph leaves empty before and after its ink, along the text. The
# detector's rectangle ends at the ink, not at the character's cell, so a line ending in 。
# is about two thirds of a character shorter than its cells. Measured values for Japanese
# print and the Noto CJK fonts (they agree to a few hundredths).
_INSETS: list[tuple[str, tuple[float, float]]] = [
    ("。、．，｡､", (0.06, 0.68)),
    ("」』）】〕〉》］｝", (0.08, 0.62)),
    ("「『（【〔〈《［｛", (0.66, 0.02)),
    ("一", (0.42, 0.47)),
    ("ぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮヵヶ", (0.26, 0.25)),
    ("ー―", (0.06, 0.03)),
    ("！？!?", (0.15, 0.09)),
    ("…‥", (0.09, 0.06)),
]
_KANA = ((0x3041, 0x309F, (0.11, 0.10)), (0x30A0, 0x30FF, (0.12, 0.08)))
_KANJI = (0.05, 0.05)


def _inset(char: str) -> tuple[float, float]:
    for chars, pair in _INSETS:
        if char in chars:
            return pair
    code = ord(char)
    for low, high, pair in _KANA:
        if low <= code <= high:
            return pair
    if 0x3400 <= code <= 0x9FFF or 0xF900 <= code <= 0xFAFF:
        return _KANJI
    return (0.0, 0.0)


def shown(text: str) -> str:
    """The text as readers draw it: three periods, ASCII or full-width, are one ellipsis."""
    return text.replace("...", "…").replace("．．．", "…")


def advance(text: str) -> float:
    """Length of the text in em: full-width characters 1, half-width ones about 0.55."""
    total = 0.0
    for char in text:
        code = ord(char)
        total += 0.55 if code < 0x2000 or 0xFF61 <= code <= 0xFF9F else 1.0
    return total


# The .mokuro side


def upright_quad(quad, vertical: bool, max_thickness: float = MAX_FONT_SIZE) -> list[list[float]]:
    """The detected (possibly tilted) rectangle turned upright about its centre, its thickness
    capped. Corners: top-left, top-right, bottom-right, bottom-left. An upright rectangle
    within the cap comes back unchanged."""
    points = [(float(x), float(y)) for x, y in quad]
    cx = sum(x for x, _ in points) / 4
    cy = sum(y for _, y in points) / 4
    side_a = math.dist(points[0], points[1])
    side_b = math.dist(points[1], points[2])
    length, thickness = max(side_a, side_b), min(side_a, side_b)
    thickness = min(thickness, max_thickness)
    half_w, half_h = (thickness / 2, length / 2) if vertical else (length / 2, thickness / 2)
    x0, y0, x1, y1 = cx - half_w, cy - half_h, cx + half_w, cy + half_h
    return [[round(x, 1), round(y, 1)] for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]


def output_block(block: dict) -> dict:
    """A block as the .mokuro has it: upright line rectangles, font_size capped (the detected
    size stays in font_size_raw, for the viewer's white margin)."""
    block = dict(block)
    size = block.get("font_size")
    if size is not None:
        block["font_size"] = min(size, MAX_FONT_SIZE)
        block["font_size_raw"] = block.get("font_size_raw", size)
    if block.get("lines_coords"):
        vertical = bool(block.get("vertical"))
        block["lines_coords"] = [upright_quad(quad, vertical) for quad in block["lines_coords"]]
    return block


# The viewer side


def _weighted_median(values: list[float], weights: list[float]) -> float:
    order = sorted(range(len(values)), key=lambda i: values[i])
    total = sum(weights)
    running = 0.0
    for i in order:
        running += weights[i]
        if running >= total / 2:
            return values[i]
    return values[order[-1]]


def _pitch(main: float, cross: float, text: str) -> tuple[float, float, float] | None:
    """(pitch, lead, trail): the step from one character to the next that fills the line.
    Text spread wider than it is thick (a title, tracked out) keeps glyphs as big as the
    rectangle is thick, and the rest of the length goes between them."""
    em = advance(text)
    count = len(text)
    if not text or em <= 0 or main <= 0 or cross <= 0:
        return None
    lead, trail = _inset(text[0])[0], _inset(text[-1])[1]
    cells = em - lead - trail
    if cells < MIN_CELL_SHARE * em:
        lead = trail = 0.0
        cells = em
    pitch = main / cells
    if pitch > cross and count >= 2:
        pitch = cross + (main - cells * cross) / (count - 1)
    return pitch, lead, trail


def _ink_length(line: dict, pitch: float) -> float:
    """How long the line's ink is when its characters step `pitch` apart (inverse of _pitch)."""
    glyph = min(pitch, line["cross"]) if line["count"] >= 2 else pitch
    return line["em"] * glyph + (line["count"] - 1) * (pitch - glyph) - (line["lead"] + line["trail"]) * glyph


def _share_pitch(measured: list[dict]) -> None:
    """Gives the lines of a block one step where they are set at one (see SHARED_PITCH_*)."""
    waiting = [m for m in measured if m["pitch"] is not None]
    while waiting:
        long = [m for m in waiting if m["em"] - m["lead"] - m["trail"] >= SHARED_PITCH_MIN_CELLS]
        pool = long or waiting
        shared = _weighted_median([m["pitch"] for m in pool], [max(m["count"], 1) for m in pool])
        rest = []
        for m in waiting:
            miss = abs(_ink_length(m, shared) - m["main"])
            if m["pitch"] == shared or miss <= max(PITCH_SLACK_CELLS * shared, PITCH_SLACK_SHARE * m["main"]):
                m["pitch"] = shared
            else:
                rest.append(m)
        waiting = rest


def _measure(block):
    """Each line's quad measured (length, thickness, step, own size), or None without usable lines_coords."""
    coords = block.get("lines_coords") or []
    lines = [shown(line) for line in block.get("lines") or []]
    if not coords or len(coords) != len(lines):
        return None
    vertical = bool(block.get("vertical"))
    measured = []
    for quad, text in zip(coords, lines):
        xs = [p[0] for p in quad]
        ys = [p[1] for p in quad]
        x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
        main, cross = (y1 - y0, x1 - x0) if vertical else (x1 - x0, y1 - y0)
        if main <= 0 or cross <= 0:
            return None
        found = _pitch(main, cross, text)
        pitch, lead, trail = found if found else (cross, 0.0, 0.0)
        measured.append({
            "rect": (x0, y0, x1, y1), "main": main, "cross": cross, "text": text,
            "em": advance(text), "count": len(text), "pitch": pitch if found else None,
            "lead": lead, "trail": trail, "area": main * cross,
        })
    _share_pitch(measured)
    for m in measured:
        m["own"] = min(m["cross"], m["pitch"] if m["pitch"] is not None else m["cross"])
    return measured


def layout_block(block: dict) -> list[dict] | None:
    """Each line's place, relative to the block's box: x, y (top-left of the text run), fs
    (font size), ls (letter spacing), all page pixels. None without usable lines_coords."""
    measured = _measure(block)
    if measured is None:
        return None
    vertical = bool(block.get("vertical"))
    bx, by = block["box"][0], block["box"][1]

    # One size per balloon: the lines' own sizes, weighted by area, without small print.
    reference = _weighted_median([m["own"] for m in measured], [m["area"] for m in measured])
    body = [m for m in measured if m["own"] >= SMALL_SHARE * reference]
    size = _weighted_median([m["own"] for m in body], [m["area"] for m in body]) if body else reference

    result = []
    for m in measured:
        fits = (
            m["pitch"] is not None
            and size <= m["pitch"] * PITCH_SLACK
            and size <= m["cross"] * THICKNESS_SLACK
            and m["own"] >= SMALL_SHARE * reference
        )
        fs = min(size if fits else m["own"], MAX_FONT_SIZE)
        x0, y0, x1, y1 = m["rect"]
        # Across the text: centred on the rectangle. Along it: the first character's cell
        # starts its lead before the ink, and each character steps one pitch.
        ls, start = 0.0, 0.0
        if m["pitch"] is not None and len(m["text"]) >= 1:
            spacing = m["pitch"] - fs
            if MIN_SPACING_EM <= spacing / fs <= MAX_SPACING_EM:
                glyph = min(m["pitch"], m["cross"])
                ls = spacing if len(m["text"]) >= 2 else 0.0
                start = (glyph - fs) / 2 - m["lead"] * glyph
        if vertical:
            x, y = (x0 + x1) / 2 - fs / 2, y0 + start
        else:
            x, y = x0 + start, (y0 + y1) / 2 - fs / 2
        result.append({"x": round(x - bx, 1), "y": round(y - by, 1), "fs": round(fs, 2), "ls": round(ls, 2)})
    return result


def largest_letters(block):
    """The size of the largest letters in the block, from its own line quads (a balloon may mix
    sizes). Where the quads were capped, the detected size (font_size_raw) tells big text apart."""
    measured = _measure(block)
    detected = block.get("font_size_raw") or block.get("font_size") or 0
    if not measured:
        return detected
    largest = max(m["own"] for m in measured)
    return max(largest, detected) if largest >= MAX_FONT_SIZE - 0.5 else largest
