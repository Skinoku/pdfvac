"""Reading structure on top of the OCR: columns, blocks, paragraphs and their order."""
from __future__ import annotations

import statistics

from .model import Box, Line, Paragraph, Rule


def _hull(boxes) -> Box:
    boxes = list(boxes)
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))


def _height(ln: Line) -> int:
    return statistics.median(w.box[3] - w.box[1] for w in ln.words)


def split_line(ln: Line) -> list[Line]:
    """Cuts a line at gaps much wider than its word spacing (column gutters, table cells)."""
    words = sorted(ln.words, key=lambda w: w.box[0])
    if len(words) < 2:
        return [ln]
    gaps = [b.box[0] - a.box[2] for a, b in zip(words, words[1:])]
    h = _height(ln)
    typical = statistics.median(gaps)
    limit = max(2.0 * h, 4.0 * max(typical, 1))
    parts, cur = [], [words[0]]
    for gap, w in zip(gaps, words[1:]):
        if gap > limit:
            parts.append(cur)
            cur = []
        cur.append(w)
    parts.append(cur)
    if len(parts) == 1:
        return [ln]
    return [Line(p, _hull(w.box for w in p), baseline=ln.baseline, slope=ln.slope, ocr_par=ln.ocr_par, split=True)
            for p in parts]


def _overlap(a: Box, b: Box) -> float:
    return max(0, min(a[2], b[2]) - max(a[0], b[0]))


def _ruled_between(a: Box, b: Box, rules: list[Rule]) -> bool:
    for r in rules:
        if r.y0 == r.y1 and a[3] - 2 <= r.y0 <= b[1] + 2 and _overlap((r.x0, 0, r.x1, 0), (min(a[0], b[0]), 0, max(a[2], b[2]), 0)) > 0:
            return True
    return False


def _blocks(lines: list[Line], rules: list[Rule]) -> list[list[Line]]:
    blocks: list[list[Line]] = []
    for ln in sorted(lines, key=lambda ln: ln.box[1]):
        h = _height(ln)
        best, best_gap = None, None
        for blk in blocks:
            last = blk[-1]
            lh = _height(last)
            gap = ln.box[1] - last.box[3]
            # word-box heights swing with ascenders/descenders: only reject gross mismatches
            if not (-0.3 * h <= gap <= 1.2 * max(h, lh)) or not (0.55 < h / lh < 1.8):
                continue
            ov = _overlap(ln.box, last.box)
            aligned = abs(ln.box[0] - last.box[0]) < 1.5 * h
            if ov < 0.5 * min(ln.box[2] - ln.box[0], last.box[2] - last.box[0]) and not aligned:
                continue
            if _ruled_between(last.box, ln.box, rules):
                continue
            if best_gap is None or gap < best_gap:
                best, best_gap = blk, gap
        if best is None:
            blocks.append([ln])
        else:
            best.append(ln)
    return blocks


def _paragraphs(block: list[Line]) -> list[list[Line]]:
    if len(block) < 2:
        return [block]
    pitches = [b.box[1] - a.box[1] for a, b in zip(block, block[1:])]
    pitch = statistics.median(pitches)
    left = statistics.median(ln.box[0] for ln in block)
    out, cur = [], [block[0]]
    for prev, ln, p in zip(block, block[1:], pitches):
        h = _height(ln)
        new = p > 1.35 * pitch and p - pitch > 0.4 * h
        new |= ln.box[0] - left > 1.2 * h and abs(prev.box[0] - left) < 0.5 * h  # first-line indent
        new |= not prev.split and not ln.split and prev.ocr_par != ln.ocr_par and ln.box[0] - left > 0.5 * h
        if new:
            out.append(cur)
            cur = []
        cur.append(ln)
    out.append(cur)
    return out


def _xy_cut(items: list[tuple[Box, object]]) -> list[object]:
    """Reading order by recursive cuts, always at the widest gap on either axis.

    Widest-first keeps a column whose last block reaches below its neighbour in one piece.
    """
    if len(items) <= 1:
        return [it for _, it in items]
    best = None  # (gap, axis, position)
    for axis in (1, 0):
        lo, hi = axis, axis + 2
        ordered = sorted(items, key=lambda it: it[0][lo])
        reach = ordered[0][0][hi]
        for it in ordered[1:]:
            gap = it[0][lo] - reach
            if gap > 0 and (best is None or gap > best[0]):
                best = (gap, axis, it[0][lo])
            reach = max(reach, it[0][hi])
    if best is None:
        return [it for _, it in sorted(items, key=lambda it: (it[0][1], it[0][0]))]
    _, axis, pos = best
    first = [it for it in items if it[0][axis] < pos]
    second = [it for it in items if it[0][axis] >= pos]
    return _xy_cut(first) + _xy_cut(second)


def rebuild(paragraphs: list[Paragraph], rules: list[Rule]) -> list[Paragraph]:
    lines = [part for p in paragraphs for ln in p.lines for part in split_line(ln)]
    out = []
    for blk in _blocks(lines, rules):
        for par in _paragraphs(blk):
            out.append(Paragraph(par, _hull(ln.box for ln in par)))
    return _xy_cut([(p.box, p) for p in out])
