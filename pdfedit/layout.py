"""Reading structure on top of the OCR: columns, blocks, paragraphs and their order."""
from __future__ import annotations

import statistics

from .model import Box, Line, Paragraph, Rule, Word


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
    solid = words[0]
    for gap, w in zip(gaps, words[1:]):
        # in a table the typical gap is itself a gutter, and the cells beside it may sit between two rows
        staggered = abs(sum(w.box[1::2]) - sum(solid.box[1::2])) / 2 > 0.4 * h
        bar = w.box[2] - w.box[0] < 0.15 * h  # a piece of the rule between two cells
        if gap > limit or staggered and not bar and w.box[0] - solid.box[2] > 2.0 * h:
            parts.append(cur)
            cur = []
        cur.append(w)
        if not bar:
            solid = w
    parts.append(cur)
    if len(parts) == 1:
        return [ln]
    return [Line(p, _hull(w.box for w in p), baseline=ln.baseline, slope=ln.slope, ocr_par=ln.ocr_par, split=True)
            for p in parts]


def _level(a: Box, b: Box) -> bool:
    return b[1] <= (a[1] + a[3]) / 2 < b[3]


def split_rows(ln: Line) -> list[Line]:
    """Separates stacked rows that the OCR read as one line."""
    rows: list[list[Word]] = []
    h = _height(ln)
    # typical words first: a tall one (handwriting, a bracket) would span several rows
    for w in sorted(ln.words, key=lambda w: abs(w.box[3] - w.box[1] - h)):
        near = [r for r in rows if any(_level(w.box, o.box) or _level(o.box, w.box) for o in r)]
        if not near:
            rows.append([w])
            continue
        near[0].append(w)
        # on a skewed line the far ends meet only through the words in between
        if 0.6 * h < w.box[3] - w.box[1] < 1.5 * h:
            for r in near[1:]:
                near[0].extend(r)
                rows.remove(r)
    # lone punctuation legitimately sits above or below the letters
    solid = [r for r in rows if any(c.isalnum() for w in r for c in w.text)]
    if len(solid) < 2:
        return [ln]
    for r in rows:
        if r not in solid:
            min(solid, key=lambda s: abs(s[0].box[1] + s[0].box[3] - r[0].box[1] - r[0].box[3])).extend(r)
    out = []
    for r in sorted(solid, key=lambda r: r[0].box[1]):
        r.sort(key=lambda w: w.box[0])
        out.append(Line(r, _hull(w.box for w in r), baseline=max(w.box[3] for w in r), slope=ln.slope,
                        ocr_par=ln.ocr_par, split=True))
    return out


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
    # rows again within a cell: a taller cell beside it can hold two of them together
    lines = [row for p in paragraphs for ln in p.lines for whole in split_rows(ln) for part in split_line(whole)
             for row in split_rows(part)]
    out = []
    for blk in _blocks(lines, rules):
        for par in _paragraphs(blk):
            out.append(Paragraph(par, _hull(ln.box for ln in par)))
    return _xy_cut([(p.box, p) for p in out])

