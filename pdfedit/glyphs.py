"""Average shape of every character of a scanned font, and how far installed fonts are from it."""
from __future__ import annotations

import functools
import math
import statistics
import string
from dataclasses import dataclass, field

import cv2
import numpy as np

from .fonts import FontCatalog, FontFace
from .match import CANON, COMMON, STYLES, _box, _glyph, _snap_size, canon, place_line
from .model import Line, Paragraph, UnknownFont, Word

EM = 128  # px per em of the averaged glyphs
ASCENT, HEIGHT, WIDTH = 160, 224, 256  # canvas, baseline at ASCENT
MAX_SAMPLES = 30
MIN_CONF = 75
MAX_LETTERS = 26
# installed fonts measure up to 5.3 on clean scans and 7.5 on rough 1-bit ones, other fonts over 6.5
UNKNOWN = 5.2  # thousandths of the em
NOISE_LIMIT = 14  # added per unit of noise: how much repeated letters differ
MIN_CHARS = 8  # fewer distinct letters say too little about a font
MAX_FIT = 0.25  # above it a character's occurrences differ like handwriting does
ROUGH = 0.1  # noise above which one-off letters prove nothing
REUSED = 1.4  # leeway, on rough scans, for fonts the page is known to use
ODD = 2.5
CANDIDATES = 10
SAME_WEIGHT = 0.24  # log ratio of ink; bold carries a third more
ASPECT_WEIGHT = 8.0  # a real condensed font beats a squeezed one
GAIN_WEIGHT = 0.1  # thicker strokes are expected of a scan, but not as much as bold is
RARE = 0.8  # handicap of fonts outside the common families, which only settles ties


@dataclass
class Shape:
    """Mean darkness of one character; its ink centroid sits at the canvas centre column."""
    mean: np.ndarray  # uint8, HEIGHT x WIDTH
    count: int

    @functools.cached_property
    def box(self) -> tuple[int, int, int, int] | None:
        """Rows and columns of the ink: y0, y1, x0, x1."""
        mask = self.mean > 127
        rows, cols = np.nonzero(mask.any(axis=1))[0], np.nonzero(mask.any(axis=0))[0]
        return (int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1) if len(rows) > 3 else None

    @functools.cached_property
    def field(self) -> tuple[np.ndarray, np.ndarray]:
        """Signed distance from the outline, and the outline's pixels."""
        mask = self.mean > 127
        return _sdf(mask), _outline(mask)


@dataclass
class GlyphSet:
    shapes: dict[str, Shape] = field(default_factory=dict)
    steps: list[tuple[str, str, float]] = field(default_factory=list)  # between neighbours' ink centroids, em
    fit: dict[int, float] = field(default_factory=dict)  # id(word) -> how much its glyphs differ from the average

    @functools.cached_property
    def reliable(self) -> dict[str, Shape]:
        """The letters to judge a font by: one-off ones are often misread, if others can do."""
        usable = {ch: sh for ch, sh in self.shapes.items() if ch.isalnum() and sh.box}
        repeated = {ch: sh for ch, sh in usable.items() if sh.count >= 3}
        chosen = repeated if len(repeated) >= 12 else usable
        return dict(sorted(chosen.items(), key=lambda t: -t[1].count)[:MAX_LETTERS])

    @property
    def noise(self) -> float:
        return statistics.median(self.fit.values()) if self.fit else 0.0


def _char_spans(face: FontFace, text: str) -> list[tuple[float, float] | None]:
    spans, pen = [], 0.0
    for ch in text:
        cov, x0, _, adv = _glyph(face, ch)
        spans.append(None if cov is None else (pen + x0, pen + x0 + cov.shape[1]))
        pen += adv
    return spans


def _split(w: Word, dark: np.ndarray) -> list[tuple[int, np.ndarray, int, int]]:
    """(char index, its darkness, page position of that crop) for the characters whose ink touches no neighbour."""
    g = canon(w.face, w.text)
    if g is None or w.ink is None:
        return []
    x0, y0, x1, y1 = w.ink
    pad = 2
    px0, py0 = max(0, x0 - pad), max(0, y0 - pad)
    area = dark[py0:y1 + pad, px0:x1 + pad]
    peak = max(0.2, float(np.percentile(area[area > 0.3], 90))) if (area > 0.3).any() else 1.0
    area = np.clip(area / peak, 0, 1)
    n, labels, stats, _ = cv2.connectedComponentsWithStats((area > 0.5).astype(np.uint8), connectivity=8)
    k = (x1 - x0) / g.cov.shape[1]
    spans = [s and ((s[0] - g.left) * k + x0 - px0, (s[1] - g.left) * k + x0 - px0)
             for s in _char_spans(w.face, w.text)]
    owner: dict[int, list[int]] = {}
    blocked: set[int] = set()
    for c in range(1, n):
        cx0, cw = stats[c, cv2.CC_STAT_LEFT], stats[c, cv2.CC_STAT_WIDTH]
        overlap = [(min(cx0 + cw, s[1]) - max(cx0, s[0]), i) for i, s in enumerate(spans) if s]
        overlap = [(o, i) for o, i in overlap if o > 0]
        if not overlap:
            continue
        best, i = max(overlap)
        others = [j for o, j in overlap if j != i and o > 0.5 * (spans[j][1] - spans[j][0])]
        if others and cw > 1.25 * (spans[i][1] - spans[i][0]):
            blocked.update([i, *others])
        elif stats[c, cv2.CC_STAT_AREA] >= 4:
            owner.setdefault(i, []).append(c)
    out = []
    for i, comps in owner.items():
        if i in blocked:
            continue
        bx0 = min(stats[c, cv2.CC_STAT_LEFT] for c in comps)
        bx1 = max(stats[c, cv2.CC_STAT_LEFT] + stats[c, cv2.CC_STAT_WIDTH] for c in comps)
        want = spans[i][1] - spans[i][0]
        if not 0.6 * want - 2 <= bx1 - bx0 <= 1.4 * want + 2:
            continue
        mine = np.isin(labels, comps)
        near = cv2.dilate(mine.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        rest = cv2.dilate(((labels > 0) & ~mine).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        near[:, bx0:bx1] = True  # hairlines fainter than the ink threshold
        crop = np.where(near & ~(rest & ~mine), area, 0)
        out.append((i, crop, px0, py0))
    return out


def _centroid(a: np.ndarray) -> tuple[float, float]:
    m = cv2.moments(a)
    return m["m10"] / m["m00"], m["m01"] / m["m00"]


_CANVAS = (slice(0, HEIGHT), slice(0, WIDTH))


def _center(a: np.ndarray, scale: float, cy: float, aspect: float = 1.0,
            window: tuple[slice, slice] = _CANVAS) -> np.ndarray:
    """Scales about the ink centroid and puts it at the centre column, cy above the baseline; only draws the window."""
    x, y = _centroid(a)
    sx = scale * aspect
    rows, cols = window
    m = np.array([[sx, 0, WIDTH / 2 - sx * x - cols.start], [0, scale, ASCENT - cy - scale * y - rows.start]], np.float32)
    size = cols.stop - cols.start, rows.stop - rows.start
    return cv2.warpAffine(a, m, size, flags=cv2.INTER_LINEAR)


def collect(lines: list[tuple[Line, list[Word]]], dark: np.ndarray) -> GlyphSet:
    crops: dict[str, list[tuple[np.ndarray, float, float, int]]] = {}
    errors: dict[int, list[float]] = {}
    out = GlyphSet()
    for ln, words in lines:
        k = EM / ln.size_px
        for w in words:
            if w.conf < MIN_CONF:
                continue
            prev, w.anchors = None, []
            for i, crop, ox, oy in sorted(_split(w, dark), key=lambda t: t[0]):
                ch = w.text[i]
                cx, cy = _centroid(crop)
                w.anchors.append((i, ox + cx))
                if prev and prev[0] == i - 1 and 0 < ox + cx - prev[1] < 1.5 * ln.size_px:
                    out.steps.append((w.text[i - 1], ch, (ox + cx - prev[1]) / ln.size_px))
                prev = (i, ox + cx)
                if len(crops.setdefault(ch, [])) < MAX_SAMPLES:
                    crops[ch].append((crop, k, (ln.baseline - oy - cy) * k, id(w)))
    for ch, items in crops.items():
        cy = statistics.median(c for _, _, c, _ in items)
        half = min(WIDTH // 2, int(max(crop.shape[1] * k for crop, k, _, _ in items)) + 4)
        cols = slice(WIDTH // 2 - half, WIDTH // 2 + half)
        stack = np.stack([_center(crop, k, cy, window=(slice(0, HEIGHT), cols)) for crop, k, _, _ in items])
        if len(stack) > 2:
            med = np.median(stack, axis=0)
            err = np.abs(stack - med).sum(axis=(1, 2)) / max(1.0, float(med.sum()))
            for e, (_, _, _, wid) in zip(err, items):
                errors.setdefault(wid, []).append(float(e))
            stack = stack[err <= max(0.25, 1.5 * float(np.median(err)))]  # misread characters
        mean = np.zeros((HEIGHT, WIDTH), np.uint8)
        mean[:, cols] = np.clip(stack.mean(axis=0), 0, 1) * 255
        out.shapes[ch] = Shape(mean, len(stack))
    out.fit = {wid: statistics.median(e) for wid, e in errors.items()}
    return out


def _sdf(mask: np.ndarray) -> np.ndarray:
    m = mask.astype(np.uint8)
    d = cv2.distanceTransform(m, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)
    return d - np.where(mask, 0.5, -0.5)  # the outline runs between pixels


def _outline(mask: np.ndarray) -> np.ndarray:
    return mask & ~cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)


@functools.lru_cache(maxsize=4096)
def _rendered(face: FontFace, ch: str) -> tuple[np.ndarray, int] | None:
    """(padded coverage, ink height) at CANON px."""
    cov = _glyph(face, ch)[0]
    return None if cov is None else (cv2.copyMakeBorder(cov.astype(np.float32) / 255, 2, 2, 2, 2, cv2.BORDER_CONSTANT), cov.shape[0])


BLURS = (0.0, 1.5, 2.5, 3.5, 5.0)  # px at EM


@dataclass
class Fit:
    deviation: float  # mean distance between the outlines, thousandths of the em
    gain: float = 0.0  # extra stroke weight of the scan per side, same unit
    blur: float = 0.0
    size: float = 1.0  # scanned glyphs relative to the installed ones
    aspect: float = 1.0  # extra horizontal scale, as word processors apply to squeeze text


def deviation(gs: GlyphSet, face: FontFace, blurs: tuple[float, ...] = BLURS) -> Fit:
    """How far the installed outlines are from the scanned ones.

    Differences of size and the uniform weight gain of printing and scanning don't count;
    blur does erode hairlines, so the installed glyphs are blurred like the scan."""
    ratios, widths, pairs = [], [], []
    for ch, sh in gs.reliable.items():
        r = _rendered(face, ch)
        if r is None:
            continue
        ratios.append((sh.box[1] - sh.box[0]) / (r[1] * EM / CANON))
        widths.append(((r[0].shape[1] - 4) * EM / CANON, sh.box[3] - sh.box[2]))
        pairs.append((sh, r[0]))
    if not pairs:
        return Fit(math.inf)
    k = statistics.median(ratios) * EM / CANON
    fits = []
    aspect = _aspect(widths, k * CANON / EM)
    for aspect in dict.fromkeys((1.0, aspect) if len(blurs) > 1 else (aspect,)):
        refs = [(sh, *_overlay(sh, cov, k, aspect)) for sh, cov in pairs]
        dev, gain, blur = min((*_compare(refs, blur), blur) for blur in blurs)
        fits.append(Fit(dev, gain, blur, k * CANON / EM, aspect))
    return min(fits, key=_cost)


def _aspect(widths: list[tuple[float, float]], size: float) -> float:
    """Horizontal scale of the scanned letters: a slope, since weight gain widens all of them alike."""
    ref, scan = np.array(widths, float).T
    if np.ptp(ref) < 0.2 * EM:
        return 1.0
    a = round(float(np.polyfit(ref * size, scan, 1)[0]), 2)
    return a if 0.75 <= a <= 1.25 and abs(a - 1) >= 0.03 else 1.0


def _cost(fit: Fit) -> float:
    """Deviation plus the implausibility of the adjustments it took."""
    return fit.deviation + GAIN_WEIGHT * abs(fit.gain) + ASPECT_WEIGHT * abs(math.log(fit.aspect))


@dataclass
class _Group:
    face: FontFace
    size: float
    hscale: float
    lines: list[tuple[Line, list[Word]]] = field(default_factory=list)


def _groups(paragraphs: list[Paragraph]) -> list[_Group]:
    groups: list[_Group] = []
    for ln in (ln for p in paragraphs for ln in p.lines if ln.size_px > 0):
        faces: dict[FontFace, list[Word]] = {}
        for w in ln.words:
            if w.face and w.ink:
                faces.setdefault(w.face, []).append(w)
        for face, words in faces.items():
            g = next((g for g in groups if g.face == face and abs(ln.size_px / g.size - 1) < 0.06
                      and abs(ln.hscale / g.hscale - 1) < 0.05), None)
            if g is None:
                groups.append(g := _Group(face, ln.size_px, ln.hscale))
            g.lines.append((ln, words))
    return sorted(groups, key=lambda g: -sum(len(w.text) for _, ws in g.lines for w in ws))


def identify(paragraphs: list[Paragraph], dark: np.ndarray, catalog: FontCatalog, ranking: list[str],
             dpi: float, force: bool = False) -> list[UnknownFont]:
    """Checks the word-by-word choices against each font's averaged glyphs: corrects the ones a
    sibling font fits better and returns the text no installed font fits; all printed text with `force`."""
    verdicts: dict[FontFace, tuple[FontFace, float]] = {}
    rebuilt: dict[FontFace, FontFace] = {}
    unknown: list[UnknownFont] = []
    minor: list[UnknownFont] = []
    groups = [(g, collect(g.lines, dark)) for g in _groups(paragraphs)]
    page_noise = statistics.median([e for _, gs in groups for e in gs.fit.values()] or [0.0])
    judged, unsettled = [], []
    for g, gs in groups:
        if len(gs.reliable) < MIN_CHARS:
            unsettled.append((g, gs))
            continue
        fit, face = _closest(gs, g.face, catalog, ranking)
        limit = UNKNOWN + NOISE_LIMIT * max(gs.noise, page_noise)
        judged.append((g, gs, fit, face, limit))
    rough = page_noise > ROUGH
    known = {face.family for _, _, fit, face, limit in judged if fit.deviation <= limit}
    for g, gs, fit, face, limit in judged:
        if fit.deviation > limit and rough and known and not force:
            faces = [catalog.face(fam, b, i) for fam in known for b, i in STYLES if catalog.has_style(fam, b, i)]
            again = [(deviation(gs, f, (fit.blur,)), f) for f in faces]
            if face.family in known:  # found by a finer comparison than this one
                again.append((fit, face))
            again, reused = min(again, key=lambda t: _cost(t[0]))
            if again.deviation <= REUSED * limit:
                fit, face, limit = again, reused, math.inf
        # one-off letters of a rough scan prove nothing
        sure = not rough or sum(sh.count >= 3 for sh in gs.reliable.values()) >= MIN_CHARS
        if (force or fit.deviation > limit and sure) and gs.noise <= MAX_FIT and 0.6 < fit.size < 1.6:
            unknown.append(_unknown(g, gs, face, fit, catalog))
            unknown[-1].unmatched = fit.deviation > limit
            rebuilt.setdefault(g.face, unknown[-1].face)
        else:
            verdicts.setdefault(g.face, (face, fit.size))
            _reassign(g, face, fit.size, dpi)
    for g, gs in unsettled:
        if force and gs.reliable and gs.noise <= MAX_FIT:
            face = rebuilt.get(g.face, g.face)
            fit = deviation(gs, face)
            if math.isfinite(fit.deviation):
                minor.append(UnknownFont(face, gs, g.lines, size=fit.size, blur=fit.blur, forced=True))
        elif verdict := verdicts.get(g.face):
            _reassign(g, *verdict, dpi)
        elif gs.shapes:
            minor.append(UnknownFont(g.face, gs, g.lines, limit=deviation(gs, g.face).deviation))
    return unknown + minor


def _unknown(g: _Group, gs: GlyphSet, face: FontFace, fit: Fit, catalog: FontCatalog) -> UnknownFont:
    if catalog.has_style(face.family, not face.bold, face.italic):
        other = catalog.face(face.family, not face.bold, face.italic)
        other_fit = deviation(gs, other)
        if abs(_ink_ratio(gs, other, other_fit)) < abs(_ink_ratio(gs, face, fit)):
            face, fit = other, other_fit
    for ch, sh in list(gs.shapes.items()):  # misread characters no other occurrence outvotes
        if sh.count < 3 and ch.isalnum() \
                and deviation(GlyphSet({ch: sh}), face, (fit.blur,)).deviation > ODD * max(fit.deviation, UNKNOWN):
            del gs.shapes[ch]
    return UnknownFont(face, gs, g.lines, size=fit.size, blur=fit.blur)


def _ink_ratio(gs: GlyphSet, face: FontFace, fit: Fit) -> float:
    """Log ratio of scanned to installed ink: which of a family's weights the text has."""
    area = (fit.size * EM / CANON) ** 2 * fit.aspect
    return math.log(statistics.median(float(sh.mean.sum()) / 255 / (float(r[0].sum()) * area)
                                      for ch, sh in gs.reliable.items() if (r := _rendered(face, ch))))


def _closest(gs: GlyphSet, start: FontFace, catalog: FontCatalog, ranking: list[str]) -> tuple[Fit, FontFace]:
    """The installed face nearest to the averaged glyphs."""
    def cost(fit: Fit, face: FontFace) -> float:
        return _cost(fit) + RARE * (face.family not in COMMON)

    first = deviation(gs, start)
    dist = _box_distances(gs, catalog) + [RARE * (f.family not in COMMON) for f in catalog.faces]
    near = [catalog.faces[i] for i in np.argsort(dist, kind="stable")[:CANDIDATES]]
    near += [catalog.face(fam, start.bold, start.italic) for fam in ranking[:3]]
    rough = [(deviation(gs, f, (first.blur,)), f) for f in dict.fromkeys(near) if f != start]
    best = sorted(rough, key=lambda t: cost(*t))[:3]
    i = BLURS.index(first.blur)
    around = BLURS[max(0, i - 1):i + 2]
    return min([(first, start), *((deviation(gs, f, around), f) for _, f in best)], key=lambda t: cost(*t))


_LETTERS = string.ascii_letters + string.digits


@functools.lru_cache(maxsize=2)
def _boxes(catalog: FontCatalog) -> np.ndarray:
    """Ink width and height of every letter in every installed face, thousandths of the em."""
    out = np.zeros((len(catalog.faces), len(_LETTERS), 2))
    for i, face in enumerate(catalog.faces):
        for j, ch in enumerate(_LETTERS):
            x0, x1, y0, y1, _ = _box(face, ch)
            out[i, j] = x1 - x0, y1 - y0
    return out * 1000


def _box_distances(gs: GlyphSet, catalog: FontCatalog) -> np.ndarray:
    """Compares only the sizes of the glyphs' ink boxes: fast enough for every installed face."""
    chars = [ch for ch in gs.reliable if ch in _LETTERS]
    if not chars:
        return np.zeros(len(catalog.faces))
    boxes = [gs.reliable[ch].box for ch in chars]
    scan = np.array([(x1 - x0, y1 - y0) for y0, y1, x0, x1 in boxes]) * 1000 / EM
    ref = np.maximum(_boxes(catalog)[:, [_LETTERS.index(ch) for ch in chars]], 1)
    ref = ref * np.median(scan[:, 1] / ref[:, :, 1], axis=1)[:, None, None]
    ref[:, :, 0] *= np.clip(np.median(scan[:, 0] / ref[:, :, 0], axis=1), 0.75, 1.25)[:, None]
    d = scan - ref
    return np.abs(d - np.median(d, axis=(1, 2), keepdims=True)).mean(axis=(1, 2))


def _reassign(g: _Group, face: FontFace, k: float, dpi: float) -> None:
    if face == g.face:
        return
    for ln, words in g.lines:
        for w in words:
            w.face = face
        if len(words) == len(ln.words):
            ln.size_px = _snap_size(ln.size_px * k, dpi)
        elif fitted := [(w.ink[3] - w.ink[1]) / drawn.cov.shape[0] * CANON for w in ln.words
                        if w.ink and w.face and sum(map(str.isalnum, w.text)) >= 3
                        and (drawn := canon(w.face, w.text))]:
            ln.size_px = _snap_size(statistics.median(fitted), dpi)
        place_line(ln)


def set_distance(a: GlyphSet, b: GlyphSet, min_chars: int = 5) -> tuple[float, float]:
    """(outline distance, size of a relative to b) over the characters both contain."""
    pairs = [(sh, b.shapes[ch]) for ch, sh in a.shapes.items()
             if ch.isalnum() and ch in b.shapes and sh.box and b.shapes[ch].box]
    if len(pairs) < min_chars:
        return math.inf, 1.0
    k = statistics.median((x.box[1] - x.box[0]) / (y.box[1] - y.box[0]) for x, y in pairs)
    ink = statistics.median(float(x.mean.sum()) / float(y.mean.sum()) for x, y in pairs) / k ** 2
    if abs(math.log(ink)) > SAME_WEIGHT:  # regular against bold
        return math.inf, k
    # the larger text of the two is the sharper one: blur whichever needs it
    there = [(x, *_overlay(x, y.mean.astype(np.float32) / 255, k)) for x, y in pairs]
    back = [(y, *_overlay(y, x.mean.astype(np.float32) / 255, 1 / k)) for x, y in pairs]
    return min(_compare(refs, blur)[0] for refs in (there, back) for blur in (0.0, 2.5)), k


def _overlay(sh: Shape, cov: np.ndarray, k: float, aspect: float = 1.0) -> tuple[np.ndarray, tuple[slice, slice]]:
    y0, y1, x0, x1 = sh.box
    pad = 12
    half = max(WIDTH / 2 - x0, x1 - WIDTH / 2, cov.shape[1] * k / 2) + pad
    x, y = _centroid(sh.mean)
    top, bottom = min(y0, y - cov.shape[0] * k / 2) - pad, max(y1, y + cov.shape[0] * k / 2) + pad
    window = (slice(max(0, int(top)), min(HEIGHT, int(bottom) + 1)),
              slice(max(0, int(WIDTH / 2 - half)), min(WIDTH, int(WIDTH / 2 + half) + 1)))
    return _center(cov, k, ASCENT - y, aspect, window), window


def _compare(refs: list, blur: float) -> tuple[float, float]:
    soft = [cv2.GaussianBlur(ref, (0, 0), blur) if blur else ref for _, ref, _ in refs]
    inked = np.concatenate([a[a > 0.3] for a in soft])[::7]
    peak = float(np.percentile(inked, 90)) if len(inked) else 1.0
    devs, weights = [], []
    for (sh, _, window), a in zip(refs, soft):
        ref = a > 0.5 * peak
        if not ref.any():
            continue
        sdf, edge = sh.field
        # edge pixels lie half a pixel inside the ink
        devs.append(np.concatenate([_sdf(ref)[edge[window]] - 0.5, 0.5 - sdf[window][_outline(ref)]]))
        weights.append(min(sh.count, 4))
    if not devs:
        return math.inf, 0.0
    gain = float(np.median(np.concatenate(devs)))
    per = [float(np.abs(d - gain).mean()) for d in devs]
    return float(np.average(per, weights=weights)) * 1000 / EM, gain * 1000 / EM
