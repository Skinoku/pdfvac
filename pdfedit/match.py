"""Font, size, style and position recovery by comparing scanned words with rendered candidates."""
from __future__ import annotations

import functools
import math
import statistics
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .fonts import DEFAULT_FAMILIES, FontCatalog, FontFace, advance, hb_font
from .model import Line, Paragraph, Word

STYLES = ((False, False), (True, False), (False, True), (True, True))
WIDTH_WEIGHT = 1.5
STYLE_MARGIN = 0.03  # a word leaves the paragraph's style only on clearer evidence
NOISY_MARGIN = 0.3  # the same, relative to how badly the paragraph's own style fits (rough scans)
SLANT_MARGIN = 0.04  # digits and slashes alone fit an italic almost as well
LONE_MARGIN = 0.08  # for a line or two of text to leave the page's main family
PER_PARAGRAPH = 6
COMMON = {fam for group in DEFAULT_FAMILIES for fam in group}
FAMILY_SAMPLE = 60
PRESELECT_SAMPLE = 16
FINALISTS = 8
PLAUSIBLE = 40  # families per word worth rendering, of the hundreds installed
CMP_HEIGHT = 48.0
CANON = 64.0


@dataclass
class Glyphs:
    """A rendered word: coverage of its ink box, plus where origin and baseline fall in it."""
    cov: np.ndarray  # uint8: thousands of these are cached
    left: float  # ink left edge minus pen origin, px
    top: float  # baseline minus ink top, px


@functools.lru_cache(maxsize=256)
def _pil_font(path: str, index: int, size: float) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size=size, index=index, layout_engine=ImageFont.Layout.BASIC)


@functools.lru_cache(maxsize=16384)
def _glyph(face: FontFace, ch: str) -> tuple[np.ndarray | None, int, int, float]:
    """(coverage, left, top relative to the pen/baseline, advance) of one character at CANON px."""
    font = _pil_font(face.path, face.index, CANON)
    adv = advance(face, ch) * CANON  # FreeType's hinted one is rounded to whole pixels
    x0, y0, x1, y1 = font.getbbox(ch, anchor="ls")
    if x1 <= x0 or y1 <= y0:
        return None, 0, 0, adv
    img = Image.new("L", (x1 - x0, y1 - y0), 0)
    ImageDraw.Draw(img).text((-x0, -y0), ch, font=font, fill=255, anchor="ls")
    return np.asarray(img), x0, y0, adv


@functools.lru_cache(maxsize=8192)
def canon(face: FontFace, text: str) -> Glyphs | None:
    """The word at CANON px, composed from cached glyphs; other sizes are derived by scaling."""
    parts, pen = [], 0.0
    for ch in text:
        cov, x0, y0, adv = _glyph(face, ch)
        if cov is not None:
            parts.append((cov, round(pen) + x0, y0))
        pen += adv
    if not parts:
        return None
    left = min(x for _, x, _ in parts)
    top = min(y for _, _, y in parts)
    w = max(x + c.shape[1] for c, x, _ in parts) - left
    h = max(y + c.shape[0] for c, _, y in parts) - top
    img = np.zeros((h, w), np.uint8)
    for c, x, y in parts:
        sl = img[y - top:y - top + c.shape[0], x - left:x - left + c.shape[1]]
        np.maximum(sl, c, out=sl)
    # 50% coverage, the same criterion used on the scan side
    rows, cols = np.nonzero(img.max(axis=1) > 127)[0], np.nonzero(img.max(axis=0) > 127)[0]
    if not len(rows):
        return None
    r0, r1, c0, c1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    return Glyphs(img[r0:r1, c0:c1], left=left + c0, top=-(top + r0))


@dataclass
class Sample:
    word: Word
    dark: np.ndarray  # darkness of the tight ink box, 0..1
    _cmp: np.ndarray | None = field(default=None, repr=False)

    @property
    def w(self) -> int:
        return self.dark.shape[1]

    @property
    def h(self) -> int:
        return self.dark.shape[0]

    @property
    def cmp(self) -> np.ndarray:
        if self._cmp is None:
            a = self.dark
            scale = min(1.0, CMP_HEIGHT / a.shape[0])
            if scale < 1.0:
                a = cv2.resize(a, (max(1, round(a.shape[1] * scale)), max(1, round(a.shape[0] * scale))),
                               interpolation=cv2.INTER_AREA)
            self._cmp = cv2.GaussianBlur(a, (3, 3), 0.6)
        return self._cmp

    @property
    def good(self) -> bool:
        return self.word.conf >= 80 and sum(c.isalnum() for c in self.word.text) >= 3


def measure(word: Word, dark: np.ndarray, ink: np.ndarray, line_box) -> Sample | None:
    """Tight ink box of the word; OCR boxes can clip glyphs, so whole touching components count."""
    x0, y0, x1, y1 = word.box
    pad = (line_box[3] - line_box[1]) // 2
    rx0, rx1 = max(0, x0 - pad), min(ink.shape[1], x1 + pad)
    ry0, ry1 = max(0, min(y0, line_box[1]) - pad // 2), min(ink.shape[0], max(y1, line_box[3]) + pad // 2)
    box_ink = ink[y0:y1, x0:x1]
    if not box_ink.any():
        return None
    # relative to the word's own ink, so coloured or grey text isn't measured thinner than black
    peak = max(0.2, float(np.percentile(dark[y0:y1, x0:x1][box_ink], 95)))
    rdark = np.clip(dark[ry0:ry1, rx0:rx1] / peak, 0, 1)
    region = (ink[ry0:ry1, rx0:rx1] & (rdark > 0.5)).astype(np.uint8)
    n, labels = cv2.connectedComponents(region, connectivity=8)
    inside = np.unique(labels[y0 - ry0:y1 - ry0, x0 - rx0:x1 - rx0])
    inside = inside[inside > 0]
    if not len(inside):
        return None
    sub = np.isin(labels, inside)
    rows, cols = np.nonzero(sub.any(axis=1))[0], np.nonzero(sub.any(axis=0))[0]
    if len(rows) < 2 or len(cols) < 2:
        return None
    word.ink = (rx0 + int(cols[0]), ry0 + int(rows[0]), rx0 + int(cols[-1]) + 1, ry0 + int(rows[-1]) + 1)
    r0, r1, c0, c1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    return Sample(word, rdark[r0:r1, c0:c1] * sub[r0:r1, c0:c1])


def distance(s: Sample, g: Glyphs) -> float:
    """Soft Jaccard distance between scanned and rendered ink, after stretching to the same box."""
    a = s.cmp
    cov = g.cov.astype(np.float32) / 255
    b = cv2.GaussianBlur(cv2.resize(cov, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA), (3, 3), 0.6)
    union = np.maximum(a, b).sum()
    return float(np.abs(a - b).sum() / union) if union > 0 else 1.0


def score(s: Sample, face: FontFace, size: float | None = None) -> tuple[float, float, Glyphs] | None:
    """(score, size px, canonical rendering); size is fitted to the ink height unless given."""
    g = canon(face, s.word.text)
    if g is None:
        return None
    gh, gw = g.cov.shape
    k = size / CANON if size else s.h / gh
    err = WIDTH_WEIGHT * abs(math.log(s.w / (gw * k)))
    if size:
        err += WIDTH_WEIGHT * abs(math.log(s.h / (gh * k)))
    return distance(s, g) + err, CANON * k, g


@functools.lru_cache(maxsize=None)
def _box(face: FontFace, ch: str) -> tuple[float, float, float, float, float]:
    """x0, x1, y0, y1 of the character's ink and its advance, in em, without rasterizing it."""
    font = hb_font(face.path, face.index)
    ext = font.get_glyph_extents(font.get_nominal_glyph(ord(ch)) or 0)
    u = font.face.upem
    x0, y1 = ext.x_bearing / u, ext.y_bearing / u
    return x0, x0 + ext.width / u, y1 + ext.height / u, y1, advance(face, ch)


def _width_error(s: Sample, face: FontFace) -> float:
    """The part of the score due to the word's proportions: a cheap lower bound of it."""
    pen, x0, x1, y0, y1 = 0.0, math.inf, -math.inf, math.inf, -math.inf
    for ch in s.word.text:
        a, b, c, d, adv = _box(face, ch)
        if b > a:
            x0, x1, y0, y1 = min(x0, pen + a), max(x1, pen + b), min(y0, c), max(y1, d)
        pen += adv
    return WIDTH_WEIGHT * abs(math.log(s.w / s.h * (y1 - y0) / (x1 - x0))) if x1 > x0 and y1 > y0 else math.inf


def _faces(catalog: FontCatalog, family: str) -> list[FontFace]:
    return [catalog.face(family, b, i) for b, i in STYLES if catalog.has_style(family, b, i)]


def best_style(s: Sample, catalog: FontCatalog, family: str) -> tuple[float, FontFace, float] | None:
    results = [(r[0], f, r[1]) for f in _faces(catalog, family) if (r := score(s, f))]
    return min(results, key=lambda t: t[0]) if results else None


def family_score(samples: list[Sample], catalog: FontCatalog, family: str) -> float:
    """Median over words of the best style's score: bold headings and mixed lines aren't penalized."""
    vals = [b[0] for s in samples if (b := best_style(s, catalog, family))]
    return statistics.median(vals) if vals else math.inf


def rank_families(paragraph_samples: list[list[Sample]], catalog: FontCatalog) -> list[str]:
    # a few words from every paragraph, so a font used only in one box still competes
    sample: list[Sample] = []
    pre: list[Sample] = []
    for ps in paragraph_samples:
        good = sorted((s for s in ps if s.good), key=lambda s: -len(s.word.text))
        sample += good[:PER_PARAGRAPH]
        pre += good[:2]
    sample = sorted(sample, key=lambda s: -len(s.word.text))[:FAMILY_SAMPLE]
    if not sample:
        return catalog.families
    pre = pre[:: max(1, len(pre) // PRESELECT_SAMPLE)][:PRESELECT_SAMPLE]
    bound = {fam: [min(_width_error(s, f) for f in _faces(catalog, fam)) for s in pre] for fam in catalog.families}
    overall = set(sorted(bound, key=lambda fam: statistics.median(bound[fam]))[:PLAUSIBLE])
    overall |= COMMON & set(bound)
    per_word = {fam: [math.inf] * len(pre) for fam in catalog.families}
    for i, s in enumerate(pre):
        for fam in overall | set(sorted(bound, key=lambda fam: bound[fam][i])[:PLAUSIBLE]):
            if b := best_style(s, catalog, fam):
                per_word[fam][i] = b[0]
    coarse = {fam: statistics.median(v) for fam, v in per_word.items()}
    finalists = set(sorted(coarse, key=coarse.get)[:FINALISTS // 2])
    for i in range(len(pre)):  # each word's favourite, or minority fonts never reach the final
        finalists.add(min(catalog.families, key=lambda fam: per_word[fam][i]))
    fine = {fam: family_score(sample, catalog, fam) for fam in finalists}
    return sorted(fine, key=fine.get) + [f for f in sorted(coarse, key=coarse.get) if f not in fine]


def _snap_size(px: float, dpi: float) -> float:
    pt = px * 72 / dpi
    half = round(pt * 2) / 2
    return half * dpi / 72 if abs(half / pt - 1) < 0.025 else px


def assign(paragraphs: list[Paragraph], samples: dict[int, Sample], catalog: FontCatalog, dpi: float) -> list[str]:
    """Picks family/style/size per word and line metrics (baseline, hscale, pen positions).

    Returns the page's families, best first."""
    par_samples = [[samples[id(w)] for ln in p.lines for w in ln.words if id(w) in samples] for p in paragraphs]
    ranking = rank_families(par_samples, catalog)
    for par, ps in zip(paragraphs, par_samples):
        family = _paragraph_family(ps, catalog, ranking[:max(FINALISTS, 1)])
        sizes = {}
        for ln in par.lines:
            fits = [(s, b) for w in ln.words if (s := samples.get(id(w))) and (b := best_style(s, catalog, family))]
            if size := _line_size(fits):
                sizes[id(ln)] = size
        if not sizes:
            for ln in par.lines:
                # no measurable ink, but the invisible text still needs a size
                ln.size_px = max(1.0, statistics.median(w.box[3] - w.box[1] for w in ln.words))
                for w in ln.words:
                    w.face = catalog.face(family, False, False)
            continue
        par_size = statistics.median(sizes.values())
        per_word: dict[int, dict[FontFace, float]] = {}
        votes: dict[FontFace, float] = {}
        for ln in par.lines:
            size = sizes.get(id(ln), par_size)
            if abs(size / par_size - 1) < 0.06:
                size = par_size
            ln.size_px = size
            for w in ln.words:
                if s := samples.get(id(w)):
                    sc = {f: r[0] for f in _faces(catalog, family) if (r := score(s, f, ln.size_px))}
                    per_word[id(w)] = sc
                    if sc and s.good:
                        best = min(sc, key=lambda f: sc[f] + SLANT_MARGIN * f.italic)
                        votes[best] = votes.get(best, 0) + len(w.text)
        base = max(votes, key=votes.get) if votes else catalog.face(family, False, False)
        misfit = statistics.median([sc[base] for sc in per_word.values() if base in sc] or [0.0])
        margin = max(STYLE_MARGIN, NOISY_MARGIN * misfit)
        for ln in par.lines:
            line_base = _line_style(ln, per_word, base, margin)
            for w in ln.words:
                sc = per_word.get(id(w), {})
                w.face = line_base
                letters = sum(c.isalnum() for c in w.text)
                if line_base in sc and letters >= 2:
                    best = min(sc, key=sc.get)
                    if sc[best] < sc[line_base] - margin * (3 if letters == 2 else 1):
                        w.face = best
    _harmonize_sizes(paragraphs, dpi)
    for par in paragraphs:
        for ln in par.lines:
            if ln.size_px > 0:
                place_line(ln)
    return ranking


def _line_style(ln: Line, scores: dict[int, dict[FontFace, float]], base: FontFace,
                margin: float) -> FontFace:
    """The style of most of the line: forms alternate upright and italic lines in one paragraph."""
    words = [(sum(c.isalnum() for c in w.text), sc) for w in ln.words if base in (sc := scores.get(id(w), {}))]
    letters = sum(n for n, _ in words)
    if letters < 6:
        return base
    faces = set.intersection(*(set(sc) for _, sc in words))
    # ink spread mimics bold, nothing mimics a slant
    cost = {f: sum(n * sc[f] for n, sc in words) / letters
            + (0.0 if f == base else STYLE_MARGIN if f.bold == base.bold else margin) for f in faces}
    return min(cost, key=lambda f: (cost[f], f.key))


def _line_size(fits: list[tuple[Sample, tuple]]) -> float | None:
    """Size from word widths when they agree with the ink heights (blur barely affects a long
    width, but shaves a visible fraction off a 40 px height); heights alone for scaled type."""
    good = [(s, b) for s, b in fits if s.good] or fits
    if not good:
        return None
    by_height = statistics.median(b[2] for _, b in good)
    widths = [CANON * s.w / g.cov.shape[1] for s, b in good if (g := canon(b[1], s.word.text))]
    if not widths:
        return by_height
    by_width = statistics.median(widths)
    return by_width if abs(by_width / by_height - 1) < 0.06 else by_height


def _harmonize_sizes(paragraphs: list[Paragraph], dpi: float) -> None:
    """Snaps line sizes to the page's dominant sizes, then to the half-point grid.

    Short lines measure slightly small (thin strokes fade in the scan), while a page
    usually has only a handful of distinct sizes.
    """
    lines = [ln for p in paragraphs for ln in p.lines if ln.size_px > 0]
    weight = {id(ln): sum(len(w.text) for w in ln.words) for ln in lines}
    centers: list[tuple[float, float]] = []
    for ln in sorted(lines, key=lambda ln: -weight[id(ln)]):
        for i, (c, wt) in enumerate(centers):
            if abs(ln.size_px / c - 1) < 0.04:
                centers[i] = (c, wt + weight[id(ln)])
                if wt >= 2 * weight[id(ln)]:
                    ln.size_px = c
                break
        else:
            centers.append((ln.size_px, weight[id(ln)]))
    for ln in lines:
        ln.size_px = _snap_size(ln.size_px, dpi)


def _paragraph_family(ps: list[Sample], catalog: FontCatalog, ranking: list[str]) -> str:
    good = [s for s in ps if s.good][:30]
    if not good:
        return ranking[0]
    if len(good) < 3:
        fits = {fam: family_score(good, catalog, fam) for fam in ranking}
        best = min(fits, key=fits.get)
        return best if fits[best] < fits[ranking[0]] - LONE_MARGIN else ranking[0]
    # bias towards the page's dominant families, so short paragraphs don't drift
    drift = 3 * LONE_MARGIN / len(good)
    return min(ranking, key=lambda fam: family_score(good, catalog, fam) + 0.004 * ranking.index(fam)
               + drift * (fam != ranking[0]))


def _centres(w: Word) -> list[tuple[float, float, int]]:
    """(x in the scan, distance from the pen origin at CANON px) of the measured letters' ink centroids, and their index."""
    pen, at = 0.0, []
    for ch in w.text:
        cov, x0, _, adv = _glyph(w.face, ch)
        at.append(None if cov is None else pen + x0 + float((cov.sum(axis=0) @ np.arange(cov.shape[1])) / cov.sum()))
        pen += adv
    return [(x, at[i], i) for i, x in w.anchors if at[i] is not None] or [(w.ink[0], 0.0, 0)]


def _tracking(w: Word, width: float, size: float) -> float:
    """One scale fits the line, not each word: what is left would eat the spaces between them."""
    miss = w.ink[2] - w.ink[0] - width
    if w.suspect or len(w.text) < 2 or abs(miss) < 0.03 * width:
        return 0.0
    # more room is seldom needed: stains and touching strokes widen the ink too
    return min(0.02 * size, max(-0.08 * size, miss / (len(w.text) - 1)))


def place_line(ln: Line) -> None:
    """Baseline, horizontal scale and pen positions that put the faces' glyphs on the scanned ink."""
    baselines, ratios, placed = [], [], []
    k = ln.size_px / CANON
    for w in ln.words:
        g = canon(w.face, w.text) if w.ink else None
        if g is None:
            w.origin_x = float(w.box[0])
            continue
        placed.append((w, g))
        if w.suspect:  # pen strokes and stains stretch its ink box
            continue
        baselines.append(w.ink[1] + g.top * (w.ink[3] - w.ink[1]) / g.cov.shape[0])
        if sum(c.isalnum() for c in w.text) >= 3:
            ratios.append((w.ink[2] - w.ink[0]) / (g.cov.shape[1] * k))
    if baselines:
        ln.baseline = statistics.median(baselines)
        ln.slope = 0.0
    hs = statistics.median(ratios) if ratios else 1.0
    ln.hscale = 1.0 if abs(hs - 1) < 0.03 else min(1.25, max(0.8, hs))
    for w, g in placed:
        w.tracking = _tracking(w, g.cov.shape[1] * k * ln.hscale, ln.size_px)
        w.origin_x = w.ink[0] - g.left * k * ln.hscale
        if w.face.recreated and w.anchors:
            # its hairlines may be fainter in the scan than the ink threshold: trust the letters' centres
            w.origin_x = statistics.median(x - c * k * ln.hscale - i * w.tracking for x, c, i in _centres(w))
