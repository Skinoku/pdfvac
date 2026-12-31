"""ClearScan: scanned pages -> editable PDF with real text, matched fonts, separate images."""
from __future__ import annotations

import itertools
import multiprocessing
import os
import re
import statistics
import tempfile
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import pymupdf

from . import glyphs, imaging, layout, match, ocr, recreate, regions
from .areas import PageAreas, convert as convert_rect, pdf_to_view, text_centre, visible_box
from .fonts import FontCatalog, FontFace, advance
from .language import main_language
from .model import Line, PageLayout, Paragraph, Rule, Word
from .writer import PdfBuilder

MIN_DPI, MAX_DPI = 300, 400
LIGHT, DARK = 0.15, 0.85  # scanned ink taken as white and as solid: gives it the weight of the converted text


@dataclass
class Options:
    lang: str = "ita+eng"
    background: str = "auto"  # auto | keep | none
    handwriting: str = "image"  # image: words no font matches stay as scanned | text: all become text
    fonts: str = "match"  # match: installed fonts, recreating those that are missing | recreate: always from the scan
    suspect_conf: float = 40.0
    suspect_distance: float = 0.7
    deskew: bool = True
    rotate: bool = True
    force: bool = False  # also convert pages that already have visible text
    jobs: int | None = None


def page_needs_clearscan(page: pymupdf.Page) -> bool:
    """True for image-only pages, including OCR'd ones (invisible text only)."""
    return bool(page.get_image_info()) and all(span["type"] == 3 or span["opacity"] == 0 for span in page.get_texttrace())


def native_dpi(page: pymupdf.Page) -> float:
    best, area = 0.0, 0.0
    for info in page.get_image_info():
        r = pymupdf.Rect(info["bbox"])
        if r.width > 0 and r.get_area() > area:
            area, best = r.get_area(), info["width"] / (r.width / 72)
    return best


def render(page: pymupdf.Page) -> tuple[np.ndarray, int]:
    dpi = native_dpi(page) or MIN_DPI
    dpi = int(min(MAX_DPI, max(MIN_DPI, round(dpi))))
    pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB, alpha=False)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, 3).copy(), dpi


def _states_of_text(page: pymupdf.Page, areas: PageAreas) -> set[bool]:
    """The states of the areas holding visible text."""
    return {areas.included(*text_centre(s["bbox"], page))
            for b in page.get_text("dict")["blocks"] for ln in b.get("lines", []) for s in ln["spans"]
            if s["text"].strip() and s.get("alpha", 255) and s.get("char_flags", 16) & 48}


@dataclass
class _Zone:
    """The areas of a page that is not converted as a whole, on its raster."""
    areas: PageAreas  # in pixels of the page as displayed
    keep: bool  # the excluded part stays as it is in the source; otherwise it gets the classic OCR
    included: np.ndarray  # follows the raster when that is turned and deskewed
    page_size: tuple[int, int]  # of the page as displayed, px
    to_page: np.ndarray = field(default_factory=lambda: np.eye(3))  # raster -> page as displayed

    @classmethod
    def create(cls, page: pymupdf.Page, areas: PageAreas, keep: bool, shape: tuple[int, int]) -> _Zone:
        h, w = shape
        to_px = pdf_to_view(page) * pymupdf.Matrix(w / page.rect.width, h / page.rect.height)
        areas = replace(areas, masks=tuple(convert_rect(m, to_px) for m in areas.masks))
        x, y = np.arange(w)[None, :] + 0.5, np.arange(h)[:, None] + 0.5
        return cls(areas, keep, np.broadcast_to(areas.included(x, y), shape).copy(), (w, h))

    def turned(self, turns: int) -> _Zone:
        m, h, w = self.to_page, *self.included.shape
        for _ in range(turns):
            m = m @ np.array([[0, 1, 0], [-1, 0, h], [0, 0, 1.0]])
            h, w = w, h
        return replace(self, included=np.ascontiguousarray(np.rot90(self.included, k=-turns)), to_page=m)

    @property
    def pivot(self) -> tuple[float, float] | None:
        """Deskewing must not move the text away from what stays around it."""
        if not self.keep or not self.included.any():
            return None
        x, y, w, h = cv2.boundingRect(self.included.astype(np.uint8))
        return x + w / 2, y + h / 2

    @property
    def drift(self) -> float:
        """How far deskewing moved the farthest included pixel."""
        _, _, w, h = cv2.boundingRect(self.included.astype(np.uint8))
        tilt = np.angle(complex(self.to_page[0, 0], self.to_page[1, 0]) ** 4) / 4  # without the quarter-turns
        return float(np.hypot(w, h) * abs(np.sin(tilt / 2)))

    def rotated(self, deg: float) -> _Zone:
        h, w = self.included.shape
        m = np.vstack([cv2.getRotationMatrix2D(self.pivot or (w / 2, h / 2), deg, 1.0), [0, 0, 1]])
        return replace(self, included=imaging.rotate(self.included, deg, 0, self.pivot),
                       to_page=self.to_page @ np.linalg.inv(m))

    def near(self, dpi: float) -> np.ndarray:
        """The included areas, with room for the words that cross their edges."""
        kernel = np.ones((int(dpi * 0.5) | 1, int(dpi * 4) | 1), np.uint8)
        return cv2.dilate(self.included.astype(np.uint8), kernel).astype(bool)

    def split(self, paragraphs: list[Paragraph]) -> tuple[list[Paragraph], list[Paragraph], list[Paragraph]]:
        """(included, excluded, both in reading order): every word goes, whole, where its centre is."""
        h, w = self.included.shape

        def state(v: Word) -> bool:
            return bool(self.included[min(h - 1, (v.box[1] + v.box[3]) // 2), min(w - 1, (v.box[0] + v.box[2]) // 2)])

        sides, ordered = {True: [], False: []}, []
        for p in paragraphs:
            parts = []
            for ln in p.lines:
                for side, words in itertools.groupby(ln.words, state):
                    words = list(words)
                    box = min(v.box[0] for v in words), ln.box[1], max(v.box[2] for v in words), ln.box[3]
                    parts.append((side, replace(ln, words=words, box=box, split=ln.split or len(words) < len(ln.words),
                                                baseline=ln.baseline + ln.slope * (box[0] - ln.box[0]))))
            ordered.append(Paragraph([ln for _, ln in parts], p.box))
            for side, found in sides.items():
                if lines := [ln for s, ln in parts if s == side]:
                    found.append(Paragraph(lines, p.box))
        return sides[True], sides[False], ordered

    def claim(self, paragraphs: list[Paragraph], excluded: list[Paragraph], dpi: float):
        """Gives words at the edges, whole, to their own side.

        Returns the pixels that are converted and the rectangles where the source shows through.
        """
        pad = max(2, int(dpi / 100))
        h, w = self.included.shape
        boxes = {state: [(max(0, v.box[0] - pad), max(0, v.box[1] - pad), min(w, v.box[2] + pad), min(h, v.box[3] + pad))
                         for p in side for ln in p.lines for v in ln.words]
                 for state, side in ((True, paragraphs), (False, excluded))}
        crossing = {state: [b for b in found if (self.included[b[1]:b[3], b[0]:b[2]] != state).any()]
                    for state, found in boxes.items()}
        own = self.included.copy()
        for state, found in crossing.items():
            rivals = [b for b in boxes[not state] if any(_meet(b, c) for c in found)]
            for x0, y0, x1, y1 in found:
                free = np.ones((y1 - y0, x1 - x0), bool)
                for r in rivals:  # where both sides have a word, the mask decides
                    free[max(0, r[1] - y0):max(0, r[3] - y0), max(0, r[0] - x0):max(0, r[2] - x0)] = False
                own[y0:y1, x0:x1][free] = state
        return own, self._source_rects(crossing, boxes)

    def _source_rects(self, crossing, boxes) -> list[tuple[float, float, float, float]]:
        def on_page(b):
            corners = self.to_page @ np.array([[b[0], b[2], b[0], b[2]], [b[1], b[1], b[3], b[3]], [1, 1, 1, 1.0]])
            return *corners[:2].min(axis=1), *corners[:2].max(axis=1)

        words = {state: [on_page(b) for b in found] for state, found in crossing.items()}
        rivals = {state: [on_page(b) for b in boxes[not state] if any(_meet(b, c) for c in found)]
                  for state, found in crossing.items()}
        edges = [*self.areas.masks, *words[True], *words[False], *rivals[True], *rivals[False]]
        xs, ys = (np.array(sorted({lo, hi} | {min(max(v, lo), hi) for e in edges for v in (e[i], e[i + 2])}))
                  for i, lo, hi in ((0, 0.0, self.page_size[0]), (1, 0.0, self.page_size[1])))
        x, y = ((xs[:-1] + xs[1:]) / 2)[None, :], ((ys[:-1] + ys[1:]) / 2)[:, None]
        state = np.broadcast_to(self.areas.included(x, y), (len(ys) - 1, len(xs) - 1)).copy()
        for side in (True, False):
            mine = PageAreas(False, tuple(words[side])).included(x, y)
            theirs = PageAreas(False, tuple(rivals[side])).included(x, y)
            state = np.where(mine & ~theirs, side, state)
        return _merge_cells(~state, xs, ys)


def _meet(a, b) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _merge_cells(on: np.ndarray, xs, ys) -> list[tuple[float, float, float, float]]:
    """Few rectangles covering the marked cells of a grid."""
    out, open_ = [], {}
    for j, row in enumerate(on):
        edges = np.flatnonzero(np.diff(np.concatenate([[0], row.astype(np.int8), [0]])))
        runs = set(zip(edges[::2], edges[1::2]))
        for run in [r for r in open_ if r not in runs]:
            out.append((xs[run[0]], ys[open_.pop(run)], xs[run[1]], ys[j]))
        for run in runs:
            open_.setdefault(run, j)
    out += [(xs[a], ys[j], xs[b], ys[-1]) for (a, b), j in open_.items()]
    return [tuple(float(v) for v in r) for r in out]


def _clip_rules(rules: list[Rule], own: np.ndarray) -> list[Rule]:
    out = []
    for r in rules:
        flat = r.y0 == r.y1
        a, b = (int(r.x0), int(r.x1)) if flat else (int(r.y0), int(r.y1))
        line = own[min(int(r.y0), own.shape[0] - 1), a:b] if flat else own[a:b, min(int(r.x0), own.shape[1] - 1)]
        edges = np.flatnonzero(np.diff(np.concatenate([[0], line.astype(np.int8), [0]])))
        for s, e in zip(edges[::2], edges[1::2]):
            out.append(replace(r, x0=a + s, x1=a + e) if flat else replace(r, y0=a + s, y1=a + e))
    return out


@dataclass
class _Recognized:
    wb: np.ndarray  # white-balanced, deskewed page
    norm: np.ndarray
    ink: np.ndarray
    flipped: np.ndarray  # boxes whose light text is dark in norm and ink
    rules: list
    rule_mask: np.ndarray
    paragraphs: list
    ordered: list  # with the excluded ones
    excluded: list  # paragraphs that are not converted
    own: np.ndarray | None = None  # pixels to convert, when the source stays around them
    original: list | None = None
    drift: float = 0.0


_LETTERS = re.compile(r"[^\W\d_]")


def _recognize(rgb: np.ndarray, dpi: float, opts: Options, final: bool,
               zone: _Zone | None = None) -> _Recognized | None:
    """None when the text reads badly, unless this is the final attempt."""
    gray = imaging.to_gray(rgb)
    paper = imaging.paper_color(rgb, gray)
    if opts.deskew:
        angle = imaging.skew_angle(imaging.binarize(imaging.normalize(gray, imaging.background(gray, dpi))))
        if abs(angle) >= 0.05:
            rgb = imaging.rotate(rgb, -angle, paper, zone.pivot if zone else None)
            zone = zone and zone.rotated(-angle)
    wb = imaging.white_balance(rgb, paper)
    gray = imaging.to_gray(wb)
    norm = imaging.normalize(gray, imaging.background(gray, dpi))
    flipped = imaging.flip_reversed(gray, norm, dpi)
    ink = imaging.binarize(norm)
    rules, rule_mask = imaging.find_rules(ink, norm, wb, dpi)
    crossing = imaging.crossing_ink(ink, rule_mask, dpi)
    ink &= ~rule_mask
    ocr_input = norm.copy()
    ocr_input[rule_mask & ~crossing] = 255  # underlines and table borders confuse the recognizer
    if zone and zone.keep:
        ocr_input[~zone.near(dpi)] = 255
    paragraphs = ocr.recognize(ocr_input, opts.lang, dpi)
    nearly_blank = ink.sum() < 0.03 * dpi ** 2  # less than a few words: no orientation reads better
    if not final and not nearly_blank and _looks_unreadable(paragraphs):
        return None
    ocr.refine(paragraphs, ocr_input, opts.lang, dpi)
    ocr.drop_repeats(paragraphs, ink)
    ocr.fix_bars(paragraphs)
    ocr.fix_plus_minus(paragraphs, ink)
    ocr.fix_times(paragraphs, ink)
    paragraphs = layout.rebuild(paragraphs, rules)
    excluded, ordered, own, original = [], paragraphs, None, None
    if zone:
        paragraphs, excluded, ordered = zone.split(paragraphs)
        if zone.keep:
            own, original = zone.claim(paragraphs, excluded, dpi)
            rules = _clip_rules(rules, own)
    return _Recognized(wb, norm, ink, flipped, rules, rule_mask, paragraphs, ordered, excluded, own, original,
                       zone.drift if own is not None else 0.0)


def _looks_unreadable(paragraphs) -> bool:
    words = [w for p in paragraphs for ln in p.lines for w in ln.words]
    if len(words) < 5 or statistics.median(w.conf for w in words) < 60:
        return True
    # sideways text reads as confident 1-2 symbol fragments, whatever the language set
    return sum(map(_wordy, words)) / len(words) < 0.25


def _wordy(w: Word) -> bool:
    # Tesseract also reads some sideways text, in boxes taller than wide
    return len(_LETTERS.findall(w.text)) >= 3 and w.box[2] - w.box[0] >= w.box[3] - w.box[1]


def _turns(rgb: np.ndarray, dpi: float, opts: Options) -> int:
    """Clockwise quarter-turns that make the page upright: Tesseract's own guess is often wrong on forms and cards."""
    gray = imaging.to_gray(rgb)
    norm = imaging.normalize(gray, imaging.background(gray, dpi))
    small = cv2.resize(norm, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)

    def score(turns: int) -> float:
        read = ocr.recognize(np.ascontiguousarray(np.rot90(small, k=-turns)), opts.lang, dpi / 2)
        return sum(len(w.text) * w.conf / 100 for p in read for ln in p.lines for w in ln.words if _wordy(w))

    scores = [score(t) for t in range(4)]
    best = max(range(4), key=scores.__getitem__)
    return best if scores[best] > max(40, 1.5 * scores[0]) else 0


def analyze(rgb: np.ndarray, dpi: float, opts: Options,
            zone: _Zone | None = None) -> tuple[PageLayout, int]:
    """Returns the layout and the clockwise quarter-turns applied to make the page upright."""
    turns = 0
    rec = _recognize(rgb, dpi, opts, final=not opts.rotate, zone=zone)
    # trying every orientation costs more than the OCR itself: only when the text reads badly
    if rec is None:
        turns = _turns(rgb, dpi, opts)
        if turns:
            rgb = np.ascontiguousarray(np.rot90(rgb, k=-turns))
            zone = zone and zone.turned(turns)
        rec = _recognize(rgb, dpi, opts, final=True, zone=zone)
    return _build(rec, dpi, opts), turns


def _build(rec: _Recognized, dpi: float, opts: Options) -> PageLayout:
    catalog = FontCatalog.system()
    wb, norm, ink = rec.wb, rec.norm, rec.ink
    # paragraphs cut by a mask are matched whole: the more text, the surer the font
    excluded = {id(ln) for p in rec.excluded for ln in p.lines}
    paragraphs = [p for p in rec.ordered if any(id(ln) not in excluded for ln in p.lines)]
    page = PageLayout(width=wb.shape[1], height=wb.shape[0], dpi=dpi, paragraphs=rec.paragraphs, rules=rec.rules)

    black = float(np.percentile(norm[ink], 5)) if ink.any() else 0.0
    dark = np.clip((255.0 - norm) / max(1.0, 255.0 - black), 0, 1).astype(np.float32)
    samples = {}
    for p in paragraphs:
        for ln in p.lines:
            for w in ln.words:
                if (s := match.measure(w, dark, ink, ln.box)) is not None:
                    samples[id(w)] = s
    ranking = match.assign(paragraphs, samples, catalog, dpi)
    page.unknown = glyphs.identify(paragraphs, dark, catalog, ranking, dpi, opts.fonts == "recreate")
    # their glyphs repeat like type does: printed text, however far from every installed font
    printed = {wid for u in page.unknown if u.unmatched for wid, fit in u.glyphs.fit.items() if fit <= glyphs.MAX_FIT}

    # words to recreate keep their first face until then, but are judged by the one that fits them
    fitted = {id(w): (u.face, u.size) for u in page.unknown if not u.unmatched
              for _, words in u.lines for w in words if w.face != u.face}

    def judged(w: Word, ln: Line) -> tuple[FontFace | None, float]:
        face, scale = fitted.get(id(w), (w.face, 1.0))
        return face, ln.size_px * scale

    sizes = [judged(w, ln)[1] for p in paragraphs for ln in p.lines if ln.size_px > 0
             for w in ln.words if w.conf >= 80 for c in w.text if c.isalnum()]
    usual_size = statistics.median(sizes) if sizes else 0.0

    text_mask = np.zeros(ink.shape, bool)
    kept = np.zeros(ink.shape, bool)
    soft = norm < 235
    pad = max(1, int(dpi / 150))
    for p in rec.paragraphs:
        for ln in p.lines:
            for w in ln.words:
                w.suspect = (id(w) not in printed
                             and _is_suspect(w, samples.get(id(w)), *judged(w, ln), opts, usual_size))
            if opts.handwriting != "text":
                _distrust_line(ln)
            if ln.size_px > 0 and any(w.suspect for w in ln.words):
                match.place_line(ln)
            for w in ln.words:
                if w.suspect:
                    kept[w.box[1]:w.box[3], w.box[0]:w.box[2]] = True
                else:
                    x0, y0, x1, y1 = _union(w.box, w.ink)
                    x0, y0, x1, y1 = max(0, x0 - pad), max(0, y0 - pad), x1 + pad, y1 + pad
                    text_mask[y0:y1, x0:x1] |= soft[y0:y1, x0:x1]
    if rec.excluded and rec.own is None:
        page.stencils = _stencils(rec, dark, text_mask, kept, opts)
        page.paragraphs = _searchable(rec, catalog)
    text_mask = cv2.dilate(text_mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    _assign_colors(paragraphs, wb, dark)

    clean = regions.fill_holes(wb, text_mask | rec.rule_mask, dpi)
    content = regions.content_mask(clean, dpi, kept)
    page.original, page.drift = rec.original, rec.drift
    not_paper = content if rec.own is None else content | ~rec.own
    keep_bg = opts.background == "keep" or (opts.background == "auto" and not regions.paper_is_plain(clean, not_paper))
    if not keep_bg:
        content |= regions.tints(clean, dpi)
    if rec.own is not None:
        clean[~rec.own] = 255
        content &= rec.own
    if keep_bg:
        page.background = regions.background_image(clean, dpi)
    else:
        page.figures = regions.extract_figures(clean, content, dpi)
    return page


def _stencils(rec: _Recognized, dark: np.ndarray, text_mask: np.ndarray, kept: np.ndarray, opts: Options) -> list:
    """The excluded words as scanned, with paper and ink levelled like the converted text; adds them to text_mask."""
    words = [(ln, w) for p in rec.excluded for ln in p.lines for w in ln.words]
    for ln, w in words:
        match.measure(w, dark, rec.ink, ln.box)
    _assign_colors(rec.excluded, rec.wb, dark)
    _, labels, _, centroids = cv2.connectedComponentsWithStats(rec.ink.astype(np.uint8), connectivity=8)
    layers: list[tuple[tuple, np.ndarray]] = []
    for _, w in words:
        x0, y0, x1, y1 = _union(w.box, w.ink)
        found = np.unique(labels[y0:y1, x0:x1])
        c = centroids[found]
        # whole letters only: a neighbour's descender stays with its own word
        found = found[(found > 0) & (c[:, 0] >= x0) & (c[:, 0] < x1) & (c[:, 1] >= y0) & (c[:, 1] < y1)]
        strokes = np.isin(labels[y0:y1, x0:x1], found)
        # stencils only darken: light text, even part of a word, stays in the picture of its box
        if w.conf < opts.suspect_conf or not len(found) or (strokes & rec.flipped[y0:y1, x0:x1]).any():
            kept[y0:y1, x0:x1] = True
            continue
        layer = next((m for color, m in layers if max(abs(a - b) for a, b in zip(color, w.color)) < 40), None)
        if layer is None:
            layer = np.zeros(rec.ink.shape, np.uint8)
            layers.append((w.color, layer))
        layer[y0:y1, x0:x1] |= strokes
    out = []
    for color, layer in layers:
        halo = cv2.dilate(layer, np.ones((5, 5), np.uint8)).astype(bool)
        text_mask |= halo & (rec.norm < 235)
        x, y, w, h = cv2.boundingRect(halo.astype(np.uint8))
        crop = np.s_[y:y + h, x:x + w]
        peak = max(0.2, float(np.percentile(dark[layer > 0], 95)))
        level = np.clip((dark[crop] / peak - LIGHT) / (DARK - LIGHT), 0, 1) * halo[crop]
        out.append(regions.stencil(level, color, (x, y, x + w, y + h)))
    return out


def _searchable(rec: _Recognized, catalog: FontCatalog) -> list[Paragraph]:
    """The page's paragraphs with the excluded words as classic OCR text: invisible, stretched over the scanned ones."""
    face = catalog.face("Arial" if "Arial" in catalog.families else catalog.families[0], False, False)
    excluded = {id(ln) for p in rec.excluded for ln in p.lines}
    out = []
    for p in rec.ordered:
        lines = []
        for ln in p.lines:
            if id(ln) not in excluded:
                lines.append(ln)
                continue
            size = max(4.0, 1.2 * statistics.median(w.box[3] - w.box[1] for w in ln.words))
            for w in ln.words:
                w = replace(w, suspect=True, face=face, origin_x=float(w.box[0]))
                natural = sum(advance(face, c) for c in w.text) * size
                lines.append(Line([w], w.box, baseline=ln.baseline, size_px=size,
                                  hscale=(w.box[2] - w.box[0]) / natural if natural else 1.0))
        out.append(Paragraph(lines, p.box))
    return out


def _union(a, b):
    return a if b is None else (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def _is_suspect(w: Word, s, face: FontFace | None, size_px: float, opts: Options, usual_size: float = 0.0) -> bool:
    if s is None or face is None or size_px <= 0:
        return True
    if opts.handwriting == "text":
        return False
    if w.conf < opts.suspect_conf:
        return True
    alnum = sum(c.isalnum() for c in w.text)
    if alnum >= 3 and s.h > 1.5 * s.w:  # sideways text
        return True
    if alnum < 3 and _misshapen(w, s, face, size_px):
        return True
    if not alnum:  # punctuation: too little shape to judge further
        return size_px > 2 * usual_size > 0
    if alnum < 3 and size_px > 2 * usual_size > 0:  # a stray symbol read into a drawing, or a drop cap
        r = match.score(s, face, size_px)
        return r is None or r[0] > 0.35
    # handwriting matches no font; short words score noisier, so they must miss by more
    limit = opts.suspect_distance * (1.0 if alnum >= 3 else 1.3)
    r = match.score(s, face, size_px)
    return r is None or r[0] > limit


def _misshapen(w: Word, s, face: FontFace, size_px: float) -> bool:
    g = match.canon(face, w.text)
    if g is None:
        return True
    k = size_px / match.CANON
    return any(abs(got - want * k) > 0.2 * size_px and not 0.6 < got / (want * k) < 1.7
               for got, want in zip((s.h, s.w), g.cov.shape))


def _distrust_line(ln) -> None:
    """Drawings and sideways text yield a few accidental matches among many failures."""
    letters = {id(w): sum(c.isalnum() for c in w.text) for w in ln.words}
    total = sum(letters.values())
    failed = sum(letters[id(w)] for w in ln.words if w.suspect)
    if not total or failed > 0.6 * total:
        for w in ln.words:
            w.suspect = True


def _assign_colors(paragraphs, rgb: np.ndarray, dark: np.ndarray) -> None:
    for p in paragraphs:
        colors = []
        for ln in p.lines:
            for w in ln.words:
                x0, y0, x1, y1 = _union(w.box, w.ink)
                d = dark[y0:y1, x0:x1]
                # stroke centres: thin strokes and JPEG chroma blur wash out the edges
                core = d >= max(0.5, float(np.percentile(d, 95)) * 0.9)
                px = rgb[y0:y1, x0:x1][core]
                w.color = _snap(np.median(px, axis=0)) if len(px) else (0, 0, 0)
                colors.append(w.color)
        if not colors:
            continue
        # one colour per paragraph unless a word clearly differs (e.g. a red keyword)
        med = tuple(int(statistics.median(c[i] for c in colors)) for i in range(3))
        for ln in p.lines:
            for w in ln.words:
                if max(abs(a - b) for a, b in zip(w.color, med)) < 60:
                    w.color = _snap(np.array(med))


def _snap(c: np.ndarray) -> tuple[int, int, int]:
    c = np.asarray(c, np.float32)
    if float(c.mean()) < 90 and float(c.max() - c.min()) < 30:
        return 0, 0, 0
    if float(c.min()) > 240:
        return 255, 255, 255
    return tuple(int(round(v)) for v in c)


def _work(args) -> tuple[int, PageLayout | None, int, float, float]:
    path, pno, opts, single_thread, areas, rest = args
    if single_thread:
        cv2.setNumThreads(1)
    zone = None
    with pymupdf.open(path) as doc:
        page = doc[pno]
        if areas is None:
            if not opts.force and not page_needs_clearscan(page):
                return pno, None, 0, 0, 0
        elif not opts.force and (written := _states_of_text(page, areas)):
            rest = "keep"  # real text around the areas is not to be rasterized
            if True in written or areas.states(visible_box(page)) == {False}:
                return pno, None, 0, 0, 0
        rgb, dpi = render(page)
        w, h = page.rect.width, page.rect.height
        if areas is not None:
            zone = _Zone.create(page, areas, rest == "keep", rgb.shape[:2])
    layout, turns = analyze(rgb, dpi, opts, zone)
    if turns % 2:
        w, h = h, w
    return pno, layout, turns, w, h


class Cancelled(Exception):
    pass


PAGE_MEMORY = 1100  # MB a worker takes at its peak, with its Tesseract


def _default_jobs(tasks: int) -> int:
    jobs = min(tasks, os.cpu_count() or 2)
    try:
        with open("/proc/meminfo") as fh:
            free = next(int(line.split()[1]) // 1024 for line in fh if line.startswith("MemAvailable"))
        jobs = min(jobs, free // PAGE_MEMORY)
    except (OSError, StopIteration):
        pass  # not Linux
    return max(1, jobs)


def _expendable() -> None:
    """If memory runs out, the system should stop this worker rather than the user's programs."""
    try:
        with open("/proc/self/oom_score_adj", "w") as fh:
            fh.write("900")
    except OSError:
        pass


def _parallel(tasks: list[tuple], jobs: int, cancelled: Callable[[], bool]):
    # a fork of the editor, which has other threads running, can deadlock
    start = "forkserver" if "forkserver" in multiprocessing.get_all_start_methods() else "spawn"
    pool = ProcessPoolExecutor(jobs, multiprocessing.get_context(start), _expendable)
    try:
        pending = {pool.submit(_work, t) for t in tasks}
        while pending:
            done, pending = wait(pending, timeout=0.2, return_when=FIRST_COMPLETED)
            if cancelled():
                raise Cancelled
            for f in done:
                yield f.result()
    except BrokenProcessPool as e:
        raise RuntimeError("a page worker was stopped, probably because memory ran out: "
                           "close other programs or convert fewer pages at a time") from e
    finally:
        if pending:
            for p in list((pool._processes or {}).values()):
                p.terminate()
        pool.shutdown(cancel_futures=True)


def convert(src: Path, dst: Path, opts: Options, pages: list[int] | None = None,
            progress: Callable[[int, int], None] | None = None, areas: list[PageAreas] | None = None,
            rest: str = "keep", cancelled: Callable[[], bool] | None = None) -> dict:
    """`areas` limits ClearScan to parts of the pages; `rest` is what happens to the others.

    keep: they stay exactly as they are | ocr: classic OCR, invisible text on the cleaned scan.
    `cancelled` is polled; once true, the workers are stopped and Cancelled is raised.
    """
    ocr.check_tesseract(opts.lang)
    catalog = FontCatalog.system()
    tmp = None
    if src.suffix.lower() != ".pdf":
        src = tmp = _image_to_pdf(src)
    try:
        return _convert(src, dst, opts, catalog, pages, progress, areas, rest, cancelled)
    finally:
        if tmp:
            tmp.unlink(missing_ok=True)


def _convert(src: Path, dst: Path, opts: Options, catalog: FontCatalog, pages: list[int] | None,
             progress: Callable[[int, int], None] | None, areas: list[PageAreas] | None, rest: str,
             cancelled: Callable[[], bool] | None) -> dict:
    doc = pymupdf.open(src)
    pages = pages if pages is not None else list(range(len(doc)))
    todo = list(dict.fromkeys(pages))  # a page asked for twice is converted once
    results: dict[int, tuple] = {}
    partial: dict[int, PageAreas] = {}
    if areas is not None:
        for p in todo:
            states = areas[p].states(visible_box(doc[p]))
            if states == {False} and rest == "keep":
                results[p] = p, None, 0, 0, 0
            elif False in states:
                partial[p] = areas[p]
    tasks = [(str(src), p, opts, True, partial.get(p), rest) for p in todo if p not in results]
    jobs = opts.jobs or _default_jobs(len(tasks))
    if progress and results:
        progress(len(results), len(todo))
    # what can be cancelled has to run in processes that can be stopped
    found = map(_work, [(*t[:3], False, *t[4:]) for t in tasks]) if jobs == 1 and cancelled is None \
        else _parallel(tasks, jobs, cancelled or (lambda: False))
    for r in found:
        results[r[0]] = r
        if progress:
            progress(len(results), len(todo))

    def check() -> None:
        if cancelled and cancelled():
            raise Cancelled

    recreated = recreate.recreate([r[1] for _, r in sorted(results.items()) if r[1] is not None], check)
    texts = (_text(doc[p], results[p][1], partial.get(p)) for p in todo)
    builder = PdfBuilder(catalog, main_language(opts.lang, texts))
    stats = {"converted": 0, "copied": 0, "recreated": len(recreated)}
    for pno in pages:
        check()
        _, layout, turns, w, h = results[pno]
        if layout is None:
            builder.copy_page(doc, pno)
            stats["copied"] += 1
        elif layout.original is not None:
            builder.overlay_page(doc, pno, layout, partial[pno], turns)
            stats["converted"] += 1
        else:
            builder.add_page(layout, w, h)
            stats["converted"] += 1
    builder.carry_over(doc, pages, [results[p][2] for p in pages])
    builder.save(str(dst), check)
    return stats


def _text(page: pymupdf.Page, layout: PageLayout | None, areas: PageAreas | None) -> str:
    """What the page will say: the converted words, and those of the source that stay."""
    if layout is None:
        return page.get_text()
    words = [w.text for p in layout.paragraphs for ln in p.lines for w in ln.words]
    if layout.original is not None:
        words += [w[4] for w in page.get_text("words") if not areas.included(*text_centre(w[:4], page))]
    return " ".join(words)


def _image_to_pdf(path: Path) -> Path:
    fd, out = tempfile.mkstemp(prefix="pdfedit-", suffix=".pdf")
    os.close(fd)
    with pymupdf.open(path) as img, pymupdf.open("pdf", img.convert_to_pdf()) as pdf:
        pdf.save(out)
    return Path(out)
