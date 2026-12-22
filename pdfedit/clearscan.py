"""ClearScan: scanned pages -> editable PDF with real text, matched fonts, separate images."""
from __future__ import annotations

import os
import re
import statistics
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import pymupdf

from . import glyphs, imaging, layout, match, ocr, recreate, regions
from .fonts import FontCatalog
from .model import PageLayout, Word
from .writer import PdfBuilder

MIN_DPI, MAX_DPI = 300, 400


@dataclass
class Options:
    lang: str = "eng"
    background: str = "auto"  # auto | keep | none
    handwriting: str = "image"  # image: words no font matches stay as scanned | text: all become text
    suspect_conf: float = 40.0
    suspect_distance: float = 0.7
    deskew: bool = True
    rotate: bool = True
    force: bool = False  # also convert pages that already have visible text
    jobs: int | None = None


def page_needs_clearscan(page: pymupdf.Page) -> bool:
    """True for image-only pages, including OCR'd ones (invisible text only)."""
    return all(span["type"] == 3 or span["opacity"] == 0 for span in page.get_texttrace())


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


@dataclass
class _Recognized:
    wb: np.ndarray  # white-balanced, deskewed page
    norm: np.ndarray
    ink: np.ndarray
    rules: list
    rule_mask: np.ndarray
    paragraphs: list


_LETTERS = re.compile(r"[^\W\d_]")


def _recognize(rgb: np.ndarray, dpi: float, opts: Options, single_thread: bool) -> _Recognized:
    gray = imaging.to_gray(rgb)
    paper = imaging.paper_color(rgb, gray)
    if opts.deskew:
        angle = imaging.skew_angle(imaging.binarize(imaging.normalize(gray, imaging.background(gray, dpi))))
        if abs(angle) >= 0.05:
            rgb = imaging.rotate(rgb, -angle, paper)
    wb = np.clip(rgb.astype(np.float32) * (255.0 / np.maximum(np.array(paper, np.float32), 1)), 0, 255).astype(np.uint8)
    gray = imaging.to_gray(wb)
    norm = imaging.normalize(gray, imaging.background(gray, dpi))
    ink = imaging.binarize(norm)
    rules, rule_mask = imaging.find_rules(ink, norm, wb, dpi)
    ink &= ~rule_mask
    ocr_input = norm.copy()
    ocr_input[rule_mask] = 255  # underlines and table borders confuse the recognizer
    paragraphs = ocr.recognize(ocr_input, opts.lang, dpi, single_thread)
    ocr.refine(paragraphs, ocr_input, opts.lang, dpi, single_thread)
    paragraphs = layout.rebuild(paragraphs, rules)
    return _Recognized(wb, norm, ink, rules, rule_mask, paragraphs)


def _looks_unreadable(paragraphs) -> bool:
    words = [w for p in paragraphs for ln in p.lines for w in ln.words]
    if len(words) < 5 or statistics.median(w.conf for w in words) < 60:
        return True
    # sideways text reads as confident 1-2 symbol fragments, whatever the language set
    wordy = sum(len(_LETTERS.findall(w.text)) >= 3 for w in words)
    return wordy / len(words) < 0.25


def analyze(rgb: np.ndarray, dpi: float, opts: Options, single_thread: bool = True) -> tuple[PageLayout, int]:
    """Returns the layout and the clockwise quarter-turns applied to make the page upright."""
    rec = _recognize(rgb, dpi, opts, single_thread)
    turns = 0
    # orientation detection costs more than the OCR itself: only when the text reads badly
    if opts.rotate and _looks_unreadable(rec.paragraphs):
        turns = ocr.detect_rotation(imaging.to_gray(rgb), single_thread) // 90
        if turns:
            rgb = np.ascontiguousarray(np.rot90(rgb, k=-turns))
            rec = _recognize(rgb, dpi, opts, single_thread)
    return _build(rec, dpi, opts), turns


def _build(rec: _Recognized, dpi: float, opts: Options) -> PageLayout:
    catalog = FontCatalog.system()
    wb, norm, ink, paragraphs = rec.wb, rec.norm, rec.ink, rec.paragraphs
    page = PageLayout(width=wb.shape[1], height=wb.shape[0], dpi=dpi, paragraphs=paragraphs, rules=rec.rules)

    black = float(np.percentile(norm[ink], 5)) if ink.any() else 0.0
    dark = np.clip((255.0 - norm) / max(1.0, 255.0 - black), 0, 1).astype(np.float32)
    samples = {}
    for p in paragraphs:
        for ln in p.lines:
            for w in ln.words:
                if (s := match.measure(w, dark, ink, ln.box)) is not None:
                    samples[id(w)] = s
    ranking = match.assign(paragraphs, samples, catalog, dpi)
    page.unknown = glyphs.identify(paragraphs, dark, catalog, ranking, dpi)
    # their glyphs repeat like type does: printed text, however far from every installed font
    printed = {wid for u in page.unknown if u.limit is None for wid, fit in u.glyphs.fit.items() if fit <= glyphs.MAX_FIT}

    text_mask = np.zeros(ink.shape, bool)
    soft = norm < 235
    pad = max(1, int(dpi / 150))
    for p in paragraphs:
        for ln in p.lines:
            for w in ln.words:
                w.suspect = id(w) not in printed and _is_suspect(w, samples.get(id(w)), ln.size_px, opts)
                if not w.suspect:
                    x0, y0, x1, y1 = _union(w.box, w.ink)
                    x0, y0, x1, y1 = max(0, x0 - pad), max(0, y0 - pad), x1 + pad, y1 + pad
                    text_mask[y0:y1, x0:x1] |= soft[y0:y1, x0:x1]
    text_mask = cv2.dilate(text_mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    _assign_colors(paragraphs, wb, dark)

    clean = regions.fill_holes(wb, text_mask | rec.rule_mask, dpi)
    content = regions.content_mask(clean, dpi)
    keep_bg = opts.background == "keep" or (opts.background == "auto" and not regions.paper_is_plain(clean, content))
    if keep_bg:
        page.background = regions.background_image(clean, dpi)
    else:
        page.figures = regions.extract_figures(clean, content, dpi)
    return page


def _union(a, b):
    return a if b is None else (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def _is_suspect(w: Word, s, size_px: float, opts: Options) -> bool:
    if s is None or w.face is None or size_px <= 0:
        return True
    if opts.handwriting == "text":
        return False
    if w.conf < opts.suspect_conf:
        return True
    alnum = sum(c.isalnum() for c in w.text)
    if not alnum:  # punctuation: too little shape to judge
        return False
    # handwriting matches no font; short words score noisier, so they must miss by more
    limit = opts.suspect_distance * (1.0 if alnum >= 3 else 1.3)
    r = match.score(s, w.face, size_px)
    return r is None or r[0] > limit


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
    return tuple(int(round(v)) for v in c)


def _work(args) -> tuple[int, PageLayout | None, int, float, float]:
    path, pno, opts, single_thread = args
    if single_thread:
        cv2.setNumThreads(1)
    with pymupdf.open(path) as doc:
        page = doc[pno]
        if not opts.force and not page_needs_clearscan(page):
            return pno, None, 0, 0, 0
        rgb, dpi = render(page)
        w, h = page.rect.width, page.rect.height
    layout, turns = analyze(rgb, dpi, opts, single_thread)
    if turns % 2:
        w, h = h, w
    return pno, layout, turns, w, h


def convert(src: Path, dst: Path, opts: Options, pages: list[int] | None = None,
            progress: Callable[[int, int], None] | None = None) -> dict:
    ocr.check_tesseract(opts.lang)
    catalog = FontCatalog.system()
    tmp = None
    if src.suffix.lower() != ".pdf":
        src = tmp = _image_to_pdf(src)
    try:
        return _convert(src, dst, opts, catalog, pages, progress)
    finally:
        if tmp:
            tmp.unlink(missing_ok=True)


def _convert(src: Path, dst: Path, opts: Options, catalog: FontCatalog, pages: list[int] | None,
             progress: Callable[[int, int], None] | None) -> dict:
    doc = pymupdf.open(src)
    pages = pages if pages is not None else list(range(len(doc)))
    jobs = opts.jobs or max(1, min(len(pages), (os.cpu_count() or 2)))
    results: dict[int, tuple] = {}
    done = 0
    if jobs == 1:
        it = map(_work, [(str(src), p, opts, False) for p in pages])
        for r in it:
            results[r[0]] = r
            done += 1
            if progress:
                progress(done, len(pages))
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            for r in pool.map(_work, [(str(src), p, opts, True) for p in pages]):
                results[r[0]] = r
                done += 1
                if progress:
                    progress(done, len(pages))

    recreated = recreate.recreate([r[1] for _, r in sorted(results.items()) if r[1] is not None])
    builder = PdfBuilder(catalog, opts.lang)
    stats = {"converted": 0, "copied": 0, "recreated": len(recreated)}
    for pno in pages:
        _, layout, _, w, h = results[pno]
        if layout is None:
            builder.copy_page(doc, pno)
            stats["copied"] += 1
        else:
            builder.add_page(layout, w, h)
            stats["converted"] += 1
    builder.save(str(dst))
    return stats


def _image_to_pdf(path: Path) -> Path:
    fd, out = tempfile.mkstemp(prefix="pdfedit-", suffix=".pdf")
    os.close(fd)
    with pymupdf.open(path) as img, pymupdf.open("pdf", img.convert_to_pdf()) as pdf:
        pdf.save(out)
    return Path(out)
