"""Tesseract adapter: image in, paragraphs/lines/words out."""
from __future__ import annotations

import contextlib
import os
import re
import shutil
import signal
import subprocess
import threading
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from .model import Line, Paragraph, Word

_NS = "{http://www.w3.org/1999/xhtml}"
_BBOX = re.compile(r"bbox (-?\d+) (-?\d+) (-?\d+) (-?\d+)")
_BASELINE = re.compile(r"baseline (-?[\d.]+) (-?[\d.]+)")
_WCONF = re.compile(r"x_wconf (-?[\d.]+)")


class OcrError(RuntimeError):
    pass


def check_tesseract(lang: str) -> None:
    if not shutil.which("tesseract"):
        raise OcrError("tesseract not found: install it with your package manager")
    out = subprocess.run(["tesseract", "--list-langs"], capture_output=True, text=True).stdout
    have = set(out.split()[1:]) if out else set()
    missing = [code for code in lang.split("+") if code not in have]
    if missing:
        raise OcrError(f"Tesseract language data missing: {', '.join(missing)} "
                       f"(e.g. pacman -S tesseract-data-{missing[0]})")


MAX_SHEET = 30000  # px; Tesseract refuses images over 32767


class _Terminated(BaseException):
    pass


@contextlib.contextmanager
def _dying_together():
    """A SIGTERM would end this process at once and leave Tesseract running."""
    if threading.current_thread() is not threading.main_thread() or signal.getsignal(signal.SIGTERM) != signal.SIG_DFL:
        yield
        return

    def stop(*_):
        raise _Terminated  # subprocess.run kills its child on any exception

    signal.signal(signal.SIGTERM, stop)
    try:
        yield
    except _Terminated:
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        os.kill(os.getpid(), signal.SIGTERM)
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_DFL)


def _run(gray: np.ndarray, args: list[str]) -> str:
    ok, png = cv2.imencode(".png", gray)
    # more threads gain a tenth of the time for twice the work, and stall for minutes on a busy machine
    env = {**os.environ, "OMP_THREAD_LIMIT": "1"}
    with _dying_together():
        proc = subprocess.run(["tesseract", "stdin", "stdout", *args], input=png.tobytes(),
                              capture_output=True, env=env)
    if proc.returncode != 0:
        raise OcrError(proc.stderr.decode(errors="replace").strip())
    return proc.stdout.decode("utf-8")


def recognize(gray: np.ndarray, lang: str, dpi: float, psm: str = "3") -> list[Paragraph]:
    hocr = _run(gray, ["-l", lang, "--dpi", str(int(round(dpi))), "--psm", psm, "hocr"])
    return parse_hocr(hocr)


def _title(el: ET.Element) -> str:
    return el.get("title", "")


def _box(title: str) -> tuple[int, int, int, int]:
    m = _BBOX.search(title)
    x0, y0, x1, y1 = (int(v) for v in m.groups())
    return x0, y0, x1, y1


def _by_class(root: ET.Element, cls: str):
    return (el for el in root.iter() if el.get("class") == cls)


def parse_hocr(hocr: str) -> list[Paragraph]:
    root = ET.fromstring(hocr.encode("utf-8"))
    paragraphs = []
    for pid, par in enumerate(_by_class(root, "ocr_par")):
        lines = []
        for ln in par.iter():
            if ln.get("class") not in ("ocr_line", "ocr_header", "ocr_caption", "ocr_textfloat"):
                continue
            t = _title(ln)
            lbox = _box(t)
            words = []
            for w in _by_class(ln, "ocrx_word"):
                text = "".join(w.itertext()).strip()
                if not text:
                    continue
                conf = _WCONF.search(_title(w))
                words.append(Word(text, _box(_title(w)), float(conf.group(1)) if conf else 0.0))
            if not words:
                continue
            slope, offset = 0.0, 0.0
            if m := _BASELINE.search(t):
                slope, offset = float(m.group(1)), float(m.group(2))
            # hOCR baseline offset is relative to the bottom-left corner of the line box
            lines.append(Line(words, lbox, baseline=lbox[3] + offset, slope=slope, ocr_par=pid))
        if lines:
            paragraphs.append(Paragraph(lines, _box(_title(par))))
    return paragraphs


def fix_bars(paragraphs: list[Paragraph]) -> None:
    """Tesseract reads a lone sans-serif I as a bar; real separators are taller than the letters."""
    for ln in (ln for p in paragraphs for ln in p.lines):
        heights = [w.box[3] - w.box[1] for w in ln.words if any(c.isalpha() for c in w.text)]
        for w in ln.words:
            if w.text == "|" and heights and w.box[3] - w.box[1] <= max(heights):
                w.text = "I"


def fix_plus_minus(paragraphs: list[Paragraph], ink: np.ndarray) -> None:
    """Tesseract reads ± as a plus: looks for the bar under it, no wider than the sign, unlike an underline."""
    for w in (w for p in paragraphs for ln in p.lines for w in ln.words if w.text.startswith("+")):
        x0, y0, x1, y1 = w.box
        h = y1 - y0
        left, top = max(0, x0 - h), max(0, y0 - 2)
        _, _, stats, _ = cv2.connectedComponentsWithStats(ink[top:y1 + h, left:x1 + h].astype(np.uint8), connectivity=8)
        parts = [(left + x, top + y, pw, ph) for x, y, pw, ph, _ in stats[1:].tolist()]
        signs = [c for c in parts if c[0] >= x0 - 2 and c[0] + c[2] <= x1 + 2 and c[1] < y1 and c[3] > 0.3 * h
                 and 0.7 < c[2] / c[3] < 1.4]
        if not signs:
            continue
        sx, sy, sw, sh = min(signs)
        for bx, by, bw, bh in parts:
            if bh <= 0.35 * sh and 0.8 * sw <= bw <= 1.6 * sw and 0 < by - (sy + sh) <= 0.6 * sh \
                    and abs(bx + bw / 2 - sx - sw / 2) <= 0.25 * sw:
                w.text = "±" + w.text[1:]
                w.box = (min(x0, bx), y0, max(x1, bx + bw), max(y1, by + bh))
                break


_TIME = re.compile(r"([01]\d|2[0-3]):[0-5]\d")


def fix_times(paragraphs: list[Paragraph], ink: np.ndarray) -> None:
    """Tesseract drops the colon of a time, or reads it as a digit: 13:10 becomes 1310 or 13110."""
    for w in (w for p in paragraphs for ln in p.lines for w in ln.words):
        if not re.fullmatch(r"[0-9]{4,5}", w.text):
            continue
        time = f"{w.text[:2]}:{w.text[-2:]}"
        if _TIME.fullmatch(time) and _has_colon(ink[w.box[1]:w.box[3], w.box[0]:w.box[2]]):
            w.text = time


def _has_colon(ink: np.ndarray) -> bool:
    """Two dots, one above the other, with two digits on at least one side: digits may touch."""
    h = ink.shape[0]
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    parts = [tuple(s) for s in stats[1:, :4].tolist()]
    digits = [c for c in parts if c[3] > 0.7 * h]
    dots = [c for c in parts if 0.1 * h < c[3] < 0.4 * h and 0.1 * h < c[2] < 0.4 * h]
    if len(dots) != 2:
        return False
    (ax, ay, aw, ah), (bx, by, bw, _) = sorted(dots, key=lambda c: c[1])
    if by < ay + ah + 0.1 * h or abs(ax + aw / 2 - bx - bw / 2) > 0.15 * h:
        return False
    left = sum(x + w <= min(ax, bx) + 1 for x, _, w, _ in digits)
    right = sum(x >= max(ax + aw, bx + bw) - 1 for x, _, _, _ in digits)
    return left + right == len(digits) and min(left, right) > 0 and max(left, right) == 2


def _bad(w: Word, line_h: float, min_conf: float) -> bool:
    return w.conf < min_conf or (w.box[3] - w.box[1]) > 1.6 * line_h or _lone(w)


def _lone(w: Word) -> bool:
    """Digits alone in a table cell are often read as letters, with middling confidence."""
    return len(w.text) <= 2 and w.conf < 90 and any(c.isalnum() for c in w.text)


def _reread(boxes: list[tuple[int, int, int, int]], gray: np.ndarray, lang: str, dpi: float) -> list[Word]:
    gap = int(dpi / 3)
    offsets, y, width = [], gap, 0
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        if offsets and y + (y1 - y0) + gap > MAX_SHEET:
            rest = _reread(boxes[i:], gray, lang, dpi)
            break
        offsets.append((x0, y0, y, y + (y1 - y0)))
        y += (y1 - y0) + gap
        width = max(width, x1 - x0)
    else:
        rest = []
    sheet = np.full((y, width + 2 * gap), 255, np.uint8)
    for (x0, y0, x1, y1), (_, _, sy, ey) in zip(boxes, offsets):
        sheet[sy:ey, gap:gap + x1 - x0] = gray[y0:y1, x0:x1]
    found = []
    for w in (w for p in recognize(sheet, lang, dpi, psm="6") for ln in p.lines for w in ln.words):
        cy = (w.box[1] + w.box[3]) / 2
        if hit := next((o for o in offsets if o[2] <= cy < o[3]), None):
            dx, dy = hit[0] - gap, hit[1] - hit[2]
            w.box = (w.box[0] + dx, w.box[1] + dy, w.box[2] + dx, w.box[3] + dy)
            found.append(w)
    return found + rest


def refine(paragraphs: list[Paragraph], gray: np.ndarray, lang: str, dpi: float,
           min_conf: float = 50.0) -> None:
    """Re-reads doubtful words in isolation, which fixes most line-finding glitches.

    All regions go on one sheet, separated by blank bands, so it costs a single OCR call
    (more only when the sheet would be taller than Tesseract accepts).
    """
    bad: list[tuple[Line, Word]] = []
    for p in paragraphs:
        for ln in p.lines:
            hs = sorted(w.box[3] - w.box[1] for w in ln.words)
            line_h = hs[len(hs) // 2]
            bad += [(ln, w) for w in ln.words if _bad(w, line_h, min_conf)]
    if not bad:
        return
    pad = int(dpi / 30)
    boxes = [(max(0, w.box[0] - pad), max(0, w.box[1] - pad),
              min(gray.shape[1], w.box[2] + pad), min(gray.shape[0], w.box[3] + pad)) for _, w in bad]
    found = _reread(boxes, gray, lang, dpi)

    bad_ids = {id(w) for _, w in bad}
    good_boxes = [(w.box, ln) for p in paragraphs for ln in p.lines for w in ln.words if id(w) not in bad_ids]
    for ln, w in bad:
        ln.words.remove(w)
    all_lines = [ln for p in paragraphs for ln in p.lines]
    placed: list[tuple[Word, Line]] = []
    for w in sorted(found, key=lambda w: -w.conf):
        if any(_iou(w.box, b) > 0.3 for b, _ in good_boxes):
            continue  # already read correctly as part of another line
        target = _line_at(w.box, all_lines)
        if target is None:
            continue
        if any(ln is target and _iou(w.box, o.box) > 0.3 for o, ln in placed):
            continue  # the padded crops of close words overlap
        placed.append((w, target))
        target.words.append(w)
        target.words.sort(key=lambda x: x.box[0])
    for ln, w in bad:
        # only their confidence was middling: better as first read than lost
        if _lone(w) and w.conf >= min_conf and not any(_iou(w.box, f.box) > 0.1 for f in found):
            ln.words.append(w)
            ln.words.sort(key=lambda x: x.box[0])
    for p in paragraphs:
        p.lines = [ln for ln in p.lines if ln.words]
        for ln in p.lines:
            ln.box = (min(w.box[0] for w in ln.words), ln.box[1], max(w.box[2] for w in ln.words), ln.box[3])
    paragraphs[:] = [p for p in paragraphs if p.lines]


def drop_repeats(paragraphs: list[Paragraph], ink: np.ndarray) -> None:
    """Removes the pieces of a word that were read again as words of their own, and joins two overlapping halves."""
    lines = [ln for p in paragraphs for ln in p.lines]
    gone: set[int] = set()
    words = sorted((w for ln in lines for w in ln.words), key=lambda w: -_area(w.box))
    for i, big in enumerate(words):
        if id(big) in gone or big.conf < 50:
            continue
        for w in words[i + 1:]:
            if id(w) in gone or not _h_overlap(big.box, w.box) > 0 or not _v_overlap(big.box, w.box) > 0:
                continue
            if _is_piece(w, big, ink):
                gone.add(id(w))
            elif joined := _joined(big, w, ink):
                big.text, big.box = joined
                big.conf = min(big.conf, w.conf)
                gone.add(id(w))
    if not gone:
        return
    for p in paragraphs:
        for ln in p.lines:
            ln.words = [w for w in ln.words if id(w) not in gone]
        p.lines = [ln for ln in p.lines if ln.words]
        for ln in p.lines:
            ln.box = (min(w.box[0] for w in ln.words), min(ln.box[1], *(w.box[1] for w in ln.words)),
                      max(w.box[2] for w in ln.words), max(ln.box[3], *(w.box[3] for w in ln.words)))
    paragraphs[:] = [p for p in paragraphs if p.lines]


def _is_piece(w: Word, big: Word, ink: np.ndarray) -> bool:
    if _h_overlap(w.box, big.box) * _v_overlap(w.box, big.box) < 0.8 * _area(w.box) \
            or big.box[3] - big.box[1] > 2.2 * (w.box[3] - w.box[1]):
        return False
    # Tesseract stretches some boxes over the next word, which must not be lost: it has other letters,
    # or a space before it
    if not _spelled_in(w, big):
        return False
    y0, y1 = max(w.box[1], big.box[1]), min(w.box[3], big.box[3])
    cols = np.nonzero(ink[y0:y1, big.box[0]:big.box[2]].any(axis=0))[0] + big.box[0]
    own = cols[(cols >= w.box[0]) & (cols < w.box[2])]
    if not len(own):
        return False
    left, right = cols[cols < w.box[0]], cols[cols >= w.box[2]]
    space = 0.2 * (big.box[3] - big.box[1])
    return (not len(left) or own[0] - left[-1] <= space) and (not len(right) or right[0] - own[-1] <= space)


def _spelled_in(w: Word, big: Word) -> bool:
    """Whether the letters are some of the bigger word's; cut ones are often misread."""
    n = len(w.text)
    if w.text in big.text:
        return True
    if n == 1:  # a sliver of a letter
        height, width = big.box[3] - big.box[1], big.box[2] - big.box[0]
        return w.text.isalnum() and w.box[2] - w.box[0] < 0.8 * min(width / len(big.text), 0.7 * height)
    return n > 2 and any(3 * sum(a == b for a, b in zip(w.text, big.text[i:])) >= 2 * n
                         for i in range(len(big.text) - n + 1))


def _joined(a: Word, b: Word, ink: np.ndarray) -> tuple[str, tuple[int, int, int, int]] | None:
    """Profi + roficiency: the text and box of the whole word."""
    if a.box[0] > b.box[0]:
        a, b = b, a
    if a.box[2] >= b.box[2] or _v_overlap(a.box, b.box) < 0.6 * min(a.box[3] - a.box[1], b.box[3] - b.box[1]):
        return None
    shared = next((n for n in range(min(len(a.text), len(b.text)) - 1, 2, -1) if a.text.endswith(b.text[:n])), 0)
    letter = (b.box[2] - b.box[0]) / len(b.text)
    if not shared or not 0.5 < _h_overlap(a.box, b.box) / (shared * letter) < 1.6:
        return None
    y0, y1 = max(a.box[1], b.box[1]), min(a.box[3], b.box[3])
    cols = np.nonzero(ink[y0:y1, a.box[0]:b.box[2]].any(axis=0))[0]
    if (np.diff(cols) - 1 > 0.2 * (y1 - y0)).any():  # a space: two words
        return None
    return a.text + b.text[shared:], (a.box[0], min(a.box[1], b.box[1]), b.box[2], max(a.box[3], b.box[3]))


def _line_at(box, lines: list[Line]) -> Line | None:
    """The line a word belongs to: of those at its height, the nearest sideways, as columns are often aligned."""
    best = max((_v_overlap(box, ln.box) for ln in lines), default=0)
    if best <= 0:
        return None
    return min((ln for ln in lines if _v_overlap(box, ln.box) >= 0.8 * best),
               key=lambda ln: (max(0, ln.box[0] - box[2], box[0] - ln.box[2]), -_v_overlap(box, ln.box),
                               abs(box[0] - ln.box[0])))


def _iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


def _area(b) -> float:
    return (b[2] - b[0]) * (b[3] - b[1])


def _h_overlap(a, b) -> float:
    return min(a[2], b[2]) - max(a[0], b[0])


def _v_overlap(a, b) -> float:
    return min(a[3], b[3]) - max(a[1], b[1])
