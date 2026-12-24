"""Synthetic "scanned" documents with known ground truth, for ClearScan tests."""
from __future__ import annotations

import io
from dataclasses import dataclass, field

import cv2
import numpy as np
import pymupdf
import pytest

from pdfedit.fonts import DEFAULT_FAMILIES, FontCatalog

BODY = (
    "The quick brown fox jumps over the lazy dog while the committee reviews "
    "the annual budget. Every proposal must include a detailed estimate of "
    "costs, a realistic schedule and the name of the person responsible for "
    "delivery. Late submissions will not be considered by the board."
)
BODY2 = (
    "Scanned documents are converted into real text, so that every paragraph "
    "can be edited, searched and copied like in the original file."
)


def installed(family: str) -> str:
    """The family, or the most similar installed one with the four styles; skips the test without any."""
    cat = FontCatalog.system()
    alike = next((g for g in DEFAULT_FAMILIES if family in g), ())
    for fam in (family, *alike, *(f for g in DEFAULT_FAMILIES for f in g)):
        if fam in cat.families and all(cat.has_style(fam, b, i) for b in (False, True) for i in (False, True)):
            return fam
    pytest.skip("no common font family installed")


@dataclass
class TWord:
    text: str
    family: str
    bold: bool
    italic: bool
    size: float
    color: tuple[float, float, float]


@dataclass
class Truth:
    words: list[str] = field(default_factory=list)
    families: dict[str, str] = field(default_factory=dict)  # sample word -> family
    styled: list[TWord] = field(default_factory=list)


def _wrap(text: str, font: pymupdf.Font, size: float, width: float) -> list[str]:
    lines, cur = [], ""
    for w in text.split():
        cand = f"{cur} {w}".strip()
        if font.text_length(cand, size) > width and cur:
            lines.append(cur)
            cur = w
        else:
            cur = cand
    return lines + [cur] if cur else lines


def make_born_digital(serif: str = "Times New Roman", sans: str = "Arial") -> tuple[bytes, Truth]:
    cat = FontCatalog.system()
    serif, sans = installed(serif), installed(sans)
    fs, fsb, fsi = (cat.face(serif, b, i) for b, i in ((0, 0), (1, 0), (0, 1)))
    fh = cat.face(sans, True, False)
    fb = cat.face(sans, False, False)
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    truth = Truth()

    def put(face, text, x, y, size, color=(0, 0, 0)):
        fname = f"F{abs(hash(face.path)) % 10**6}"
        page.insert_font(fontname=fname, fontfile=face.path, fontbuffer=None)
        page.insert_text((x, y), text, fontname=fname, fontsize=size, color=color)
        for w in text.split():
            truth.words.append(w)
            truth.styled.append(TWord(w, face.family, face.bold, face.italic, size, color))

    put(fh, "Annual Budget Report", 72, 100, 22, color=(0.1, 0.2, 0.55))
    truth.families["Annual"] = fh.family
    y = 140
    pf = pymupdf.Font(fontfile=fs.path)
    for ln in _wrap(BODY, pf, 11, 451):
        put(fs, ln, 72, y, 11)
        y += 14
    truth.families["committee"] = fs.family
    y += 10
    put(fsb, "Important:", 72, y, 11)
    put(fsi, "deadlines are strict.", 72 + pymupdf.Font(fontfile=fsb.path).text_length("Important: ", 11), y, 11)
    y += 30
    pb = pymupdf.Font(fontfile=fb.path)
    for ln in _wrap(BODY2, pb, 10, 451):
        put(fb, ln, 72, y, 10)
        y += 13
    truth.families["Scanned"] = fb.family
    y += 15
    page.draw_line((72, y), (523, y), color=(0, 0, 0), width=1)

    yy, xx = np.mgrid[0:200, 0:300]
    photo = np.dstack([(xx * 0.8) % 256, (yy * 1.2) % 256, 128 + 60 * np.sin(xx / 17.0)]).astype(np.uint8)
    ok, png = cv2.imencode(".png", photo)
    page.insert_image(pymupdf.Rect(72, y + 20, 252, y + 140), stream=png.tobytes())
    return doc.tobytes(), truth


def scan(pdf: bytes, dpi: int = 300, angle: float = 0.6, noise: float = 5.0, seed: int = 1) -> bytes:
    """Rasterizes a PDF like a flatbed scanner would: tinted paper, skew, noise, JPEG."""
    rng = np.random.default_rng(seed)
    src = pymupdf.open(stream=pdf)
    out = pymupdf.open()
    for page in src:
        pix = page.get_pixmap(dpi=dpi)
        img = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[:, :, :3].astype(np.float32)
        paper = np.array([238, 241, 245], np.float32)  # BGR-agnostic warm tint
        img = img / 255.0 * paper
        m = cv2.getRotationMatrix2D((pix.w / 2, pix.h / 2), angle, 1.0)
        img = cv2.warpAffine(img, m, (pix.w, pix.h), flags=cv2.INTER_LINEAR, borderValue=paper.tolist())
        img = cv2.GaussianBlur(img, (0, 0), 0.7)
        img += rng.normal(0, noise, img.shape)
        img = np.clip(img, 0, 255).astype(np.uint8)
        ok, jpg = cv2.imencode(".jpg", img[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
        p = out.new_page(width=page.rect.width, height=page.rect.height)
        p.insert_image(p.rect, stream=jpg.tobytes())
    buf = io.BytesIO()
    out.save(buf, garbage=3, deflate=True)
    return buf.getvalue()


ITALIAN = (
    "La società ha approvato il bilancio dell'esercizio con un utile più alto "
    "del previsto. Il consiglio proporrà la distribuzione di un dividendo e "
    "un piano di investimenti per i prossimi tre anni, perché la crescita "
    "resti sostenibile anche nei periodi più difficili."
)
ENGLISH = (
    "Each column is reconstructed independently, so the reading order of the "
    "page is preserved when the text is selected or copied. Fonts are matched "
    "against the scanned shapes and embedded as subsets."
)


def make_mixed() -> tuple[bytes, Truth]:
    """Two columns, two families, a coloured word, an underline and a ruled table."""
    cat = FontCatalog.system()
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    truth = Truth()
    fonts: dict[str, str] = {}

    def put(family, bold, italic, text, x, y, size, color=(0, 0, 0)):
        family = installed(family)
        face = cat.face(family, bold, italic)
        name = fonts.setdefault(face.path, f"F{len(fonts)}")
        page.insert_font(fontname=name, fontfile=face.path)
        page.insert_text((x, y), text, fontname=name, fontsize=size, color=color)
        f = pymupdf.Font(fontfile=face.path)
        for w in text.split():
            truth.words.append(w)
            truth.styled.append(TWord(w, family, bold, italic, size, color))
        return x + f.text_length(text + " ", size)

    put("Georgia", True, False, "Relazione annuale 2026", 60, 80, 20)
    y = 120
    f = pymupdf.Font(fontfile=cat.face(installed("Calibri"), False, False).path)
    for ln in _wrap(ITALIAN, f, 11, 220):
        put("Calibri", False, False, ln, 60, y, 11)
        y += 14
    x = put("Calibri", False, False, "Nota:", 60, y + 6, 11)
    x = put("Calibri", True, False, "urgente", x, y + 6, 11, color=(0.8, 0.05, 0.05))
    put("Calibri", False, False, "da firmare.", x, y + 6, 11)
    y = 120
    f = pymupdf.Font(fontfile=cat.face(installed("Georgia"), False, False).path)
    for ln in _wrap(ENGLISH, f, 10, 220):
        put("Georgia", False, False, ln, 315, y, 10)
        y += 13
    x = put("Georgia", False, True, "See the table below.", 315, y + 6, 10)
    page.draw_line((315, y + 8), (x - 3, y + 8), color=(0, 0, 0), width=0.6)

    top = 330
    rows = [("Voce", "2025", "2026"), ("Ricavi", "1.204", "1.388"), ("Costi", "980", "1.015"), ("Utile", "224", "373")]
    for i, row in enumerate(rows):
        yy = top + i * 22
        page.draw_line((60, yy), (400, yy), color=(0, 0, 0), width=0.8)
        for j, cell in enumerate(row):
            put("Calibri", i == 0, False, cell, 66 + j * 115, yy + 15, 11)
    page.draw_line((60, top + 4 * 22), (400, top + 4 * 22), color=(0, 0, 0), width=0.8)
    return doc.tobytes(), truth


@dataclass
class Score:
    words: float  # fraction of truth words reproduced, in order
    family: float  # of the reproduced words: right family
    style: float  # right bold/italic
    size: float  # within 0.25 pt
    pixel_diff: float  # mean abs grey difference of the renderings, 0..255


def evaluate(out_pdf: str, truth: Truth, orig_pdf: bytes) -> Score:
    import difflib

    cat = FontCatalog.system()
    by_ps = {}
    for fam in cat.families:
        for b in (False, True):
            for i in (False, True):
                if cat.has_style(fam, b, i):
                    by_ps.setdefault(cat.face(fam, b, i).postscript_name, (fam, b, i))
    doc = pymupdf.open(out_pdf)
    got = []
    for blk in doc[0].get_text("dict")["blocks"]:
        for ln in blk.get("lines", []):
            for sp in ln["spans"]:
                for w in sp["text"].split():
                    got.append((w, sp["font"], sp["size"]))
    sm = difflib.SequenceMatcher(a=[t.text for t in truth.styled], b=[g[0] for g in got], autojunk=False)
    pairs = [(truth.styled[i + k], got[j + k]) for i, j, n in sm.get_matching_blocks() for k in range(n)]
    n = max(1, len(pairs))
    fam = sum(by_ps.get(g[1], ("?",))[0] == t.family for t, g in pairs) / n
    sty = sum(by_ps.get(g[1], ("?", None, None))[1:] == (t.bold, t.italic) for t, g in pairs) / n
    size = sum(abs(g[2] - t.size) <= 0.25 for t, g in pairs) / n

    def gray(pdf):
        pix = pdf[0].get_pixmap(dpi=100, colorspace=pymupdf.csGRAY)
        return np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w).astype(np.int16)

    diff = float(np.abs(gray(doc) - gray(pymupdf.open(stream=orig_pdf))).mean())
    return Score(len(pairs) / len(truth.styled), fam, sty, size, diff)
