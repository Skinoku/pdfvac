"""Editable view of a PDF: text blocks and images that can be changed, with undo."""
from __future__ import annotations

import contextlib
import os
import re
import statistics
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

from ..fonts import FontCatalog, FontFace, metrics
from .typeset import Frame, Para, Span, typeset

_SUBSET = re.compile(r"^[A-Z]{6}\+")
_STYLE_WORDS = re.compile(r"(bold|italic|oblique|regular|roman|book|medium|semibold|black|light|mt|ps|std|pro)", re.I)


@dataclass
class TextLine:
    rect: pymupdf.Rect
    baseline: float
    spans: list[Span]
    invisible: list[pymupdf.Rect] = field(default_factory=list)


@dataclass
class TextBlock:
    page: int
    rect: pymupdf.Rect
    lines: list[TextLine]
    paras: list[Para]
    frame: Frame

    @property
    def text(self) -> str:
        return "\n".join(p.text for p in self.paras)


@dataclass
class ImageRef:
    page: int
    xref: int
    name: str
    rect: pymupdf.Rect
    occurrence: int  # among placements of the same image on the page


class FontResolver:
    """Maps the font names found in a PDF to installed faces, so edited text can use any glyph."""

    def __init__(self, catalog: FontCatalog):
        self.catalog = catalog
        self._by_ps: dict[str, FontFace] = {}
        self._by_key = {_norm(f): f for f in catalog.families}
        self._cache: dict[tuple[str, int], FontFace] = {}

    def _ps_index(self) -> dict[str, FontFace]:
        if not self._by_ps:
            # the curated families are the ones ClearScan writes
            for fam in FontCatalog.system().families:
                if fam not in self.catalog.families:
                    continue
                for b in (False, True):
                    for i in (False, True):
                        if self.catalog.has_style(fam, b, i):
                            face = self.catalog.face(fam, b, i)
                            self._by_ps[metrics(face).ps_name.lower()] = face
        return self._by_ps

    def resolve(self, pdf_name: str, flags: int) -> FontFace:
        key = (pdf_name, flags)
        if key not in self._cache:
            self._cache[key] = self._resolve(pdf_name, flags)
        return self._cache[key]

    def _resolve(self, pdf_name: str, flags: int) -> FontFace:
        name = _SUBSET.sub("", pdf_name)
        if face := self._ps_index().get(name.lower()):
            return face
        low = name.lower()
        bold = bool(flags & 16) or any(w in low for w in ("bold", "black", "heavy", "semibold", "demi"))
        italic = bool(flags & 2) or "italic" in low or "oblique" in low
        base = _norm(re.split(r"[-,]", name)[0])
        family = self._by_key.get(base) or self._by_key.get(_norm(_STYLE_WORDS.sub("", name)))
        if family is None:
            family = next((f for k, f in self._by_key.items() if len(k) > 3 and base.startswith(k)), None)
        if family is None:
            preferred = ("Courier New", "Liberation Mono") if flags & 8 else \
                ("Times New Roman", "Liberation Serif") if flags & 4 else ("Arial", "Liberation Sans")
            family = next((f for f in preferred if f in self.catalog.families), self.catalog.families[0])
        return self.catalog.face(family, bold, italic)


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _rgb(c: int) -> tuple[int, int, int]:
    return (c >> 16) & 255, (c >> 8) & 255, c & 255


def _word_width(word: str, face: FontFace, size: float) -> float:
    m = metrics(face)
    return sum(m.advances[m.gid(ch)] for ch in word) / m.upem * size


def _columns(lines: list[dict]) -> list[list[dict]]:
    """Splits a MuPDF block whose lines sit side by side (table cells) into vertical stacks."""
    groups: list[list[dict]] = []
    for ln in sorted(lines, key=lambda ln: (ln["bbox"][1], ln["bbox"][0])):
        x0, _, x1, _ = ln["bbox"]
        for g in groups:
            gx0, gx1 = min(l["bbox"][0] for l in g), max(l["bbox"][2] for l in g)
            if min(x1, gx1) - max(x0, gx0) > 0 and not any(_same_row(ln, o) for o in g):
                g.append(ln)
                break
        else:
            groups.append([ln])
    return groups


def _same_row(a: dict, b: dict) -> bool:
    ay0, ay1, by0, by1 = a["bbox"][1], a["bbox"][3], b["bbox"][1], b["bbox"][3]
    return min(ay1, by1) - max(ay0, by0) > 0.5 * min(ay1 - ay0, by1 - by0)


def _merge_spans(spans: list[Span]) -> list[Span]:
    out: list[Span] = []
    for s in spans:
        if out and s.text.startswith(" ") and not out[-1].text.endswith(" "):
            # a space belongs to the word before it, as in word processors
            p = out[-1]
            out[-1] = Span(p.text + " ", p.face, p.size, p.color)
            s = Span(s.text[1:], s.face, s.size, s.color)
        if out and out[-1].same_style(s):
            out[-1] = Span(out[-1].text + s.text, s.face, s.size, s.color)
        elif s.text:
            out.append(s)
    return out


def _alignment(lines: list[TextLine], tol: float) -> str:
    if len(lines) < 2:
        return "left"
    lefts = [ln.rect.x0 for ln in lines]
    rights = [ln.rect.x1 for ln in lines]
    left = max(lefts[1:]) - min(lefts[1:]) < tol if len(lines) > 2 else abs(lefts[0] - lefts[1]) < tol
    full = max(rights[:-1]) - min(rights[:-1]) < tol and max(rights) - rights[-1] > -tol
    centers = [(a + b) / 2 for a, b in zip(lefts, rights)]
    if left and full and len(lines) > 2:
        return "justify"
    if left:
        return "left"
    if max(centers) - min(centers) < tol:
        return "center"
    if max(rights) - min(rights) < tol:
        return "right"
    return "left"


def _build_block(pno: int, lines: list[TextLine]) -> TextBlock:
    sizes = [s.size for ln in lines for s in ln.spans]
    size = statistics.median(sizes) if sizes else 11.0
    x0 = min(ln.rect.x0 for ln in lines)
    x1 = max(ln.rect.x1 for ln in lines)
    pitches = [b.baseline - a.baseline for a, b in zip(lines, lines[1:])]
    pitch = statistics.median(pitches) if pitches else size * 1.2
    # a paragraph ends where the next line's first word would have fitted: a hard break
    breaks = [False]
    for a, b in zip(lines, lines[1:]):
        first = b.spans[0]
        word = first.text.split()[0] if first.text.split() else ""
        room = x1 - a.rect.x1
        fits = word and _word_width(" " + word, first.face, first.size) < room - 0.5
        gap = b.baseline - a.baseline > 1.4 * pitch
        indent = b.rect.x0 - x0 > 1.0 * size and a.rect.x0 - x0 < 0.5 * size
        breaks.append(bool(fits or gap or indent))
    groups: list[list[TextLine]] = []
    for ln, br in zip(lines, breaks):
        if br or not groups:
            groups.append([])
        groups[-1].append(ln)
    normal = [b.baseline - a.baseline for g in groups for a, b in zip(g, g[1:])]
    line_pitch = statistics.median(normal) if normal else pitch
    para_gaps = [groups[i + 1][0].baseline - groups[i][-1].baseline - line_pitch for i in range(len(groups) - 1)]
    align = _alignment(lines, max(1.0, 0.5 * size))
    paras = []
    for g in groups:
        spans: list[Span] = []
        for i, ln in enumerate(g):
            line_spans = [Span(s.text, s.face, s.size, s.color) for s in ln.spans]
            if i and spans:
                if spans[-1].text.endswith("-") and line_spans[0].text[:1].islower():
                    pass  # hyphenated word continues
                elif not spans[-1].text.endswith(" "):
                    spans[-1] = Span(spans[-1].text + " ", spans[-1].face, spans[-1].size, spans[-1].color)
            spans += line_spans
        if spans:
            last = spans[-1]
            spans[-1] = Span(last.text.rstrip(), last.face, last.size, last.color)
        indent = g[0].rect.x0 - x0 if g[0].rect.x0 - x0 > 0.5 else 0.0
        paras.append(Para(_merge_spans(spans), align if len(g) > 1 or align != "justify" else "left", indent))
    frame = Frame(x0=x0, width=x1 - x0 + 0.5, first_baseline=lines[0].baseline,
                  leading=line_pitch / size if len(normal) else 1.2,
                  para_gap=max(0.0, statistics.median(para_gaps)) if para_gaps else 0.0)
    rect = pymupdf.Rect(lines[0].rect)
    for ln in lines[1:]:
        rect |= ln.rect
    return TextBlock(pno, rect, lines, paras, frame)


class EditableDocument:
    def __init__(self, source: str | Path | bytes, name: str | None = None):
        if isinstance(source, (bytes, bytearray)):
            self.doc = pymupdf.open("pdf", source)
            self.path = None
        else:
            self.doc = pymupdf.open(source)
            self.path = Path(source)
        if not self.doc.is_pdf:
            raise ValueError("not a PDF")
        self.name = name or (self.path.name if self.path else "untitled.pdf")
        self.catalog = FontCatalog.installed()
        self.fonts = FontResolver(self.catalog)
        self._undo: list[_Step] = []
        self._redo: list[_Step] = []
        self._blocks: dict[int, list[TextBlock]] = {}
        self._images: dict[int, list[ImageRef]] = {}
        self.modified = False

    # --- reading -------------------------------------------------------------------------

    @property
    def page_count(self) -> int:
        return len(self.doc)

    def page_rect(self, pno: int) -> pymupdf.Rect:
        return self.doc[pno].rect

    def blocks(self, pno: int) -> list[TextBlock]:
        if pno not in self._blocks:
            self._blocks[pno] = self._extract(pno)
        return self._blocks[pno]

    def images(self, pno: int) -> list[ImageRef]:
        if pno not in self._images:
            page = self.doc[pno]
            names = {it[0]: it[7] for it in page.get_images(full=True) if it[9] == 0}
            seen: dict[int, int] = {}
            out = []
            for info in page.get_image_info(xrefs=True):
                xref = info.get("xref", 0)
                if xref not in names:
                    continue  # inline images and images inside forms can't be moved individually
                n = seen.get(xref, 0)
                seen[xref] = n + 1
                out.append(ImageRef(pno, xref, names[xref], pymupdf.Rect(info["bbox"]), n))
            self._images[pno] = out
        return self._images[pno]

    def _extract(self, pno: int) -> list[TextBlock]:
        page = self.doc[pno]
        out = []
        for b in page.get_text("dict", flags=pymupdf.TEXT_PRESERVE_WHITESPACE | pymupdf.TEXT_MEDIABOX_CLIP)["blocks"]:
            if b["type"] != 0:
                continue
            raw = [ln for ln in b["lines"] if "".join(s["text"] for s in ln["spans"]).strip()
                   and abs(ln["dir"][1]) < 1e-3 and ln["dir"][0] > 0]
            for col in _columns(raw):
                lines = []
                for ln in col:
                    spans, hidden = [], []
                    prev_x1 = None
                    for s in ln["spans"]:
                        # words placed one by one often carry no space character: the gap is the space
                        if prev_x1 is not None and spans and s["bbox"][0] - prev_x1 > 0.15 * s["size"] \
                                and not spans[-1].text.endswith(" ") and not s["text"].startswith((" ", "\xa0")):
                            p = spans[-1]
                            spans[-1] = Span(p.text + " ", p.face, p.size, p.color)
                        prev_x1 = s["bbox"][2]
                        if s.get("alpha", 255) == 0 or not s.get("char_flags", 16) & 48:  # neither filled nor stroked
                            hidden.append(pymupdf.Rect(s["bbox"]))
                        spans.append(Span(s["text"].replace("\xa0", " "), self.fonts.resolve(s["font"], s["flags"]),
                                          round(s["size"], 2), _rgb(s["color"])))
                    spans = _merge_spans(spans)
                    if len(hidden) == len(ln["spans"]):
                        continue  # OCR layer: nothing visible to edit
                    lines.append(TextLine(pymupdf.Rect(ln["bbox"]), ln["spans"][0]["origin"][1], spans, hidden))
                if lines:
                    out.append(_build_block(pno, lines))
        return out

    # --- rendering -----------------------------------------------------------------------

    def render(self, pno: int, zoom: float, hide: TextBlock | None = None) -> pymupdf.Pixmap:
        if hide is None:
            return self.doc[pno].get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
        tmp = pymupdf.open()
        tmp.insert_pdf(self.doc, from_page=pno, to_page=pno)
        _erase_lines(tmp[0], hide.lines)
        return tmp[0].get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)

    # --- editing -------------------------------------------------------------------------

    def replace_block(self, block: TextBlock, paras: list[Para], frame: Frame | None = None) -> None:
        """Rewrites a paragraph block; empty text deletes it."""
        frame = frame or block.frame
        with self._op("edit text", block.page):
            page = self.doc[block.page]
            for img in self.images(block.page):
                if any(_covers(r, img.rect) for ln in block.lines for r in ln.invisible):
                    self._patch_do(img, None)  # the bitmap of an OCR "suspect" word
            page = self.doc[block.page]
            _erase_lines(page, block.lines)
            if any(p.text.strip() for p in paras):
                typeset(self.doc, page, paras, frame, self.catalog)

    def add_text(self, pno: int, paras: list[Para], frame: Frame) -> None:
        if not any(p.text.strip() for p in paras):
            return
        with self._op("add text", pno):
            typeset(self.doc, self.doc[pno], paras, frame, self.catalog)

    def move_image(self, img: ImageRef, rect: pymupdf.Rect) -> None:
        with self._op("move image", img.page):
            self._patch_do(img, rect)

    def delete_image(self, img: ImageRef) -> None:
        with self._op("delete image", img.page):
            self._patch_do(img, None)

    def _patch_do(self, img: ImageRef, rect: pymupdf.Rect | None) -> None:
        """Rewrites one placement of an image on its page only (other pages may share it)."""
        page = self.doc[img.page]
        page.clean_contents()
        xref = page.get_contents()[0]
        data = self.doc.xref_stream(xref)
        hits = list(re.finditer(rb"/" + re.escape(img.name.encode()) + rb"\s+Do\b", data))
        if img.occurrence >= len(hits):
            raise ValueError("image is not drawn directly by the page")
        hit = hits[img.occurrence]
        if rect is None:
            new = b""
        else:
            info = [i for i in page.get_image_info(xrefs=True) if i.get("xref") == img.xref][img.occurrence]
            m_img = pymupdf.Matrix(info["transform"])
            old = img.rect
            r = pymupdf.Matrix(rect.width / old.width, 0, 0, rect.height / old.height,
                               rect.x0 - old.x0 * rect.width / old.width, rect.y0 - old.y0 * rect.height / old.height)
            flip = pymupdf.Matrix(1, 0, 0, -1, 0, 1)  # MuPDF's image transform has a top-down unit square
            m = flip * m_img * r * ~m_img * flip  # applied in the image's own space, right before the Do
            new = (f"q {m.a:g} {m.b:g} {m.c:g} {m.d:g} {m.e:g} {m.f:g} cm ".encode() + hit.group(0) + b" Q")
        self.doc.update_stream(xref, data[:hit.start()] + new + data[hit.end():])

    @contextlib.contextmanager
    def _op(self, name: str, pno: int):
        before = _snapshot(self.doc, pno)
        try:
            yield
        except BaseException:
            _restore(self.doc, before)
            self.invalidate(pno)
            raise
        self._undo.append(_Step(name, pno, before, _snapshot(self.doc, pno)))
        self._redo.clear()
        self.modified = True
        self.invalidate(pno)

    def invalidate(self, pno: int | None = None) -> None:
        if pno is None:
            self._blocks.clear()
            self._images.clear()
        else:
            self._blocks.pop(pno, None)
            self._images.pop(pno, None)

    # --- history -------------------------------------------------------------------------

    def can_undo(self) -> bool:
        return bool(self._undo)

    def can_redo(self) -> bool:
        return bool(self._redo)

    def undo(self) -> int | None:
        """Returns the page that changed."""
        if not self._undo:
            return None
        step = self._undo.pop()
        _restore(self.doc, step.before)
        self._redo.append(step)
        self.modified = True
        self.invalidate(step.page)
        return step.page

    def redo(self) -> int | None:
        if not self._redo:
            return None
        step = self._redo.pop()
        _restore(self.doc, step.after)
        self._undo.append(step)
        self.modified = True
        self.invalidate(step.page)
        return step.page

    # --- saving --------------------------------------------------------------------------

    def save(self, path: str | Path | None = None) -> Path:
        path = Path(path or self.path)
        fd, tmp = tempfile.mkstemp(prefix=".pdfedit-", suffix=".pdf", dir=path.parent)
        os.close(fd)
        try:
            self.doc.save(tmp, garbage=3, deflate=True, use_objstms=1)
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
        self.path = path
        self.name = path.name
        self.modified = False
        return path


@dataclass
class _Step:
    name: str
    page: int
    before: dict
    after: dict


_REF = re.compile(r"(\d+) 0 R")


def _snapshot(doc: pymupdf.Document, pno: int) -> dict[int, tuple[str, bytes | None]]:
    """The page's own mutable objects: its dictionary, content streams, resources and annotations.

    Edits only ever change these or add new objects, so restoring them restores the page
    (objects added later become unreferenced and are dropped at save).
    """
    page_xref = doc[pno].xref
    objs: dict[int, tuple[str, bytes | None]] = {}

    def take(xref: int) -> None:
        if xref not in objs:
            objs[xref] = (doc.xref_object(xref, compressed=True),
                          doc.xref_stream(xref) if doc.xref_is_stream(xref) else None)

    take(page_xref)
    for key in ("Contents", "Annots"):
        kind, val = doc.xref_get_key(page_xref, key)
        if kind in ("xref", "array"):
            for ref in _REF.findall(val):
                take(int(ref))
    res_xref, prefix = resources_dict(doc, page_xref)
    take(res_xref)
    for key in ("Font", "XObject"):
        kind, val = doc.xref_get_key(res_xref, prefix + key)
        if kind == "xref":
            take(int(val.split()[0]))
    return objs


def resources_dict(doc: pymupdf.Document, page_xref: int) -> tuple[int, str]:
    """(object holding the page's resources, key prefix inside it)."""
    kind, val = doc.xref_get_key(page_xref, "Resources")
    return (int(val.split()[0]), "") if kind == "xref" else (page_xref, "Resources/")


def _restore(doc: pymupdf.Document, snap: dict[int, tuple[str, bytes | None]]) -> None:
    for xref, (src, data) in snap.items():
        doc.update_object(xref, src)
        if data is not None:
            doc.update_stream(xref, data, compress=True)


def _covers(area: pymupdf.Rect, img: pymupdf.Rect) -> bool:
    inter = pymupdf.Rect(area) + (-2, -2, 2, 2)
    inter &= img
    return not img.is_empty and inter.get_area() >= 0.8 * img.get_area()


def _erase_lines(page: pymupdf.Page, lines: list[TextLine]) -> None:
    """Removes exactly these lines' text: a thin band through each line's middle only meets
    its own glyphs, never the neighbours' ascenders and descenders."""
    for ln in lines:
        r = pymupdf.Rect(ln.rect)
        h = r.height
        page.add_redact_annot(pymupdf.Rect(r.x0 + 0.3, r.y0 + 0.35 * h, r.x1 - 0.3, r.y1 - 0.35 * h))
    page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE, graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
                          text=pymupdf.PDF_REDACT_TEXT_REMOVE)
