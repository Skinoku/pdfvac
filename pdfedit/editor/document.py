"""Editable view of a PDF: text blocks and images that can be changed, with undo."""
from __future__ import annotations

import contextlib
import io
import re
import statistics
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable

import pymupdf
from PIL import Image, ImageOps

from ..areas import pdf_to_view
from ..arrange import PageRef, apply, replace_file
from ..content import Glyph, erased_others, glyphs_at, moved, page_glyphs, placements, set_contents
from ..fonts import FontCatalog, FontFace, metrics
from ..recreate import PREFIX, load_face
from ..retouch import Fragment, Region, erase, lift, mark_at, place
from ..structure import TEXT_BOX
from ..writer import FontSet, erase_text, resources_dict
from .typeset import BREAK, Frame, Para, Span, flatten, typeset

_SUBSET = re.compile(r"^[A-Z]{6}\+")
_STYLE_WORDS = re.compile(r"(bold|italic|oblique|regular|roman|book|medium|semibold|black|light|mt|ps|std|pro)", re.I)


@dataclass
class TextLine:
    rect: pymupdf.Rect
    baseline: float
    spans: list[Span]
    stretch: float = 1.0
    starts: list[float] = field(default_factory=list)  # x of every word but the first
    origins: list[tuple[float, float]] = field(default_factory=list)  # of every character


@dataclass
class TextBlock:
    page: int
    rect: pymupdf.Rect
    lines: list[TextLine]
    paras: list[Para]
    frame: Frame

    @property
    def text(self) -> str:
        return "\n".join(flatten(p.text) for p in self.paras)


@dataclass
class CopiedBox:
    paras: list[Para]
    frame: Frame  # upright when the text is horizontal on the page as displayed
    rect: pymupdf.Rect


@dataclass
class ImageRef:
    page: int
    xref: int
    names: tuple[str, ...]  # each insertion of an image gets its own resource name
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
            # the matching catalog comes first: its families are the ones ClearScan writes
            for face in [*FontCatalog.system().faces, *self.catalog.faces]:
                self._by_ps.setdefault(face.postscript_name.lower(), face)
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


_PARA_TAGS = {"P", "H", "H1", "H2", "H3", "H4", "H5", "H6", "LI", "Lbl", "LBody", "TD", "TH",
              "Caption", "Title", "BlockQuote", "Note"}


def _editable(ln: dict) -> bool:
    return any(c["c"].strip() for s in ln["spans"] for c in s["chars"]) \
        and abs(ln["dir"][1]) < 1e-3 and ln["dir"][0] > 0


def _text_groups(blocks: list[dict]):
    """Yields (text blocks, the tag of the paragraph they form or None)."""
    for b in blocks:
        if b["type"] == 0:
            yield [b], None
        elif b["type"] == 2:
            if b.get("std") in _PARA_TAGS:
                inner = list(_text_blocks(b["blocks"]))
                if inner:
                    yield inner, b.get("raw") or b["std"]
            else:
                yield from _text_groups(b["blocks"])


def _text_blocks(blocks: list[dict]):
    for b in blocks:
        if b["type"] == 0:
            yield b
        elif b["type"] == 2:
            yield from _text_blocks(b["blocks"])


def _rows(lines: list[dict], whole: bool = False) -> list[dict] | None:
    """A tagged paragraph's lines, with the pieces MuPDF split at wide (justified) gaps joined again.

    None when a row has a gap no paragraph has (form fields, table cells): those stay apart, unless `whole`."""
    rows: list[list[dict]] = []
    for ln in sorted(lines, key=lambda ln: (ln["spans"][0]["origin"][1], ln["bbox"][0])):
        size = ln["spans"][0]["size"]
        if rows and abs(ln["spans"][0]["origin"][1] - rows[-1][0]["spans"][0]["origin"][1]) < 0.25 * size:
            rows[-1].append(ln)
        else:
            rows.append([ln])
    out = []
    for row in rows:
        row.sort(key=lambda ln: ln["bbox"][0])
        for a, b in zip(row, row[1:]):
            gap = b["bbox"][0] - a["bbox"][2]
            if not whole and (gap < -1 or gap > 2.5 * b["spans"][0]["size"]):
                return None
        bbox = pymupdf.Rect(row[0]["bbox"])
        for ln in row[1:]:
            bbox |= ln["bbox"]
        out.append({"bbox": tuple(bbox), "dir": row[0]["dir"], "spans": [s for ln in row for s in ln["spans"]]})
    return out


def _size(span: dict) -> float:
    """The font size: MuPDF reports sqrt(|det|) of the text matrix, which Tz shrinks or grows."""
    em = _em(span)
    return span.get("height", span["bbox"][3] - span["bbox"][1]) / em if em > 0 else span["size"]


def _em(span: dict) -> float:
    return span["ascender"] - span["descender"]


def _spans(blocks: list[dict]):
    """Yields (span, whether its line is horizontal)."""
    for b in blocks:
        if b["type"] == 2:
            yield from _spans(b["blocks"])
        for ln in b.get("lines", ()):
            for s in ln["spans"]:
                yield s, abs(ln["dir"][0]) > abs(ln["dir"][1])


def _true_heights(tp: pymupdf.TextPage, content: list[dict]) -> None:
    """PyMuPDF stretches the boxes of fonts less than 1 em tall to a full em: notes the real height of their spans."""
    short = [s for s, _ in _spans(content) if _em(s) < 1]
    if not short:
        return
    before = pymupdf.TOOLS.unset_quad_corrections()
    pymupdf.TOOLS.unset_quad_corrections(True)
    try:
        raw = tp.extractRAWDICT()["blocks"]
    finally:
        pymupdf.TOOLS.unset_quad_corrections(before)
    heights = {}
    for s, horizontal in _spans(raw):
        x0, y0, x1, y1 = s["bbox"]
        heights[s["font"], s["chars"][0]["origin"]] = y1 - y0 if horizontal else x1 - x0
    for s in short:
        if h := heights.get((s["font"], s["chars"][0]["origin"])):
            s["height"] = h


def _stretch(spans: list[dict], styled: list[Span]) -> float:
    """How much wider the line is set than its font's advances (Tz, or a narrower stand-in font)."""
    measured = natural = 0.0
    for s, sp in zip(spans, styled):
        m = metrics(sp.face)
        for a, b in zip(s["chars"], s["chars"][1:]):
            gid = m.gid(a["c"])
            if a["c"].isspace() or b["c"].isspace() or not gid or not m.advances[gid]:
                continue
            measured += b["origin"][0] - a["origin"][0]
            natural += m.advances[gid] / m.upem * sp.size
    if natural < 2 * styled[0].size:
        return 1.0
    r = measured / natural
    return r if 0.75 <= r <= 1.3 and abs(r - 1) >= 0.01 else 1.0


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


def _same_size(lines: list[TextLine]) -> list[list[TextLine]]:
    """Cuts where the text size changes: a title and the text beside it share neither margins nor leading."""
    out: list[list[TextLine]] = []
    last = 0.0
    for ln in lines:
        size = max(ln.spans, key=lambda s: len(s.text)).size
        if not out or max(size, last) > 1.2 * min(size, last):
            out.append([])
        out[-1].append(ln)
        last = size
    return out


def _cells(stacks: list[list[TextLine]], boxes: list[list[TextLine]]) -> list[list[TextLine]]:
    """Cuts the columns of a table into cells: narrow lines, far apart, with other text on their rows.

    `boxes` only count as such text."""
    rows = sorted(ln.baseline for lines in stacks + boxes for ln in lines)

    def beside(ln: TextLine) -> bool:
        near = 0.35 * ln.spans[0].size
        return bisect_right(rows, ln.baseline + near) - bisect_left(rows, ln.baseline - near) > 1

    out = []
    for lines in stacks:
        cut = [0]
        for i, (a, b) in enumerate(zip(lines, lines[1:]), 1):
            size = max(a.spans[0].size, b.spans[0].size)
            if b.baseline - a.baseline > 1.45 * size and max(a.rect.width, b.rect.width) < 15 * size \
                    and (beside(a) or beside(b)):
                cut.append(i)
        out += [lines[i:j] for i, j in zip(cut, [*cut[1:], len(lines)]) if i < j]
    return out


def _same_row(a: dict, b: dict) -> bool:
    ay0, ay1, by0, by1 = a["bbox"][1], a["bbox"][3], b["bbox"][1], b["bbox"][3]
    return min(ay1, by1) - max(ay0, by0) > 0.5 * min(ay1 - ay0, by1 - by0)


def _merge_spans(spans: list[Span]) -> list[Span]:
    out: list[Span] = []
    for s in spans:
        if out and s.text.startswith(" ") and not out[-1].text.endswith(" "):
            # a space belongs to the word before it, as in word processors
            out[-1] = replace(out[-1], text=out[-1].text + " ")
            s = replace(s, text=s.text[1:])
        if out and out[-1].same_style(s):
            out[-1] = replace(out[-1], text=out[-1].text + s.text)
        elif s.text:
            out.append(s)
    return out


def _alignment(lines: list[TextLine], tol: float) -> str:
    if len(lines) < 2:
        return "left"
    lefts = [ln.rect.x0 for ln in lines]
    rights = [ln.rect.x1 for ln in lines]
    left = _aligned(lefts[1:], tol) if len(lines) > 2 else abs(lefts[0] - lefts[1]) < tol
    full = max(rights[:-1]) - min(rights[:-1]) < tol and max(rights) - rights[-1] > -tol
    centers = [(a + b) / 2 for a, b in zip(lefts, rights)]
    if max(centers) - min(centers) < 0.4 * tol and max(lefts) - min(lefts) > tol:
        return "center"
    if left and full and len(lines) > 2:
        return "justify"
    if left:
        return "left"
    if max(centers) - min(centers) < tol:
        return "center"
    if max(rights) - min(rights) < tol:
        return "right"
    return "left"


def _aligned(edges: list[float], tol: float) -> bool:
    """Left edges line up, but one stray line in four (a speck OCR read as a dot) is forgiven."""
    med = statistics.median(edges)
    return sum(abs(e - med) >= tol for e in edges) <= len(edges) // 4


def _fit_gaps(spans: list[Span], starts: list[float], left: float, fonts: FontSet) -> tuple[list[Span], float]:
    """Gives every gap the word spacing that puts the next word where the PDF had it.

    Returns the spans and where the line ends."""
    pieces = [(s, tok) for s in spans for tok in re.findall(r"\s+|\S+", s.text)]
    if sum(tok.isspace() for _, tok in pieces) != len(starts):
        return spans, left
    out: list[Span] = []
    word: list[tuple[Span, str]] = []
    x, gap, ws = left, 0, 0.0
    for s, tok in pieces:
        sh = fonts.shape(s.face, " " if tok.isspace() else tok)
        w = sum(sh.advances) / metrics(s.face).upem * s.size * s.stretch
        if not tok.isspace():
            word.append((s, tok))
            x += w
            continue
        ws = max(starts[gap] - x - w, -0.9 * w)  # never let words overlap
        ws = round(ws, 3) if abs(ws) >= 0.05 else 0.0
        out += [replace(ws_s, text=t, word_spacing=ws) for ws_s, t in word] + [replace(s, text=" ", word_spacing=ws)]
        word, x, gap = [], x + w + ws, gap + 1
    out += [replace(s, text=t, word_spacing=ws) for s, t in word]  # no space: same as the gap before, so runs merge
    return _merge_spans(out), x


def _wrapped(lines: list[TextLine], size: float, align: str) -> list[list[TextLine]]:
    """Cuts after the lines that don't look like wrapped text: labels or addresses stacked in a narrow box."""
    # two lines alone say little: only a long first one is surely wrapped
    least = 25 * size if len(lines) < 3 else 0.0 if align == "justify" else 15 * size
    texts = ["".join(s.text for s in ln.spans).strip() for ln in lines]
    out, start = [lines[:1]], texts[0]
    for a, b, before, text in zip(lines, lines[1:], texts, texts[1:]):
        # "tel. ... / fax ..." are lowercase too, but so is their first line
        sentence = text[:1].islower() and (before.endswith("-") or not start[:1].islower() and before[-1:] != ":")
        if a.rect.width >= least or sentence:
            out[-1].append(b)
        else:
            out.append([b])
            start = text
    return out


def _build_block(pno: int, lines: list[TextLine], fonts: FontSet) -> TextBlock:
    sizes = [s.size for ln in lines for s in ln.spans]
    size = statistics.median(sizes) if sizes else 11.0
    lefts = sorted(ln.rect.x0 for ln in lines)
    x0 = lefts[0]
    align = _alignment(lines, max(1.0, 0.5 * size))
    from_left = align in ("left", "justify")
    if from_left and len(lines) >= 4 and lefts[len(lefts) // 4] - x0 >= 0.5 * size:
        x0 = lefts[len(lefts) // 4]  # a stray mark OCR put in the margin
    x1 = max(ln.rect.x1 for ln in lines)
    pitches = [b.baseline - a.baseline for a, b in zip(lines, lines[1:])]
    pitch = statistics.median(pitches) if pitches else size * 1.2
    # a paragraph ends where the next line's first word would have fitted: a hard break
    breaks = [False]
    for a, b in zip(lines, lines[1:]):
        first = b.spans[0]
        word = first.text.split()[0] if first.text.split() else ""
        room = x1 - a.rect.x1
        fits = word and _word_width(" " + word, first.face, first.size) * b.stretch < room - 0.5
        gap = b.baseline - a.baseline > 1.4 * pitch
        indent = b.rect.x0 - x0 > 1.0 * size and a.rect.x0 - x0 < 0.5 * size
        breaks.append(bool(fits or gap or indent))
    groups: list[list[TextLine]] = []
    for ln, br in zip(lines, breaks):
        if br or not groups:
            groups.append([])
        groups[-1].append(ln)

    def leadings(rows: list[TextLine]) -> list[float]:
        """Relative to each line's own size, as layout() applies them."""
        return [(b.baseline - a.baseline) / max(s.size for s in b.spans) for a, b in zip(rows, rows[1:])]

    normal = [r for g in groups for r in leadings(g)]
    leading = statistics.median(normal or leadings(lines) or [1.2])
    if not normal and leading > 1.6:
        leading = 1.2
    parts: list[tuple[list[TextLine], str]] = []
    for g in groups:
        g_align = _alignment(g, max(1.0, 0.5 * size)) if len(g) > 2 and from_left else align
        parts += [(part, g_align) for part in _wrapped(g, size, g_align)]
    paras = []
    right = x1
    laid = lines[0].baseline
    for g, g_align in parts:
        heights = [leading * max(s.size for s in ln.spans) for ln in g]
        gap = max(0.0, g[0].baseline - laid - heights[0]) if paras else 0.0
        laid += sum(heights) + gap if paras else sum(heights[1:])
        # on centred and right-aligned text the distance from the left edge is no indent
        indent = g[0].rect.x0 - x0 if g[0].rect.x0 - x0 > 0.5 and g_align in ("left", "justify") else 0.0
        spans: list[Span] = []
        for i, ln in enumerate(g):
            line_spans = [replace(s, stretch=round(ln.stretch, 2)) for s in ln.spans]
            line_spans[-1] = replace(line_spans[-1], text=line_spans[-1].text.rstrip())
            if line_spans[0].text.startswith(" "):
                line_spans[0] = replace(line_spans[0], text=line_spans[0].text.lstrip())
            # until edited, each line keeps its break and every word its place (a scan's gaps are uneven)
            line_spans, end = _fit_gaps(line_spans, ln.starts,
                                        x0 + (indent if i == 0 else 0.0) if from_left else ln.rect.x0, fonts)
            # wide enough for every line as it is set
            right = max(right, end if from_left else x0 + end - ln.rect.x0)
            if i:
                spans[-1] = replace(spans[-1], text=spans[-1].text + BREAK)
            spans += line_spans
        paras.append(Para(_merge_spans(spans), g_align if len(g) > 1 or g_align != "justify" else "left",
                          indent, gap))
    width = right - x0 + 0.5
    if align == "center":
        x0 = statistics.median((ln.rect.x0 + ln.rect.x1) / 2 for ln in lines) - width / 2
    elif align == "right":
        x0 = statistics.median(ln.rect.x1 for ln in lines) - width
    frame = Frame(x0=x0, width=width, first_baseline=lines[0].baseline, leading=leading)
    rect = pymupdf.Rect(lines[0].rect)
    for ln in lines[1:]:
        rect |= ln.rect
    return TextBlock(pno, rect, lines, paras, frame)


def _recreated_faces(doc: pymupdf.Document) -> list[FontFace]:
    """The fonts ClearScan rebuilt from the scan: only the PDF has them."""
    faces = []
    for xref in range(1, doc.xref_length()):
        if doc.xref_get_key(xref, "BaseFont")[1].startswith(f"/{PREFIX}-") \
                and doc.xref_get_key(xref, "Subtype")[1] == "/Type0":
            data = doc.extract_font(xref)[3]
            if data:
                faces.append(load_face(data))
    return faces


ALL_PAGES = -1  # returned by undo and redo when the pages themselves changed


class EditableDocument:
    def __init__(self, source: str | Path | bytes, name: str | None = None):
        if isinstance(source, (bytes, bytearray)):
            self.doc = pymupdf.open("pdf", source)
            self.path = None
        else:
            self.doc = pymupdf.open(source)
            self.path = Path(source)
        if self.doc.needs_pass:
            raise ValueError("password protected")
        if not self.doc.is_pdf:
            raise ValueError("not a PDF")
        self.name = name or (self.path.name if self.path else "untitled.pdf")
        self._load_fonts()
        self._undo: list[_Step] = []
        self._redo: list[_Step] = []
        self._blocks: dict[int, list[TextBlock]] = {}
        self._images: dict[int, list[ImageRef]] = {}
        self.modified = False
        self.clipboard: Fragment | None = None
        self.copied_box: CopiedBox | None = None

    def _load_fonts(self) -> None:
        self.recreated = _recreated_faces(self.doc)
        self.catalog = FontCatalog.installed().with_faces(self.recreated)
        self.fonts = FontResolver(self.catalog)
        self._measure = FontSet(self.catalog)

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
            names: dict[int, tuple[str, ...]] = {}
            for it in page.get_images(full=True):
                if it[9] == 0:
                    names[it[0]] = (*names.get(it[0], ()), it[7])
            infos = page.get_image_info(xrefs=True)
            number: dict[int, int] = {}  # inline images and images inside forms can't be moved individually
            for xref in {i["xref"] for i in infos if i.get("xref", 0) in names}:
                own = _drawn_by_page(page, names[xref], [i for i in infos if i.get("xref") == xref])
                number |= {id(i): n for n, i in enumerate(own) if i}
            self._images[pno] = [ImageRef(pno, i["xref"], names[i["xref"]], pymupdf.Rect(i["bbox"]), number[id(i)])
                                 for i in infos if id(i) in number]
        return self._images[pno]

    def _extract(self, pno: int) -> list[TextBlock]:
        flags = pymupdf.TEXT_PRESERVE_WHITESPACE | pymupdf.TEXT_MEDIABOX_CLIP | pymupdf.TEXT_COLLECT_STRUCTURE
        page = self.doc[pno]
        tp = page.get_textpage(flags=flags)
        content = tp.extractRAWDICT()["blocks"]
        _true_heights(tp, content)
        out = self._text_blocks(pno, content)
        if page.rotation:
            shown = self._text_blocks(pno, _turned(content, upright_transform(page)))
            for b in shown:
                b.frame.upright = True
            out += shown
        return out

    def _text_blocks(self, pno: int, content: list[dict]) -> list[TextBlock]:
        stacks, boxes = [], []
        for group, tag in _text_groups(content):
            raw = [[ln for ln in b["lines"] if _editable(ln)] for b in group]
            rows = _rows([ln for r in raw for ln in r], tag == TEXT_BOX) if tag else None
            if rows and tag == TEXT_BOX:
                boxes.append([ln for ln in map(self._line, rows) if ln])
                continue
            for col in [rows] if rows else [c for r in raw for c in _columns(r)]:
                stacks += _same_size([ln for ln in map(self._line, col) if ln])
        return [_build_block(pno, lines, self._measure) for lines in _cells(stacks, boxes) + boxes if lines]

    def _line(self, ln: dict) -> TextLine | None:
        # invisible text sits on words kept as scanned images (ClearScan's handwriting, an OCR layer):
        # it is not editable, so the image stays when the text around it changes
        visible = [s for s in ln["spans"] if s.get("alpha", 255) and s.get("char_flags", 16) & 48]
        if not visible:
            return None
        spans, starts = [], []
        prev_x1 = None
        seen_word = gap = False
        for s in visible:
            text = "".join(c["c"] for c in s["chars"]).replace("\xa0", " ")
            # words placed one by one often carry no space character: the gap is the space
            if prev_x1 is not None and spans and s["bbox"][0] - prev_x1 > 0.15 * s["size"] \
                    and not spans[-1].text.endswith(" ") and not text.startswith(" "):
                spans[-1] = replace(spans[-1], text=spans[-1].text + " ")
                gap = True
            prev_x1 = s["bbox"][2]
            for c in s["chars"]:
                if c["c"].isspace():
                    gap = True
                    continue
                if gap and seen_word:
                    starts.append(c["origin"][0])
                gap, seen_word = False, True
            spans.append(Span(text, self.fonts.resolve(s["font"], s["flags"]), round(_size(s), 2), _rgb(s["color"])))
        if not "".join(sp.text for sp in spans).strip():
            return None
        rect = pymupdf.Rect(visible[0]["bbox"])
        for s in visible[1:]:
            rect |= s["bbox"]
        return TextLine(rect, visible[0]["origin"][1], _merge_spans(spans), _stretch(visible, spans), starts,
                        [c["origin"] for s in visible for c in s["chars"]])

    # --- rendering -----------------------------------------------------------------------

    def render(self, pno: int, zoom: float, hide: TextBlock | None = None) -> pymupdf.Pixmap:
        if hide is None:
            return self.doc[pno].get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
        tmp = pymupdf.open()
        tmp.insert_pdf(self.doc, from_page=pno, to_page=pno)
        _erase_lines(tmp[0], hide)
        return tmp[0].get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)

    # --- editing -------------------------------------------------------------------------

    def replace_block(self, block: TextBlock, paras: list[Para], frame: Frame | None = None) -> None:
        """Rewrites a paragraph block; empty text deletes it."""
        frame = frame or block.frame
        with self._op(block.page):
            page = self.doc[block.page]
            before = page_glyphs(page)
            if not _erase_lines(page, block) and erased_others(before, page_glyphs(page), _own_glyphs(page, block)):
                raise ValueError("on this page the text can't be changed without losing other text over it")
            if any(p.text.strip() for p in paras):
                typeset(self.doc, page, paras, frame, self.catalog)

    def add_text(self, pno: int, paras: list[Para], frame: Frame) -> None:
        if not any(p.text.strip() for p in paras):
            return
        with self._op(pno):
            typeset(self.doc, self.doc[pno], paras, frame, self.catalog)

    def add_image(self, pno: int, path: str | Path, center: pymupdf.Point) -> None:
        """Places an image file, upright, as near to center (in unrotated page space) as the page allows."""
        data, w, h = _load_image(path)
        page = self.doc[pno]
        area = page.rect * page.derotation_matrix
        if page.rotation % 180:
            w, h = h, w
        k = min(1.0, area.width / 2 / w, area.height / 2 / h)
        w, h = w * k, h * k
        x = min(max(center.x - w / 2, area.x0), area.x1 - w)
        y = min(max(center.y - h / 2, area.y0), area.y1 - h)
        # insert_image goes through transformation_matrix, which is off on rotated, cropped pages
        rect = pymupdf.Rect(x, y, x + w, y + h) * ~pdf_to_view(page, 0) * page.transformation_matrix
        with self._op(pno):
            page.insert_image(rect, stream=data, rotate=page.rotation, keep_proportion=False)

    def move_image(self, img: ImageRef, rect: pymupdf.Rect) -> None:
        with self._op(img.page):
            _patch_do(self.doc, img, rect)

    def delete_image(self, img: ImageRef) -> None:
        with self._op(img.page):
            _patch_do(self.doc, img, None)

    # --- retouching: regions are on the page as displayed

    def mark_at(self, pno: int, x: float, y: float) -> Region | None:
        return mark_at(self.doc[pno], x, y)

    def erase_region(self, pno: int, region: Region) -> bool:
        """False, here and below, when the region is empty."""
        with self._op(pno) as op:
            op.done = erase(self.doc[pno], region)
        return op.done

    def lift_region(self, pno: int, region: Region) -> Fragment | None:
        with self._op(pno) as op:
            fragment = lift(self.doc[pno], region)
            op.done = False
        return fragment

    def cut_region(self, pno: int, region: Region) -> Fragment | None:
        with self._op(pno) as op:
            fragment = lift(self.doc[pno], region, remove=True)
            op.done = fragment is not None
        return fragment

    def move_region(self, pno: int, region: Region, dx: float, dy: float) -> bool:
        with self._op(pno) as op:
            fragment = lift(self.doc[pno], region, remove=True)
            op.done = fragment is not None
            if fragment:
                place(self.doc[pno], fragment, dx, dy)
        return op.done

    def place_fragment(self, pno: int, fragment: Fragment, dx: float, dy: float) -> None:
        with self._op(pno):
            place(self.doc[pno], fragment, dx, dy)

    def arrange(self, pages: list[PageRef], sources: list[pymupdf.Document]) -> None:
        """Reorders, rotates, adds and removes pages, as one undoable step."""
        before = self.doc.tobytes()  # keeps the object numbers, so earlier undo steps stay valid
        try:
            apply(self.doc, pages, sources)
        except BaseException:
            self._reopen(before)
            raise
        self._undo.append(_Step(ALL_PAGES, before, None))
        self._redo.clear()
        self.invalidate()
        self._load_fonts()
        self.clipboard = None

    def _reopen(self, data: bytes) -> None:
        self.clipboard = None  # its images may not be in there
        self.doc = pymupdf.open("pdf", data)
        self.invalidate()
        self._load_fonts()

    @contextlib.contextmanager
    def _op(self, pno: int):
        op = _Op()
        before = _snapshot(self.doc, pno)
        try:
            yield op
        except BaseException:
            _restore(self.doc, before)
            self.invalidate(pno)
            raise
        if not op.done:
            _restore(self.doc, before)
            return
        self._undo.append(_Step(pno, before, _snapshot(self.doc, pno)))
        self._redo.clear()
        self.invalidate(pno)

    def invalidate(self, pno: int | None = None) -> None:
        if pno is None:
            self._blocks.clear()
            self._images.clear()
        else:
            self._blocks.pop(pno, None)
            self._images.pop(pno, None)

    # --- history -------------------------------------------------------------------------

    @property
    def modified(self) -> bool:
        return self._saved is not self._last_step()

    @modified.setter
    def modified(self, value: bool) -> None:
        self._saved = _NEVER if value else self._last_step()

    def _last_step(self) -> _Step | None:
        return self._undo[-1] if self._undo else None

    def can_undo(self) -> bool:
        return bool(self._undo)

    def can_redo(self) -> bool:
        return bool(self._redo)

    def undo(self) -> int | None:
        """Returns the page that changed, or ALL_PAGES."""
        if not self._undo:
            return None
        step = self._undo.pop()
        if step.page == ALL_PAGES:
            step.after = self.doc.tobytes()
            self._reopen(step.before)
        else:
            _restore(self.doc, step.before)
            self.invalidate(step.page)
        self._redo.append(step)
        return step.page

    def redo(self) -> int | None:
        if not self._redo:
            return None
        step = self._redo.pop()
        if step.page == ALL_PAGES:
            self._reopen(step.after)
            step.after = None
        else:
            _restore(self.doc, step.after)
            self.invalidate(step.page)
        self._undo.append(step)
        return step.page

    # --- saving --------------------------------------------------------------------------

    def save(self, path: str | Path | None = None) -> Path:
        path = Path(path or self.path)
        # from a copy: garbage collection renumbers the objects the undo steps refer to
        with pymupdf.open("pdf", self.doc.tobytes()) as copy:
            replace_file(path, copy.tobytes(garbage=3, deflate=True, use_objstms=1))
        self.path = path
        self.name = path.name
        self.modified = False
        return path


@dataclass
class _Op:
    done: bool = True  # False: leave the page, and the history, as they were


@dataclass
class _Step:
    page: int
    before: dict | bytes  # page objects, or the whole document for ALL_PAGES
    after: dict | bytes | None


_NEVER = object()  # a saved state that no undo leads back to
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
    for xref in doc[pno].get_contents():  # /Contents may point to an array of them
        take(xref)
    res_xref, prefix = resources_dict(doc, page_xref)
    take(res_xref)
    for key in ("Font", "XObject"):
        kind, val = doc.xref_get_key(res_xref, prefix + key)
        if kind == "xref":
            take(int(val.split()[0]))
    return objs


def _restore(doc: pymupdf.Document, snap: dict[int, tuple[str, bytes | None]]) -> None:
    for xref, (src, data) in snap.items():
        doc.update_object(xref, src)
        if data is not None:
            doc.update_stream(xref, data, compress=True)


def _load_image(path: str | Path) -> tuple[bytes, float, float]:
    """The file's data, turned upright, and its natural size in pt."""
    data = Path(path).read_bytes()
    with Image.open(io.BytesIO(data)) as img:
        dpi = [float(v) if v > 1 else 96.0 for v in img.info.get("dpi", (96, 96))]
        if img.getexif().get(0x0112, 1) != 1:  # PDF viewers ignore the EXIF orientation of photos
            fmt = img.format
            if img.getexif()[0x0112] >= 5:
                dpi.reverse()
            img = ImageOps.exif_transpose(img)
            out = io.BytesIO()
            img.save(out, fmt, **({"quality": 95, "subsampling": 0} if fmt == "JPEG" else {}))
            data = out.getvalue()
        return data, img.width * 72 / dpi[0], img.height * 72 / dpi[1]


def _patch_do(doc: pymupdf.Document, img: ImageRef, rect: pymupdf.Rect | None) -> None:
    """Rewrites one placement of an image on its page only (other pages may share it)."""
    page = doc[img.page]
    data = page.read_contents()
    hits = placements(data, img.names)
    if img.occurrence >= len(hits):
        raise ValueError("image is not drawn directly by the page")
    hit = hits[img.occurrence]
    if rect is None:
        data = data[:hit.start] + data[hit.end:]
    else:
        old = img.rect
        r = pymupdf.Matrix(rect.width / old.width, 0, 0, rect.height / old.height,
                           rect.x0 - old.x0 * rect.width / old.width, rect.y0 - old.y0 * rect.height / old.height)
        view = pdf_to_view(page, 0)
        data = moved(data, hit, view * r * ~view)
    set_contents(page, data)


def _drawn_by_page(page: pymupdf.Page, names: tuple[str, ...], infos: list[dict]) -> list[dict | None]:
    """Of the places where an image is seen, those the page itself draws, in its order; not those inside forms."""
    data = page.read_contents()
    if len(re.findall(rb"/(?:" + b"|".join(re.escape(n.encode()) for n in names) + rb")\s+Do\b", data)) == len(infos):
        return infos
    left, out = list(infos), []
    view = pdf_to_view(page, 0)
    for p in placements(data, names):
        r = pymupdf.Rect(0, 0, 1, 1) * p.ctm * view
        near = min(left, key=lambda i: max(abs(a - b) for a, b in zip(i["bbox"], r)), default=None)
        if near and max(abs(a - b) for a, b in zip(near["bbox"], r)) < 1:
            left.remove(near)
            out.append(near)
        else:
            out.append(None)  # keeps the numbering
    return out


def _turned(item, m: pymupdf.Matrix):
    """Text extracted from a page, with its coordinates transformed."""
    if isinstance(item, list):
        return [_turned(i, m) for i in item]
    if not isinstance(item, dict):
        return item
    out = {k: _turned(v, m) if isinstance(v, list) else v for k, v in item.items()}
    if "bbox" in out:
        out["bbox"] = tuple(pymupdf.Rect(out["bbox"]) * m)
    if "origin" in out:
        out["origin"] = tuple(pymupdf.Point(out["origin"]) * m)
    if "dir" in out:
        out["dir"] = tuple(pymupdf.Point(out["dir"]) * pymupdf.Matrix(m.a, m.b, m.c, m.d, 0, 0))
    return out


def upright_transform(page: pymupdf.Page) -> pymupdf.Matrix:
    """The unrotated space MuPDF reports text in -> the page as displayed."""
    return ~pdf_to_view(page, 0) * pdf_to_view(page)


def _to_page(page: pymupdf.Page, block: TextBlock) -> pymupdf.Matrix:
    return ~upright_transform(page) if block.frame.upright else pymupdf.Matrix(1, 1)


def _own_glyphs(page: pymupdf.Page, block: TextBlock) -> Callable[[Glyph], bool]:
    back = _to_page(page, block)
    own = glyphs_at(pymupdf.Point(o) * back for ln in block.lines for o in ln.origins)
    # invisible text belongs to words kept as images: it stays, even where it overlaps the line
    return lambda g: g.visible and own(g)


def _erase_lines(page: pymupdf.Page, block: TextBlock) -> bool:
    """Removes exactly the block's text: a thin band through each line's middle only meets
    its own glyphs, never the neighbours' ascenders and descenders. False when others may be gone too."""
    back = _to_page(page, block)
    bands = []
    for ln in block.lines:
        r = pymupdf.Rect(ln.rect)
        h = r.height
        bands.append(pymupdf.Rect(r.x0 + 0.3, r.y0 + 0.35 * h, r.x1 - 0.3, r.y1 - 0.35 * h) * back)
    return erase_text(page, _own_glyphs(page, block), bands)
