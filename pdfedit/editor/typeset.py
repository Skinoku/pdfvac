"""Paragraph layout (word wrap, alignment) and writing the result into a page as real text."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import pymupdf

from ..fonts import FontCatalog, FontFace, metrics
from ..writer import FontSet, Shaped, _color, _merge, _new_stream, _num

RGB = tuple[int, int, int]


@dataclass
class Span:
    text: str
    face: FontFace
    size: float  # pt
    color: RGB = (0, 0, 0)

    def same_style(self, other: Span) -> bool:
        return (self.face, self.size, self.color) == (other.face, other.size, other.color)


@dataclass
class Para:
    spans: list[Span]
    align: str = "left"  # left | center | right | justify
    indent: float = 0.0  # first line, pt

    @property
    def text(self) -> str:
        return "".join(s.text for s in self.spans)


@dataclass
class Frame:
    x0: float
    width: float
    first_baseline: float
    leading: float = 1.2  # baseline distance / font size
    para_gap: float = 0.0  # extra space between paragraphs, pt


@dataclass
class _Piece:
    """A word (or a run of spaces) split into style segments."""
    segs: list[tuple[Span, Shaped, float]]  # span, shaped text, advance in pt
    space: bool

    @property
    def width(self) -> float:
        return sum(s[2] for s in self.segs)


@dataclass
class PlacedLine:
    baseline: float
    segs: list[tuple[float, Span, Shaped]] = field(default_factory=list)  # x, style, glyphs
    right: float = 0.0


def _advance(sh: Shaped, size: float) -> float:
    return sum(sh.advances) / metrics(sh.face).upem * size


def _pieces(para: Para, fonts: FontSet) -> list[_Piece]:
    pieces: list[_Piece] = []
    for span in para.spans:
        for tok in re.findall(r"\s+|\S+", span.text.replace("\n", " ")):
            space = tok.isspace()
            tok = " " if space else tok
            sh = fonts.shape(span.face, tok)
            seg = (Span(tok, span.face, span.size, span.color), sh, _advance(sh, span.size))
            if pieces and pieces[-1].space == space and not space:
                pieces[-1].segs.append(seg)  # style change inside a word
            elif pieces and space and pieces[-1].space:
                continue
            else:
                pieces.append(_Piece([seg], space))
    return pieces


def layout(paras: list[Para], frame: Frame, fonts: FontSet) -> list[PlacedLine]:
    lines: list[PlacedLine] = []
    baseline = frame.first_baseline
    first = True
    for para in paras:
        pieces = _pieces(para, fonts)
        size = max((s.size for s in para.spans), default=11.0)
        rows: list[list[_Piece]] = [[]]
        width = frame.width - para.indent
        used = 0.0
        for p in pieces:
            if p.space:
                if rows[-1]:
                    rows[-1].append(p)
                    used += p.width
                continue
            if rows[-1] and used + p.width > width + 0.01:
                while rows[-1] and rows[-1][-1].space:
                    used -= rows[-1].pop().width
                rows.append([])
                used = 0.0
                width = frame.width
            rows[-1].append(p)
            used += p.width
        for ri, row in enumerate(rows):
            while row and row[-1].space:
                row.pop()
            row_size = max((seg[0].size for p in row for seg in p.segs), default=size)
            if not first:
                baseline += frame.leading * row_size
                if ri == 0:
                    baseline += frame.para_gap
            first = False
            left = frame.x0 + (para.indent if ri == 0 else 0.0)
            avail = frame.x0 + frame.width - left
            natural = sum(p.width for p in row)
            gaps = sum(1 for p in row if p.space)
            extra = 0.0
            x = left
            if para.align == "center":
                x += (avail - natural) / 2
            elif para.align == "right":
                x += avail - natural
            elif para.align == "justify" and ri < len(rows) - 1 and gaps:
                extra = (avail - natural) / gaps
            line = PlacedLine(baseline)
            for p in row:
                for span, sh, adv in p.segs:
                    line.segs.append((x, span, sh))
                    x += adv
                if p.space:
                    x += extra
            line.right = x
            lines.append(line)
    return lines


def unrotated_transform(page: pymupdf.Page) -> pymupdf.Matrix:
    """PDF space -> the unrotated top-down space MuPDF reports text and images in.

    page.transformation_matrix drops the mediabox offset on rotated pages.
    """
    box = page.mediabox
    kind, val = page.parent.xref_get_key(page.xref, "CropBox")  # MuPDF's origin is the crop box
    if kind == "array":
        x0, y0, x1, y1 = (float(v) for v in val.strip("[]").split())
        box = pymupdf.Rect(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)) & box
    return pymupdf.Matrix(1, 0, 0, -1, -box.x0, box.y1)


def _resources_owner(doc: pymupdf.Document, page: pymupdf.Page) -> None:
    """Gives the page its own /Resources when they are only inherited from the page tree."""
    if doc.xref_get_key(page.xref, "Resources")[0] != "null":
        return
    xref = page.xref
    while True:
        kind, parent = doc.xref_get_key(xref, "Parent")
        if kind != "xref":
            doc.xref_set_key(page.xref, "Resources", "<< >>")
            return
        xref = int(parent.split()[0])
        kind, val = doc.xref_get_key(xref, "Resources")
        if kind != "null":
            doc.xref_set_key(page.xref, "Resources", val)
            return


def write_lines(doc: pymupdf.Document, page: pymupdf.Page, lines: list[PlacedLine], fonts: FontSet) -> None:
    """Appends the lines to the page content, with freshly subset fonts."""
    if not any(ln.segs for ln in lines):
        return
    for face in {sh.face for ln in lines for _, _, sh in ln.segs}:
        fonts.space(face)
    fonts.embed(doc)
    for ef in fonts.fonts.values():
        ef.name = f"PE{ef.xref}"
    to_pdf = ~unrotated_transform(page)
    out = ["q BT"]
    for ln in lines:
        for i, (x, span, sh) in enumerate(ln.segs):
            ef = fonts.fonts[sh.face]
            m = pymupdf.Matrix(1, 0, 0, -1, x, ln.baseline) * to_pdf
            out.append(f"/{ef.name} {_num(span.size)} Tf {_color(span.color, 'rg')} "
                       + " ".join(_num(v) for v in (m.a, m.b, m.c, m.d, m.e, m.f)) + " Tm")
            upem = metrics(ef.face).upem
            items = []
            for gid, adv in zip(sh.gids, sh.advances):
                g = ef.remap[gid]
                items.append(f"<{g:04X}>")
                kern = adv * 1000 / upem - ef.widths[g]
                if abs(kern) >= 0.5:
                    items.append(_num(-kern))
            out.append("[" + "".join(_merge(items)) + "] TJ")
    out.append("ET Q")
    page.wrap_contents()
    xref = _new_stream(doc, "<< >>", "\n".join(out).encode())
    kind, val = doc.xref_get_key(page.xref, "Contents")
    if kind == "array":
        doc.xref_set_key(page.xref, "Contents", val[:-1] + f" {xref} 0 R]")
    elif kind == "xref":
        doc.xref_set_key(page.xref, "Contents", f"[{val} {xref} 0 R]")
    else:
        doc.xref_set_key(page.xref, "Contents", f"{xref} 0 R")
    _resources_owner(doc, page)
    from .document import resources_dict
    res_xref, prefix = resources_dict(doc, page.xref)
    kind, val = doc.xref_get_key(res_xref, prefix + "Font")
    font_xref, font_prefix = (int(val.split()[0]), "") if kind == "xref" else (res_xref, prefix + "Font/")
    for ef in fonts.fonts.values():
        doc.xref_set_key(font_xref, f"{font_prefix}{ef.name}", f"{ef.xref} 0 R")


def typeset(doc: pymupdf.Document, page: pymupdf.Page, paras: list[Para], frame: Frame,
            catalog: FontCatalog) -> list[PlacedLine]:
    fonts = FontSet(catalog)
    lines = layout(paras, frame, fonts)
    write_lines(doc, page, lines, fonts)
    return lines
