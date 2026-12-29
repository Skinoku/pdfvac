"""Builds the editable PDF: real text in embedded subset fonts, images and vector rules, tagged."""
from __future__ import annotations

import io
import logging
import re
import unicodedata
import zlib
from dataclasses import dataclass, field, replace
from itertools import groupby, islice, pairwise
from pathlib import Path
from typing import Callable

import pymupdf
import uharfbuzz as hb
from fontTools import subset
from fontTools.ttLib import TTFont

from . import links
from .areas import PageAreas, convert, pdf_to_view, text_centre, visible_box
from .arrange import replace_file
from .content import Glyph, erase_glyphs, glyphs_at, matrix
from .erase import erase_converted
from .fonts import FontCatalog, FontFace, files_covering, font_file, hb_font, metrics
from .model import Figure, Line, PageLayout, Word

logging.getLogger("fontTools.subset").setLevel(logging.ERROR)

_LIGATURES = str.maketrans({"\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi", "\ufb04": "ffl",
                            "\ufb05": "st", "\ufb06": "st"})
_FEATURES = {"kern": True, "liga": False, "clig": False, "dlig": False, "calt": False}
LANGS = {"eng": "en", "ita": "it", "deu": "de", "fra": "fr", "spa": "es", "por": "pt", "nld": "nl"}


@dataclass
class Shaped:
    face: FontFace
    gids: list[int]
    advances: list[int]  # font units, kerning included
    offsets: list[tuple[int, int]]  # font units, from the pen: where marks sit on their letter
    clusters: list[str]  # the text of each group of glyphs, at its first glyph; empty at the others


@dataclass
class EmbeddedFont:
    face: FontFace
    name: str  # resource name
    to_unicode: dict[int, str] = field(default_factory=dict)  # original gid -> text
    remap: dict[int, int] = field(default_factory=dict)  # original gid -> code in the PDF text
    widths: dict[int, int] = field(default_factory=dict)  # code -> width /1000 em
    xref: int = 0


class FontSet:
    def __init__(self, catalog: FontCatalog):
        self.catalog = catalog
        self.fonts: dict[FontFace, EmbeddedFont] = {}
        self.missing: set[str] = set()  # characters no installed font has

    def shape(self, face: FontFace, text: str) -> Shaped:
        text = text.translate(_LIGATURES)
        for candidates in (lambda: [face, *self._fallbacks(face)], lambda: self._covering(face, text)):
            for f in candidates():
                if shaped := self._shape(f, text):
                    return shaped
        font = hb_font(*font_file(face))
        self.missing |= {c for c in text if unicodedata.category(c) not in ("Cc", "Cf", "Zs", "Zl", "Zp")
                         and not font.get_nominal_glyph(ord(c))}
        return self._shape(face, text, allow_missing=True)

    def space(self, face: FontFace) -> int:
        """Original gid of the space glyph, registered for embedding."""
        return self._shape(face, " ", allow_missing=True).gids[0]

    def _fallbacks(self, face: FontFace) -> list[FontFace]:
        fams = [f for f in ("Arial", "Liberation Sans", "DejaVu Sans", "Noto Sans", "Noto Serif")
                if f in self.catalog.families and f != face.family]
        return [self.catalog.face(f, face.bold, face.italic) for f in fams]

    def _covering(self, face: FontFace, text: str) -> list[FontFace]:
        chars = "".join(sorted({c for c in text if unicodedata.category(c)[0] not in "CZ"}))
        files = files_covering(chars) if chars else frozenset()
        return sorted((f for f in self.catalog.faces if f.path in files),
                      key=lambda f: ((f.bold, f.italic) != (face.bold, face.italic), f.monospace != face.monospace,
                                     len(f.family), f.family))[:5]

    def _shape(self, face: FontFace, text: str, allow_missing: bool = False) -> Shaped | None:
        buf = hb.Buffer()
        buf.add_str(text)
        buf.guess_segment_properties()
        font = hb_font(*font_file(face))
        hb.shape(font, buf, _FEATURES)
        infos, pos = buf.glyph_infos, buf.glyph_positions
        if not allow_missing and any(i.codepoint == 0 for i in infos):
            return None
        ef = self.fonts.get(face)
        if ef is None:
            ef = self.fonts[face] = EmbeddedFont(face, f"F{len(self.fonts) + 1}")
        starts = sorted({i.cluster for i in infos})
        sh = Shaped(face, [], [], [], [])
        for start, group in groupby(zip(infos, pos), lambda g: g[0].cluster):
            whole = text[start:next((c for c in starts if c > start), len(text))]
            sh.clusters.append(whole)
            pen, placed = 0, []
            for info, p in group:
                placed.append((info.codepoint, pen + p.x_offset, p.y_offset, p.x_advance))
                pen += p.x_advance
            if buf.direction == "rtl":
                placed.reverse()  # marks after their letter, as readers of the PDF expect
            sh.clusters += [""] * (len(placed) - 1)
            pen, parts = 0, self._texts(font, face, [g for g, *_ in placed], whole)
            for (gid, x, y, advance), part in zip(placed, parts):
                sh.gids.append(gid)
                sh.offsets.append((x - pen, y))
                sh.advances.append(advance)
                pen += advance
                if not ef.to_unicode.get(gid):
                    ef.to_unicode[gid] = part
        return sh

    @staticmethod
    def _texts(font: hb.Font, face: FontFace, gids: list[int], whole: str) -> list[str]:
        """What each glyph of a cluster stands for, empty when that can't be told."""
        if len(gids) == 1:
            return [whole]
        texts = [next((c for c in whole if font.get_nominal_glyph(ord(c)) == g), "") for g in gids]
        # NFKC: Arabic fonts give their contextual shapes code points of their own
        texts = [t or next((unicodedata.normalize("NFKC", chr(c)).strip() for c, g in metrics(face).cmap.items()
                            if g == gid), "") for t, gid in zip(texts, gids)]
        if texts.count("") == 1:
            texts[texts.index("")] = "".join(c for c in whole if c not in "".join(texts))
        return texts

    def embed(self, doc: pymupdf.Document, check: Callable[[], None] = lambda: None) -> None:
        for ef in self.fonts.values():
            check()
            _embed_font(doc, ef)


def _subset(face: FontFace, gids: list[int]) -> tuple[bytes, dict[int, int], TTFont]:
    path, index = font_file(face)
    font = TTFont(path, fontNumber=index)
    order = font.getGlyphOrder()
    names = [order[g] for g in gids]
    opts = subset.Options()
    opts.layout_features = []
    opts.hinting = False
    opts.notdef_outline = True
    opts.name_IDs = [0, 1, 2, 3, 4, 5, 6]
    # dropped up front: parsing a CJK font's layout tables takes seconds
    for tag in ("DSIG", "GSUB", "GPOS", "GDEF", "kern", "BASE", "JSTF", "MATH"):
        if tag in font:
            del font[tag]
    sub = subset.Subsetter(opts)
    sub.populate(glyphs=names)
    sub.subset(font)
    remap = {g: font.getGlyphID(n) for g, n in zip(gids, names)}
    buf = io.BytesIO()
    font.save(buf)
    return buf.getvalue(), remap, font


def _tag(name: str) -> str:
    h = zlib.crc32(name.encode())
    return "".join(chr(65 + (h >> (5 * i)) % 26) for i in range(6))


def _to_unicode_cmap(pairs: dict[int, str]) -> bytes:
    lines = ["/CIDInit /ProcSet findresource begin", "12 dict begin", "begincmap",
             "/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def",
             "/CMapName /Adobe-Identity-UCS def", "/CMapType 2 def",
             "1 begincodespacerange", "<0000> <FFFF>", "endcodespacerange"]
    items = sorted(pairs.items())
    for i in range(0, len(items), 100):
        chunk = items[i:i + 100]
        lines.append(f"{len(chunk)} beginbfchar")
        lines += [f"<{cid:04X}> <{text.encode('utf-16-be').hex().upper()}>" for cid, text in chunk]
        lines.append("endbfchar")
    lines += ["endcmap", "CMapName currentdict /CMap defineresource pop", "end", "end"]
    return "\n".join(lines).encode()


def _new_stream(doc: pymupdf.Document, header: str, data: bytes, filter_: str | None = None) -> int:
    xref = doc.get_new_xref()
    doc.update_object(xref, header)
    if filter_:
        doc.update_stream(xref, data, compress=False)
        doc.xref_set_key(xref, "Filter", f"/{filter_}")
    else:
        doc.update_stream(xref, data, compress=True)
    return xref


def _new_object(doc: pymupdf.Document, body: str) -> int:
    xref = doc.get_new_xref()
    doc.update_object(xref, body)
    return xref


def _find_font(doc: pymupdf.Document, psname: str) -> int:
    for xref in range(1, doc.xref_length()):
        if doc.xref_get_key(xref, "Subtype")[1] == "/Type0" and doc.xref_get_key(xref, "BaseFont")[1] == f"/{psname}":
            return xref
    return 0


def _embed_font(doc: pymupdf.Document, ef: EmbeddedFont) -> None:
    m = metrics(ef.face)
    if ef.face.recreated:
        with open(ef.face.path, "rb") as fh:
            data = fh.read()
        sub = TTFont(io.BytesIO(data))
        ef.remap = {g: g for g in range(len(m.advances))}
        ef.to_unicode = {g: chr(cp) for cp, g in m.cmap.items()} | {g: t for g, t in ef.to_unicode.items() if t}
    else:
        data, ef.remap, sub = _subset(ef.face, sorted(set(ef.to_unicode) | {0}))
    hmtx = sub["hmtx"].metrics
    sub_order = sub.getGlyphOrder()
    ef.widths = {gid: round(hmtx[sub_order[gid]][0] * 1000 / m.upem) for gid in ef.remap.values()}
    if "CFF " in sub and hasattr(sub["CFF "].cff.topDictIndex[0], "ROS"):
        # CID-keyed fonts (CJK) are addressed by the CIDs they carry, not by glyph index
        cids = {gid: sub.getGlyphID(n) if n == ".notdef" else int(n[3:]) for gid, n in enumerate(sub_order)}
        ef.remap = {g: cids[gid] for g, gid in ef.remap.items()}
        ef.widths = {cids[gid]: w for gid, w in ef.widths.items()}
    k = 1000 / m.upem
    flags = 32 | (1 if ef.face.monospace else 0) | (64 if ef.face.italic else 0)
    psname = m.ps_name if ef.face.recreated else f"{_tag(ef.face.key)}+{m.ps_name}"
    if ef.face.recreated and (xref := _find_font(doc, psname)):
        ef.xref = xref
        return
    bbox = " ".join(str(round(v * k)) for v in m.bbox)
    if m.is_cff:
        ff = _new_stream(doc, "<< /Subtype /OpenType >>", data)
        ff_key, cid_type = "FontFile3", "CIDFontType0"
    else:
        ff = _new_stream(doc, f"<< /Length1 {len(data)} >>", data)
        ff_key, cid_type = "FontFile2", "CIDFontType2"
    desc = _new_object(doc, (
        f"<< /Type /FontDescriptor /FontName /{psname} /Flags {flags} /FontBBox [{bbox}] "
        f"/ItalicAngle {m.italic_angle:g} /Ascent {round(m.ascent * 1000)} /Descent {round(m.descent * 1000)} "
        f"/CapHeight {round(m.cap_height * 1000)} /XHeight {round(m.x_height * 1000)} "
        f"/StemV {140 if ef.face.bold else 80} /{ff_key} {ff} 0 R >>"))
    widths = " ".join(str(w) for _, w in sorted(ef.widths.items()))
    contiguous = sorted(ef.widths) == list(range(len(ef.widths)))
    w_array = f"[0 [{widths}]]" if contiguous else "[" + " ".join(f"{g} [{w}]" for g, w in sorted(ef.widths.items())) + "]"
    gid_map = " /CIDToGIDMap /Identity" if cid_type == "CIDFontType2" else ""
    cid = _new_object(doc, (
        f"<< /Type /Font /Subtype /{cid_type} /BaseFont /{psname} "
        f"/CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> "
        f"/FontDescriptor {desc} 0 R /DW 1000 /W {w_array}{gid_map} >>"))
    tu = _new_stream(doc, "<< >>", _to_unicode_cmap({ef.remap[g]: t for g, t in ef.to_unicode.items() if t}))
    ef.xref = _new_object(doc, (
        f"<< /Type /Font /Subtype /Type0 /BaseFont /{psname} /Encoding /Identity-H "
        f"/DescendantFonts [{cid} 0 R] /ToUnicode {tu} 0 R >>"))


def _num(v: float) -> str:
    s = f"{v:.3f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def show(ef: EmbeddedFont, sh: Shaped, size: float, tracking: float = 0.0) -> tuple[list[str], float]:
    """What goes between the brackets of a TJ to write the glyphs, and their advance in thousandths of the size.
    tracking: added between letters, in the same unit."""
    k = 1000 / metrics(ef.face).upem
    items, total = [], 0.0
    for a, b in pairwise([*(i for i, t in enumerate(sh.clusters) if t), len(sh.gids)]):
        # the font has one text for each glyph, whatever it is part of
        actual = sh.clusters[a] if "".join(ef.to_unicode.get(g, "") for g in sh.gids[a:b]) != sh.clusters[a] else ""
        if actual:
            items.append(f"] TJ /Span << /ActualText <FEFF{actual.encode('utf-16-be').hex().upper()}> >> BDC [")
        for i in range(a, b):
            code, (dx, dy) = ef.remap[sh.gids[i]], sh.offsets[i]
            shift = dx * k if abs(dx * k) >= 0.5 else 0.0
            if shift:
                items.append(_num(-shift))
            glyph = f"<{code:04X}>"
            items += [f"] TJ {_num(dy * k * size / 1000)} Ts [", glyph, "] TJ 0 Ts ["] if dy else [glyph]
            kern = sh.advances[i] * k - ef.widths[code] - shift + (tracking if i == b - 1 < len(sh.gids) - 1 else 0.0)
            if abs(kern) >= 0.5:
                items.append(_num(-kern))
            else:
                kern = 0.0
            total += shift + ef.widths[code] + kern
        if actual:
            items.append("] TJ EMC [")
    return items, total


def _color(rgb, op: str) -> str:
    return " ".join(_num(c / 255) for c in rgb) + f" {op}"


def own_resources(doc: pymupdf.Document, page: pymupdf.Page) -> None:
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


def resources_dict(doc: pymupdf.Document, page_xref: int) -> tuple[int, str]:
    """(object holding the page's resources, key prefix inside it)."""
    kind, val = doc.xref_get_key(page_xref, "Resources")
    return (int(val.split()[0]), "") if kind == "xref" else (page_xref, "Resources/")


@dataclass
class _Run:
    words: list[tuple[Word, Shaped]]
    color: tuple[int, int, int]
    invisible: bool


def _entries(names: dict[str, str]) -> str:
    return " ".join(f"/{n} {v}" for n, v in names.items())


def _surround(doc: pymupdf.Document, page: pymupdf.Page, before: str, after: str) -> None:
    page.wrap_contents()
    refs = [_new_stream(doc, "<< >>", before.encode()), *page.get_contents(), _new_stream(doc, "<< >>", after.encode())]
    doc.xref_set_key(page.xref, "Contents", f"[{' '.join(f'{x} 0 R' for x in refs)}]")


def _upright(doc: pymupdf.Document, page: pymupdf.Page, areas: PageAreas) -> PageAreas:
    """Turns /Rotate into a transformation of the content, so that new text is horizontal in it too."""
    if not page.rotation or doc.xref_get_key(page.xref, "Annots")[0] != "null":
        return areas
    w, h = page.rect.width, page.rect.height
    m = pdf_to_view(page) * pymupdf.Matrix(1, 0, 0, -1, 0, h)
    x0, y0, x1, y1 = visible_box(page)
    _surround(doc, page, f"q {matrix(m)} cm {_num(x0)} {_num(y0)} {_num(x1 - x0)} {_num(y1 - y0)} re W n", "Q")
    for key in ("MediaBox", "CropBox"):
        doc.xref_set_key(page.xref, key, f"[0 0 {_num(w)} {_num(h)}]")
    for key in ("BleedBox", "TrimBox", "ArtBox", "UserUnit"):
        doc.xref_set_key(page.xref, key, "null")
    doc.xref_set_key(page.xref, "Rotate", "0")
    return replace(areas, masks=tuple(convert(r, m) for r in areas.masks))


def _except_inside(layout: PageLayout, px: float, w: float, h: float, m: pymupdf.Matrix) -> str:
    """Clips to all but the inside of the source's areas: figures only reach as far in as straightening moved them."""
    margin = layout.drift * px + 1
    rects = [(0, 0, w, h)]
    for r in layout.original:
        x0, y0, x1, y1 = (v * px for v in r)
        if x1 - x0 > 2 * margin and y1 - y0 > 2 * margin:
            rects.append((x0 + margin, y0 + margin, x1 - margin, y1 - margin))
    out = []
    for r in rects:
        x0, y0, x1, y1 = convert(r, m)
        out.append(f"{_num(x0)} {_num(y0)} {_num(x1 - x0)} {_num(y1 - y0)} re")
    return " ".join(out) + " W* n"


def erase_text(page: pymupdf.Page, chosen: Callable[[Glyph], bool], bands: list[pymupdf.Rect]) -> bool:
    """Removes the chosen glyphs; the bands meet them, and as little else as possible.

    False when other glyphs within the bands may be gone too."""
    if erase_glyphs(page, chosen, pdf_to_view(page, 0)):
        return True
    # MuPDF can always do it, but it moves what follows in the same string and in stretched text
    doc = page.parent
    # MuPDF would also apply the redactions already marked on the page, and drop the links it meets
    kind, annots = doc.xref_get_key(page.xref, "Annots")
    shared = int(annots.split()[0]) if kind == "xref" else 0
    listed = doc.xref_object(shared, compressed=True) if shared else annots
    marks = [x for x in map(int, re.findall(r"(\d+) 0 R", listed)) if doc.xref_get_key(x, "Subtype")[1] == "/Redact"]
    for x in marks:
        doc.xref_set_key(x, "Subtype", "/Square")
    try:
        for r in bands:
            page.add_redact_annot(r)
        page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE, graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
                              text=pymupdf.PDF_REDACT_TEXT_REMOVE)
    finally:
        for x in marks:
            doc.xref_set_key(x, "Subtype", "/Redact")
        if shared:
            doc.update_object(shared, listed)
        doc.xref_set_key(page.xref, "Annots", annots)
    return False


def _remove_text(page: pymupdf.Page, areas: PageAreas) -> None:
    """Drops the page's own words, such as an old OCR layer, from the included areas."""
    bands, origins = [], []
    flags = pymupdf.TEXTFLAGS_WORDS
    lines = {(b["number"], i): ln for b in page.get_text("rawdict", flags=flags)["blocks"]
             for i, ln in enumerate(b.get("lines", []))}
    upright = {k: abs(ln["dir"][0]) > abs(ln["dir"][1]) for k, ln in lines.items()}
    # a word's characters, by position: the boxes of an old OCR layer's words often overlap
    chars = {k: iter([c for s in ln["spans"] for c in s["chars"] if not c["c"].isspace()]) for k, ln in lines.items()}
    for w in page.get_text("words", flags=flags):
        own = list(islice(chars[w[5], w[6]], len(w[4])))
        if not areas.included(*text_centre(w[:4], page)):
            continue
        origins += [c["origin"] for c in own]
        r = pymupdf.Rect(w[:4])
        # a thin band through the word never touches its neighbours
        dx, dy = (0.02, 0.35) if upright.get((w[5], w[6]), True) else (0.35, 0.02)
        dx, dy = dx * r.width, dy * r.height
        bands.append(pymupdf.Rect(r.x0 + dx, r.y0 + dy, r.x1 - dx, r.y1 - dy))
    if bands:
        erase_text(page, glyphs_at(origins), bands)


@dataclass
class _Output:
    layout: PageLayout | None = None  # None: a page copied as it is
    shaped: dict[int, Shaped] = field(default_factory=dict)
    areas: PageAreas | None = None  # set: the layout replaces only these areas of a copied page
    turns: int = 0  # clockwise quarter-turns between that page and the layout


class PdfBuilder:
    def __init__(self, catalog: FontCatalog, lang: str = ""):
        """`lang` is a Tesseract code; empty: the document doesn't say its language."""
        self.doc = pymupdf.open()
        self.fonts = FontSet(catalog)
        self.lang = LANGS.get(lang, "")
        self._pages: list[_Output] = []
        self._source: tuple[pymupdf.Document, list[int], list[int]] | None = None

    def _shape_words(self, layout: PageLayout) -> dict[int, Shaped]:
        shaped = {id(w): self.fonts.shape(w.face, w.text)
                  for p in layout.paragraphs for ln in p.lines for w in ln.words if w.face}
        for sh in shaped.values():
            self.fonts.space(sh.face)
        return shaped

    def add_page(self, layout: PageLayout, width_pt: float, height_pt: float) -> None:
        self.doc.new_page(width=width_pt, height=height_pt)
        self._pages.append(_Output(layout, self._shape_words(layout)))

    def copy_page(self, src: pymupdf.Document, pno: int) -> None:
        self._pages.append(_Output())
        self.doc.insert_pdf(src, from_page=pno, to_page=pno)

    def overlay_page(self, src: pymupdf.Document, pno: int, layout: PageLayout, areas: PageAreas, turns: int) -> None:
        """The source page, with its included areas replaced by the layout."""
        self.doc.insert_pdf(src, from_page=pno, to_page=pno)
        self._pages.append(_Output(layout, self._shape_words(layout), areas, turns))

    def carry_over(self, src: pymupdf.Document, pages: list[int], turns: list[int]) -> None:
        """Keeps the source's metadata, outline and links. pages: the source page of each page added,
        turns: the clockwise quarter-turns it was given."""
        self._source = src, pages, turns

    def _restore_navigation(self) -> None:
        src, pages, turns = self._source
        self.doc.set_metadata(src.metadata)
        new = {p: i for i, p in reversed(list(enumerate(pages)))}

        def turn(i: int) -> pymupdf.Matrix:
            """The page as displayed in the source -> as displayed here."""
            out, w, h = self._pages[i], src[pages[i]].rect.width, src[pages[i]].rect.height
            copied = out.layout is None or out.areas is not None
            return [pymupdf.Matrix(1, 1), pymupdf.Matrix(0, 1, -1, 0, h, 0), pymupdf.Matrix(-1, 0, 0, -1, w, h),
                    pymupdf.Matrix(0, -1, 1, 0, 0, w)][0 if copied else turns[i]]

        def arrival(link: dict) -> tuple[int, str] | None:
            """The page and view an internal link or outline entry of the source leads to here."""
            target, view = links.destination(src, link) or (-1, "")
            if target not in new:
                return None
            at = new[target]
            return at, links.turned(view, pdf_to_view(src[target]) * turn(at) * ~pdf_to_view(self.doc[at]))

        toc: list[list] = []
        arrivals: list[tuple[int, str] | None] = []
        for level, title, page, dest in src.get_toc(simple=False):
            found = arrival(dest)
            if found:
                dest = {"kind": pymupdf.LINK_GOTO, "to": pymupdf.Point(0, 0),
                        **{k: dest[k] for k in ("collapse", "color", "bold", "italic") if k in dest}}
                page = found[0] + 1
            elif dest.get("kind") == pymupdf.LINK_URI:
                dest = {k: v for k, v in dest.items() if k != "xref"}
            else:
                continue
            toc.append([min(level, toc[-1][0] + 1 if toc else 1), title, page, dest])  # its parent may be gone
            arrivals.append(found)
        if toc:
            self.doc.set_toc(toc)
            for xref, found in zip(self.doc.get_outline_xrefs(), arrivals):
                if found:
                    links.lead(self.doc, xref, *found)
        for i, (p, out) in enumerate(zip(pages, self._pages)):
            copied = out.layout is None or out.areas is not None
            page = self.doc[i]
            for link in page.get_links():  # insert_pdf copies only some of the internal ones, without their view
                if link["kind"] in links.INTERNAL:
                    page.delete_link(link)
            for link in src[p].get_links():
                area = links.for_link(page, link["from"] * turn(i))
                if link["kind"] not in links.INTERNAL:
                    if not copied:
                        page.insert_link({**link, "from": area})
                    continue
                if found := arrival(link):
                    page.insert_link({"kind": pymupdf.LINK_GOTO, "from": area, "page": found[0],
                                      "to": pymupdf.Point(0, 0)})
                    links.lead(self.doc, page.annot_xrefs()[-1][0], *found)

    def save(self, path: str, check: Callable[[], None] = lambda: None) -> None:
        """`check` is called between the steps, and may raise to stop."""
        self.fonts.embed(self.doc, check)
        struct_doc = self.doc.get_new_xref()
        elems: list[int] = []
        nums = []
        for pno, out in enumerate(self._pages):
            check()
            if out.layout is None:
                continue
            page = self.doc[pno]
            if out.areas is not None:
                parents, page_elems = self._overlay(page, out, struct_doc)
            else:
                back, content, resources, page_elems = self._page_content(
                    page.xref, page.rect.width, page.rect.height, out.layout, out.shaped, struct_doc)
                xref = _new_stream(self.doc, "<< >>", "\n".join(back + content).encode())
                self.doc.xref_set_key(page.xref, "Contents", f"{xref} 0 R")
                self.doc.xref_set_key(page.xref, "Resources",
                                      "<< " + " ".join(f"/{k} << {_entries(v)} >>" for k, v in resources.items()
                                                       if v or k in ("Font", "XObject")) + " >>")
                parents = [f"{e} 0 R" for e in page_elems]
            self.doc.xref_set_key(page.xref, "StructParents", str(len(nums)))
            nums.append(f"{len(nums)} [{' '.join(parents)}]")
            elems += page_elems
        root = _new_object(self.doc, (
            f"<< /Type /StructTreeRoot /K {struct_doc} 0 R /ParentTree << /Nums [{' '.join(nums)}] >> "
            f"/ParentTreeNextKey {len(nums)} >>"))
        self.doc.update_object(struct_doc, (
            f"<< /Type /StructElem /S /Document /P {root} 0 R /K [{' '.join(f'{e} 0 R' for e in elems)}] >>"))
        for e in elems:
            self.doc.xref_set_key(e, "P", f"{struct_doc} 0 R")
        cat = self.doc.pdf_catalog()
        self.doc.xref_set_key(cat, "StructTreeRoot", f"{root} 0 R")
        self.doc.xref_set_key(cat, "MarkInfo", "<< /Marked true >>")
        if self.lang:
            self.doc.xref_set_key(cat, "Lang", f"({self.lang})")
        if self._source:
            self._restore_navigation()
        check()
        replace_file(Path(path), self.doc.tobytes(garbage=4, deflate=True, use_objstms=1))

    def _overlay(self, page: pymupdf.Page, out: _Output, struct_doc: int) -> tuple[list[str], list[int]]:
        """Draws the layout on a copied page, whose own content is reduced to the excluded areas."""
        doc, layout, areas = self.doc, out.layout, _upright(self.doc, page, out.areas)
        page = doc[page.number]
        _remove_text(page, areas)
        to_pdf = ~pdf_to_view(page)
        w, h = page.rect.width, page.rect.height
        W, H = (h, w) if out.turns % 2 else (w, h)
        unturn = [pymupdf.Matrix(1, 1), pymupdf.Matrix(0, -1, 1, 0, 0, h), pymupdf.Matrix(-1, 0, 0, -1, w, h),
                  pymupdf.Matrix(0, 1, -1, 0, w, 0)][out.turns]
        place = f"q {matrix(pymupdf.Matrix(1, 0, 0, -1, 0, H) * unturn * to_pdf)} cm"
        # marked content of the source keeps its numbers: they must not point at our structure
        first = max((int(n) for n in re.findall(rb"/MCID\s+(\d+)", page.read_contents())), default=-1) + 1

        names = {face: ef.name for face, ef in self.fonts.fonts.items()}
        for ef in self.fonts.fonts.values():
            ef.name = f"CS{ef.xref}"
        px = w / (layout.height if out.turns % 2 else layout.width)
        clip = _except_inside(layout, px, w, h, ~unturn * pymupdf.Matrix(1, 0, 0, -1, 0, H))
        back, content, resources, elems = self._page_content(page.xref, W, H, layout, out.shaped, struct_doc, first,
                                                             f"CS{page.xref}", clip)
        for face, ef in self.fonts.fonts.items():
            ef.name = names[face]

        shown = [convert([v * px for v in r], to_pdf) for r in layout.original]
        # without a clip, an image moved in the editor is still seen whole; but what was erased is white,
        # and would hide the background
        clip = [] if erase_converted(page, shown) and not back else [
            *(f"{_num(x0)} {_num(y0)} {_num(x1 - x0)} {_num(y1 - y0)} re" for x0, y0, x1, y1 in shown), "W n"]
        before = [place, *back, "Q"] if back else []
        _surround(doc, page, "\n".join([*before, "q", *clip]), "\n".join(["Q", place, *content, "Q"]))
        own_resources(doc, page)
        for key, entries in resources.items():
            res_xref, prefix = resources_dict(doc, page.xref)
            kind, val = doc.xref_get_key(res_xref, prefix + key)
            xref, prefix = (int(val.split()[0]), "") if kind == "xref" else (res_xref, f"{prefix}{key}/")
            for name, value in entries.items():
                doc.xref_set_key(xref, prefix + name, value)
        return ["null"] * first + [f"{e} 0 R" for e in elems], elems

    def _page_content(self, page_xref: int, W: float, H: float, layout: PageLayout, shaped: dict[int, Shaped],
                      struct_doc: int, first_mcid: int = 0, prefix: str = "", figure_clip: str = ""):
        """(background, content, resources, structure elements) of a layout on a W x H pt page."""
        s = W / layout.width  # pt per pixel
        out: list[str] = []
        xobjects: dict[str, str] = {}
        states: dict[str, str] = {}
        elems: list[int] = []

        def struct(tag: str) -> int:
            mcid = first_mcid + len(elems)
            elems.append(_new_object(self.doc, f"<< /Type /StructElem /S /{tag} /P {struct_doc} 0 R "
                                               f"/Pg {page_xref} 0 R /K {mcid} >>"))
            return mcid

        def image(fig: Figure, name: str) -> str:
            name = prefix + name
            space = fig.colorspace if fig.colorspace.startswith("[") else f"/{fig.colorspace}"
            hdr = (f"<< /Type /XObject /Subtype /Image /Width {fig.size[0]} /Height {fig.size[1]} "
                   f"/ColorSpace {space} /BitsPerComponent {fig.bpc} >>")
            xobjects[name] = f"{_new_stream(self.doc, hdr, fig.image, fig.filter)} 0 R"
            x0, y0, x1, y1 = fig.box
            return f"q {_num((x1 - x0) * s)} 0 0 {_num((y1 - y0) * s)} {_num(x0 * s)} {_num(H - y1 * s)} cm /{name} Do Q"

        back = ["/Artifact BMC " + image(layout.background, "Bg") + " EMC"] if layout.background else []
        multiply = f"/{prefix}Mul gs"
        # over a source page their white margins must not hide what stays visible of it
        blended = bool(layout.figures and layout.original is not None)
        if blended:
            out.append(f"q {figure_clip} {multiply}")
        for i, fig in enumerate(layout.figures):
            out.append(f"/Figure << /MCID {struct('Figure')} >> BDC " + image(fig, f"Im{i + 1}") + " EMC")
        if blended:
            out.append("Q")
        if blended or layout.stencils:
            states[f"{prefix}Mul"] = "<< /BM /Multiply >>"
        if layout.stencils:
            out.append(f"/Artifact BMC q {multiply}")
            out += [image(fig, f"St{i + 1}") for i, fig in enumerate(layout.stencils)]
            out.append("Q EMC")
        if layout.rules:
            out.append("/Artifact BMC q 0 J")
            for r in layout.rules:
                out.append(f"{_color(r.color, 'RG')} {_num(r.width * s)} w "
                           f"{_num(r.x0 * s)} {_num(H - r.y0 * s)} m {_num(r.x1 * s)} {_num(H - r.y1 * s)} l S")
            out.append("Q EMC")
        for par in layout.paragraphs:
            body = [self._line(ln, shaped, s, H) for ln in par.lines]
            body = [b for b in body if b]
            if body:
                out.append(f"/P << /MCID {struct('P')} >> BDC BT\n" + "\n".join(body) + "\nET EMC")

        used = {sh.face for sh in shaped.values()}
        fonts = {ef.name: f"{ef.xref} 0 R" for face, ef in self.fonts.fonts.items() if face in used}
        return back, out, {"Font": fonts, "XObject": xobjects, "ExtGState": states}, elems

    def _line(self, ln: Line, shaped: dict[int, Shaped], s: float, H: float) -> str:
        runs: list[_Run] = []
        for w in ln.words:
            sh = shaped.get(id(w))
            if sh is None:
                continue
            if runs and runs[-1].words[-1][1].face == sh.face and runs[-1].color == w.color \
                    and runs[-1].invisible == w.suspect:
                runs[-1].words.append((w, sh))
            else:
                runs.append(_Run([(w, sh)], w.color, w.suspect))
        if not runs:
            return ""
        size = ln.size_px * s
        unit = size * ln.hscale / 1000  # pt per TJ unit
        out = [f"{_num(ln.hscale * 100)} Tz" if ln.hscale != 1 else "100 Tz"]
        y = H - ln.baseline * s
        for ri, run in enumerate(runs):
            ef = self.fonts.fonts[run.words[0][1].face]
            space = ef.remap[self.fonts.space(ef.face)]
            out.append(f"/{ef.name} {_num(size)} Tf {3 if run.invisible else 0} Tr {_color(run.color, 'rg')}")
            x0 = run.words[0][0].origin_x * s
            out.append(f"1 0 0 1 {_num(x0)} {_num(y)} Tm")
            items: list[str] = []
            pen = x0
            for wi, (w, sh) in enumerate(run.words):
                if wi:
                    items.append(f"<{space:04X}>")
                    pen += ef.widths[space] * unit
                    gap = (w.origin_x * s - pen) / unit
                    items.append(_num(-gap))
                    pen = w.origin_x * s
                shown, width = show(ef, sh, size, w.tracking * s / unit)
                items += shown
                pen += width * unit
            if ri < len(runs) - 1:
                items.append(f"<{space:04X}>")
            out.append("[" + "".join(_merge(items)) + "] TJ")
        return "\n".join(out)


def _merge(items: list[str]) -> list[str]:
    """Joins adjacent hex strings: <0001><0002> -> <00010002>."""
    out: list[str] = []
    for it in items:
        if it.startswith("<") and out and out[-1].endswith(">"):
            out[-1] = out[-1][:-1] + it[1:]
        else:
            out.append(it if it.startswith("<") else f" {it} ")
    return out
