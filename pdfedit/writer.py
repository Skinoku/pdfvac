"""Builds the editable PDF: real text in embedded subset fonts, images and vector rules, tagged."""
from __future__ import annotations

import io
import logging
import zlib
from dataclasses import dataclass, field

import pymupdf
import uharfbuzz as hb
from fontTools import subset
from fontTools.ttLib import TTFont

from .fonts import FontCatalog, FontFace, font_file, hb_font, metrics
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

    def shape(self, face: FontFace, text: str) -> Shaped:
        text = text.translate(_LIGATURES)
        for f in [face, *self._fallbacks(face)]:
            shaped = self._shape(f, text)
            if shaped:
                return shaped
        return self._shape(face, text, allow_missing=True)

    def space(self, face: FontFace) -> int:
        """Original gid of the space glyph, registered for embedding."""
        return self._shape(face, " ", allow_missing=True).gids[0]

    def _fallbacks(self, face: FontFace) -> list[FontFace]:
        fams = [f for f in ("Arial", "Liberation Sans", "DejaVu Sans", "Noto Sans", "Noto Serif")
                if f in self.catalog.families and f != face.family]
        return [self.catalog.face(f, face.bold, face.italic) for f in fams]

    def _shape(self, face: FontFace, text: str, allow_missing: bool = False) -> Shaped | None:
        buf = hb.Buffer()
        buf.add_str(text)
        buf.guess_segment_properties()
        hb.shape(hb_font(*font_file(face)), buf, _FEATURES)
        infos, pos = buf.glyph_infos, buf.glyph_positions
        if not allow_missing and any(i.codepoint == 0 for i in infos):
            return None
        ef = self.fonts.get(face)
        if ef is None:
            ef = self.fonts[face] = EmbeddedFont(face, f"F{len(self.fonts) + 1}")
        clusters = [i.cluster for i in infos] + [len(text)]
        for k, info in enumerate(infos):
            nxt = min((c for c in clusters[k + 1:] if c > info.cluster), default=len(text))
            ef.to_unicode.setdefault(info.codepoint, text[info.cluster:nxt])
        return Shaped(face, [i.codepoint for i in infos], [p.x_advance for p in pos])

    def embed(self, doc: pymupdf.Document) -> None:
        for ef in self.fonts.values():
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
        ef.to_unicode = {g: chr(cp) for cp, g in m.cmap.items()} | ef.to_unicode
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


def _color(rgb, op: str) -> str:
    return " ".join(_num(c / 255) for c in rgb) + f" {op}"


@dataclass
class _Run:
    words: list[tuple[Word, Shaped]]
    color: tuple[int, int, int]
    invisible: bool


class PdfBuilder:
    def __init__(self, catalog: FontCatalog, lang: str = "eng"):
        self.doc = pymupdf.open()
        self.fonts = FontSet(catalog)
        self.lang = LANGS.get(lang.split("+")[0], "")
        self._pages: list[tuple[pymupdf.Page, PageLayout, dict[int, Shaped]]] = []

    def add_page(self, layout: PageLayout, width_pt: float, height_pt: float) -> None:
        page = self.doc.new_page(width=width_pt, height=height_pt)
        shaped = {id(w): self.fonts.shape(w.face, w.text)
                  for p in layout.paragraphs for ln in p.lines for w in ln.words if w.face}
        for sh in shaped.values():
            self.fonts.space(sh.face)
        self._pages.append((page, layout, shaped))

    def copy_page(self, src: pymupdf.Document, pno: int) -> None:
        self._pages.append((None, None, {}))
        self.doc.insert_pdf(src, from_page=pno, to_page=pno)

    def save(self, path: str) -> None:
        self.fonts.embed(self.doc)
        struct_doc = self.doc.get_new_xref()
        elems: list[int] = []
        nums = []
        for pno, (page, layout, shaped) in enumerate(self._pages):
            if page is None:
                continue
            page = self.doc[pno]
            content, resources, page_elems = self._page_content(page, layout, shaped, struct_doc)
            xref = _new_stream(self.doc, "<< >>", content)
            self.doc.xref_set_key(page.xref, "Contents", f"{xref} 0 R")
            self.doc.xref_set_key(page.xref, "Resources", resources)
            self.doc.xref_set_key(page.xref, "StructParents", str(len(nums)))
            nums.append(f"{len(nums)} [{' '.join(f'{e} 0 R' for e in page_elems)}]")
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
        self.doc.save(path, garbage=4, deflate=True, use_objstms=1)

    def _page_content(self, page, layout: PageLayout, shaped: dict[int, Shaped], struct_doc: int):
        s = page.rect.width / layout.width  # pt per pixel
        H = page.rect.height
        out: list[str] = []
        xobjects: dict[str, int] = {}
        elems: list[int] = []
        page_ref = f"{page.xref} 0 R"

        def struct(tag: str) -> int:
            mcid = len(elems)
            elems.append(_new_object(self.doc, f"<< /Type /StructElem /S /{tag} /P {struct_doc} 0 R /Pg {page_ref} /K {mcid} >>"))
            return mcid

        def image(fig: Figure, name: str) -> str:
            hdr = (f"<< /Type /XObject /Subtype /Image /Width {fig.size[0]} /Height {fig.size[1]} "
                   f"/ColorSpace /{fig.colorspace} /BitsPerComponent {fig.bpc} >>")
            xobjects[name] = _new_stream(self.doc, hdr, fig.image, fig.filter)
            x0, y0, x1, y1 = fig.box
            return f"q {_num((x1 - x0) * s)} 0 0 {_num((y1 - y0) * s)} {_num(x0 * s)} {_num(H - y1 * s)} cm /{name} Do Q"

        if layout.background:
            out.append("/Artifact BMC " + image(layout.background, "Bg") + " EMC")
        for i, fig in enumerate(layout.figures):
            out.append(f"/Figure << /MCID {struct('Figure')} >> BDC " + image(fig, f"Im{i + 1}") + " EMC")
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
        fonts = " ".join(f"/{ef.name} {ef.xref} 0 R" for face, ef in self.fonts.fonts.items() if face in used)
        xo = " ".join(f"/{n} {x} 0 R" for n, x in xobjects.items())
        resources = f"<< /Font << {fonts} >> /XObject << {xo} >> >>"
        return "\n".join(out).encode(), resources, elems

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
            upem = metrics(ef.face).upem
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
                for gid, adv in zip(sh.gids, sh.advances):
                    g = ef.remap[gid]
                    items.append(f"<{g:04X}>")
                    width = ef.widths[g]
                    kern = adv * 1000 / upem - width
                    if abs(kern) >= 0.5:
                        items.append(_num(-kern))
                    else:
                        kern = 0
                    pen += (width + kern) * unit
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
