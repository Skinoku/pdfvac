"""Carries internal links and outline entries between documents. Places are on the page as displayed."""
from __future__ import annotations

import pymupdf
from pymupdf import mupdf

from .areas import pdf_to_view

INTERNAL = (pymupdf.LINK_GOTO, pymupdf.LINK_NAMED)


def place(doc: pymupdf.Document, link: dict, pno: int) -> pymupdf.Point:
    """Where on page pno the link leads; the top left corner when it doesn't say."""
    to = link.get("to")
    if not isinstance(to, pymupdf.Point) or not to:
        return pymupdf.Point(0, 0)
    # PyMuPDF leaves only named destinations in PDF coordinates
    return to * pdf_to_view(doc[pno]) if link["kind"] == pymupdf.LINK_NAMED else to


def _number(v: float) -> str:
    return f"{v:.4f}".rstrip("0").rstrip(".")  # PDF has no exponents


def _written(doc: pymupdf.Document, xref: int) -> tuple[int, str] | None:
    pdf = mupdf.pdf_document_from_fz_document(doc)
    annot = mupdf.pdf_load_object(pdf, xref)
    dest, action = annot.pdf_dict_gets("Dest"), annot.pdf_dict_gets("A")
    if dest.pdf_is_null() and action.pdf_dict_gets("S").pdf_to_name() == "GoTo":
        dest = action.pdf_dict_gets("D")
    if dest.pdf_is_name() or dest.pdf_is_string():
        dest = mupdf.pdf_lookup_dest(pdf, dest)
    if dest.pdf_is_dict():
        dest = dest.pdf_dict_gets("D")
    if not dest.pdf_is_array() or not dest.pdf_array_len():
        return None
    target, *view = (dest.pdf_array_get(i) for i in range(dest.pdf_array_len()))
    try:
        page = target.pdf_to_int() if target.pdf_is_int() else mupdf.pdf_lookup_page_number(pdf, target)
    except mupdf.FzErrorBase:  # not a page of the document
        return None
    if not 0 <= page < len(doc):
        return None
    parts = [f"/{v.pdf_to_name()}" if v.pdf_is_name() else _number(v.pdf_to_real()) if v.pdf_is_number() else "null"
             for v in view]
    return page, " ".join(parts) or "/Fit"


def destination(doc: pymupdf.Document, link: dict) -> tuple[int, str] | None:
    """The page an internal link leads to, and the view of it as the PDF writes it: /FitH 300, for example."""
    if link["xref"]:
        return _written(doc, link["xref"])
    page = link.get("page")
    if not isinstance(page, int) or not 0 <= page < len(doc):
        return None
    to = place(doc, link, page) * ~pdf_to_view(doc[page])
    return page, f"/XYZ {_number(to.x)} {_number(to.y)} {_number(link.get('zoom') or 0)}"


def turned(view: str, m: pymupdf.Matrix) -> str:
    """The view after quarter-turns, shifts and scaling of the PDF space: on its side, /FitH becomes /FitV."""
    mode, *rest = view.split()
    args = [None if v == "null" else float(v) for v in rest]
    sideways = abs(m.b) > abs(m.a)

    def across(x: float | None, y: float | None) -> list[float | None]:
        if sideways:
            x, y = y, x
        return [None if x is None else (m.c if sideways else m.a) * x + m.e,
                None if y is None else (m.b if sideways else m.d) * y + m.f]

    if mode == "/XYZ":
        x, y, *zoom = args + [None] * (3 - len(args))
        args = across(x, y) + zoom
    elif mode in ("/FitH", "/FitBH", "/FitV", "/FitBV"):
        level = args[0] if args else None
        x, y = across(None, level) if mode[-1] == "H" else across(level, None)
        vertical = (mode[-1] == "V") != sideways
        mode, args = mode[:-1] + "HV"[vertical], [x if vertical else y]
    elif mode == "/FitR" and len(args) == 4 and None not in args:
        args = list(pymupdf.Rect(args) * m)
    return " ".join([mode, *("null" if v is None else _number(v) for v in args)])


def lead(page: pymupdf.Page, xref: int, target: int, view: str) -> None:
    """Points a link of the page to that view of a page of its document."""
    doc = page.parent
    doc.xref_set_key(xref, "Dest", "null")
    doc.xref_set_key(xref, "A", f"<</S/GoTo/D[{doc.page_xref(target)} 0 R {view}]>>")


def for_link(page: pymupdf.Page, shape):
    """A point or rectangle as insert_link expects it: its matrix ignores the page's rotation."""
    return shape * ~pdf_to_view(page) * page.transformation_matrix


def for_outline(page: pymupdf.Page, point: pymupdf.Point) -> pymupdf.Point:
    """A point as set_toc expects it."""
    p = point * ~pdf_to_view(page) * ~page.rotation_matrix
    return pymupdf.Point(p.x, page.cropbox.y1 - p.y)
