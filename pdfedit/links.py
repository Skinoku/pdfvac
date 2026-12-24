"""Carries internal links and outline entries between documents. Places are on the page as displayed."""
from __future__ import annotations

import pymupdf

from .areas import pdf_to_view

INTERNAL = (pymupdf.LINK_GOTO, pymupdf.LINK_NAMED)


def place(doc: pymupdf.Document, link: dict, pno: int) -> pymupdf.Point:
    """Where on page pno the link leads; the top left corner when it doesn't say."""
    to = link.get("to")
    if not isinstance(to, pymupdf.Point) or not to:
        return pymupdf.Point(0, 0)
    # PyMuPDF leaves only named destinations in PDF coordinates
    return to * pdf_to_view(doc[pno]) if link["kind"] == pymupdf.LINK_NAMED else to


def for_link(page: pymupdf.Page, shape):
    """A point or rectangle as insert_link expects it: its matrix ignores the page's rotation."""
    return shape * ~pdf_to_view(page) * page.transformation_matrix


def for_outline(page: pymupdf.Page, point: pymupdf.Point) -> pymupdf.Point:
    """A point as set_toc expects it."""
    p = point * ~pdf_to_view(page) * ~page.rotation_matrix
    return pymupdf.Point(p.x, page.cropbox.y1 - p.y)
