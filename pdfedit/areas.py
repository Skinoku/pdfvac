"""Which parts of a document ClearScan processes: a base state per page and masks that invert it.

Masks are rectangles in PDF page coordinates (the user space of the page's content), so they do not
depend on zoom, page rotation or CropBox.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import pymupdf

Rect = tuple[float, float, float, float]  # x0, y0, x1, y1


def is_included(base: bool, masks, x, y):
    """The state of a point, or of numpy arrays of points: inside any mask it is the opposite of the page's."""
    inside = x != x  # False, in the shape of x
    for x0, y0, x1, y1 in masks:
        inside = inside | ((x >= x0) & (x < x1) & (y >= y0) & (y < y1))
    return inside != base


@dataclass(frozen=True)
class PageAreas:
    base: bool = True  # included
    masks: tuple[Rect, ...] = ()

    def included(self, x, y):
        return is_included(self.base, self.masks, x, y)

    def states(self, page: Rect) -> set[bool]:
        """The states that occur on the page: {True}, {False} or both."""
        return {state for _, state in cells(self.base, self.masks, page)}


def cells(base: bool, masks, page: Rect) -> list[tuple[Rect, bool]]:
    """The page cut along every mask edge, with the state of each piece."""
    xs, ys = ({page[i], page[i + 2]} | {min(max(v, page[i]), page[i + 2]) for m in masks for v in (m[i], m[i + 2])}
              for i in (0, 1))
    xs, ys = sorted(xs), sorted(ys)
    return [((x0, y0, x1, y1), bool(is_included(base, masks, (x0 + x1) / 2, (y0 + y1) / 2)))
            for y0, y1 in zip(ys, ys[1:]) for x0, x1 in zip(xs, xs[1:])]


def visible_box(page: pymupdf.Page) -> Rect:
    """The part of the page that is shown, in PDF coordinates."""
    media, crop = page.mediabox, page.cropbox  # PyMuPDF flips the CropBox, not the MediaBox
    return (max(media.x0, crop.x0), max(media.y0, media.y1 - crop.y1),
            min(media.x1, crop.x1), min(media.y1, media.y1 - crop.y0))


def pdf_to_view(page: pymupdf.Page, rotation: int | None = None) -> pymupdf.Matrix:
    """PDF coordinates -> the page as displayed: points, origin top-left, rotation applied.

    PyMuPDF's own matrices ignore the CropBox on rotated pages. With rotation=0 the result is the
    space PyMuPDF reports text in, whatever the page's rotation.
    """
    rotation = page.rotation if rotation is None else rotation
    x0, y0, x1, y1 = visible_box(page)
    w, h = x1 - x0, y1 - y0
    turned = {0: pymupdf.Matrix(1, 0, 0, -1, -x0, y1), 90: pymupdf.Matrix(0, 1, 1, 0, -y0, -x0),
              180: pymupdf.Matrix(-1, 0, 0, 1, x1, -y0), 270: pymupdf.Matrix(0, -1, -1, 0, y1, x1)}[rotation]
    unit = page.rect.width / (h if page.rotation % 180 else w)  # UserUnit
    return turned * pymupdf.Matrix(unit, unit)


def convert(rect, matrix: pymupdf.Matrix) -> Rect:
    r = pymupdf.Rect(rect) * matrix
    return r.x0, r.y0, r.x1, r.y1


def text_centre(bbox, page: pymupdf.Page) -> tuple[float, float]:
    """PDF coordinates of the centre of a text box reported by PyMuPDF."""
    x0, y0, x1, y1 = bbox
    return tuple(pymupdf.Point((x0 + x1) / 2, (y0 + y1) / 2) * ~pdf_to_view(page, 0))


class AreaSelection:
    """The areas of every page, with undo."""

    def __init__(self, page_count: int, base: bool):
        self.default = base
        self.pages = [PageAreas(base)] * page_count
        self._undo: list[tuple[int, PageAreas, PageAreas]] = []
        self._redo: list[tuple[int, PageAreas, PageAreas]] = []

    def set(self, pno: int, areas: PageAreas) -> None:
        if areas != self.pages[pno]:
            self._undo.append((pno, self.pages[pno], areas))
            self._redo.clear()
            self.pages[pno] = areas

    def add(self, pno: int, mask: Rect) -> None:
        self.set(pno, replace(self.pages[pno], masks=self.pages[pno].masks + (mask,)))

    def change(self, pno: int, index: int, mask: Rect) -> None:
        masks = self.pages[pno].masks
        self.set(pno, replace(self.pages[pno], masks=masks[:index] + (mask,) + masks[index + 1:]))

    def remove(self, pno: int, index: int) -> None:
        masks = self.pages[pno].masks
        self.set(pno, replace(self.pages[pno], masks=masks[:index] + masks[index + 1:]))

    def invert(self, pno: int) -> None:
        self.set(pno, replace(self.pages[pno], base=not self.pages[pno].base))

    def inverted(self, pno: int) -> bool:
        return self.pages[pno].base != self.default

    def can_undo(self) -> bool:
        return bool(self._undo)

    def can_redo(self) -> bool:
        return bool(self._redo)

    def undo(self) -> int | None:
        """Returns the page that changed."""
        return self._step(self._undo, self._redo, 1)

    def redo(self) -> int | None:
        return self._step(self._redo, self._undo, 2)

    def _step(self, source: list, target: list, state: int) -> int | None:
        if not source:
            return None
        step = source.pop()
        target.append(step)
        self.pages[step[0]] = step[state]
        return step[0]
