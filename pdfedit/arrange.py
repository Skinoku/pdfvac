"""Rearranging the pages of a document, with pages from other files.

The set of operations follows PDF Arranger (https://github.com/pdfarranger/pdfarranger, GPL-3.0).
"""
from __future__ import annotations

import os
import secrets
from dataclasses import dataclass, replace
from itertools import groupby
from pathlib import Path
from typing import Callable, Iterator

import pymupdf

from . import links

BLANK = -1


@dataclass(frozen=True)
class PageRef:
    source: int  # index in Arrangement.sources, or BLANK
    page: int = 0
    turn: int = 0  # degrees clockwise, on top of the page's own rotation
    size: tuple[float, float] = (0.0, 0.0)  # of a blank page


def parse_pages(spec: str, count: int) -> list[int]:
    """'1-3,7' -> [0, 1, 2, 6]; a range may run backwards. ValueError when a page does not exist."""
    out: list[int] = []
    for part in spec.split(","):
        first, dash, last = (s.strip() for s in part.partition("-"))
        a = int(first)
        b = int(last) if dash else a
        if not (1 <= a <= count and 1 <= b <= count):
            raise ValueError(part)
        out += range(a - 1, b) if a <= b else range(a - 1, b - 2, -1)
    return out


def open_source(path: Path) -> pymupdf.Document:
    doc = pymupdf.open(path)
    if doc.needs_pass:
        raise ValueError("password protected")
    if not doc.is_pdf:
        doc = pymupdf.open("pdf", doc.convert_to_pdf())
    return doc


class Arrangement:
    """A list of pages to be; source 0 is the document being arranged. Nothing is modified until it is applied."""

    def __init__(self, doc: pymupdf.Document):
        self.sources = [doc]
        self.pages = [PageRef(0, i) for i in range(len(doc))]
        self._undo: list[list[PageRef]] = []
        self._redo: list[list[PageRef]] = []

    @property
    def changed(self) -> bool:
        return self.pages != [PageRef(0, i) for i in range(len(self.sources[0]))]

    def _set(self, pages: list[PageRef]) -> None:
        if pages != self.pages:
            self._undo.append(self.pages)
            self._redo.clear()
            self.pages = pages

    def can_undo(self) -> bool:
        return bool(self._undo)

    def can_redo(self) -> bool:
        return bool(self._redo)

    def undo(self) -> None:
        if self._undo:
            self._redo.append(self.pages)
            self.pages = self._undo.pop()

    def redo(self) -> None:
        if self._redo:
            self._undo.append(self.pages)
            self.pages = self._redo.pop()

    # Operations take row numbers and return the rows to select afterwards.

    def move(self, rows: list[int], before: int) -> list[int]:
        moved = [self.pages[r] for r in sorted(rows)]
        at = before - sum(r < before for r in rows)
        rest = [p for r, p in enumerate(self.pages) if r not in set(rows)]
        self._set(rest[:at] + moved + rest[at:])
        return list(range(at, at + len(moved)))

    def rotate(self, rows: list[int], degrees: int) -> list[int]:
        chosen = set(rows)
        self._set([replace(p, turn=(p.turn + degrees) % 360) if r in chosen else p for r, p in enumerate(self.pages)])
        return rows

    def delete(self, rows: list[int]) -> list[int]:
        chosen = set(rows)
        self._set([p for r, p in enumerate(self.pages) if r not in chosen])
        return [min(min(rows), len(self.pages) - 1)] if rows and self.pages else []

    def duplicate(self, rows: list[int]) -> list[int]:
        chosen, out, new = set(rows), [], []
        for r, p in enumerate(self.pages):
            out.append(p)
            if r in chosen:
                new.append(len(out))
                out.append(p)
        self._set(out)
        return new

    def reverse(self, rows: list[int]) -> list[int]:
        pages = list(self.pages)
        for r, other in zip(sorted(rows), sorted(rows, reverse=True)):
            pages[r] = self.pages[other]
        self._set(pages)
        return rows

    def insert(self, refs: list[PageRef], at: int) -> list[int]:
        self._set(self.pages[:at] + refs + self.pages[at:])
        return list(range(at, at + len(refs)))

    def insert_blank(self, at: int) -> list[int]:
        near = self.pages[min(max(at - 1, 0), len(self.pages) - 1)] if self.pages else None
        return self.insert([PageRef(BLANK, size=self.size(near) if near else (595.0, 842.0))], at)

    def insert_document(self, doc: pymupdf.Document, pages: list[int], at: int) -> list[int]:
        self.sources.append(doc)
        return self.insert([PageRef(len(self.sources) - 1, p) for p in pages], at)

    # Pages as they will be

    def size(self, ref: PageRef) -> tuple[float, float]:
        """As displayed, pt."""
        w, h = ref.size if ref.source == BLANK else self.sources[ref.source][ref.page].rect[2:]
        return (h, w) if ref.turn % 180 else (w, h)

    def build(self, refs: list[PageRef]) -> pymupdf.Document:
        """A new document with these pages."""
        out = pymupdf.open()
        _add(out, refs, self.sources)
        return out


def apply(doc: pymupdf.Document, refs: list[PageRef], sources: list[pymupdf.Document]) -> None:
    """Rearranges the document in place, which keeps its outline, links and metadata."""
    if not refs:
        raise ValueError("a document needs at least one page")
    originals = {doc.page_xref(i): i for i in range(len(doc))}
    # select() drops the named destinations
    for pno in {r.page for r in refs if r.source == 0}:
        for xref, target, view in list(_own_links(doc[pno])):
            links.lead(doc, xref, target, view)
    for xref in doc.get_outline_xrefs():
        if found := links.destination(doc, {"xref": xref}):
            links.lead(doc, xref, *found)
    order: list[int] = []
    used: set[int] = set()
    for own, run in groupby(refs, lambda r: r.source == 0):
        if not own:
            run = list(run)
            order += range(len(doc), len(doc) + len(run))
            _append(doc, run, sources)
            continue
        for ref in run:
            if ref.page in used:
                doc.fullcopy_page(ref.page)  # select() would make both the same page
                order.append(len(doc) - 1)
            else:
                order.append(ref.page)
            used.add(ref.page)
    doc.select(order)
    _restore_links(doc, refs, [None, *sources[1:]])
    _retarget_links(doc, refs, originals)
    for i, ref in enumerate(refs):
        _turn(doc[i], ref)


def export(arrangement: Arrangement, refs: list[PageRef], path: Path, append: bool = False) -> None:
    """Writes the pages to a new file, or after the pages of an existing one."""
    if append:
        with open_source(path) as target:
            _add(target, refs, arrangement.sources)
            _write(target, path)
    else:
        _write(arrangement.build(refs), path)


def _write(doc: pymupdf.Document, path: Path) -> None:
    replace_file(path, doc.tobytes(garbage=4, deflate=True, use_objstms=1))


def replace_file(path: Path, data: bytes) -> None:
    """Writes the file all at once, keeping its permissions and any symbolic link to it."""
    path = path.resolve()
    partial = path.with_name(f".{secrets.token_hex(8)}.part")
    mode = path.stat().st_mode & 0o777 if path.exists() else None
    # created with the final permissions: a private file is never readable, not even while it is written;
    # O_EXCL: in a shared folder, never through a link someone else put there
    fd = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666 if mode is None else mode)
    try:
        with open(fd, "wb") as f:
            if mode is not None:
                partial.chmod(mode)
            f.write(data)
        partial.replace(path)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise


def _add(doc: pymupdf.Document, refs: list[PageRef], sources: list[pymupdf.Document]) -> None:
    """Adds the pages at the end, linked and turned."""
    first = len(doc)
    _append(doc, refs, sources)
    _restore_links(doc, refs, sources, first)
    for i, ref in enumerate(refs, first):
        _turn(doc[i], ref)


def _append(doc: pymupdf.Document, refs: list[PageRef], sources: list[pymupdf.Document]) -> None:
    i = 0
    while i < len(refs):
        ref, n = refs[i], 1
        if ref.source == BLANK:
            doc.new_page(width=ref.size[0], height=ref.size[1])
        else:
            # whole runs at once: faster
            while i + n < len(refs) and (refs[i + n].source, refs[i + n].page) == (ref.source, ref.page + n):
                n += 1
            doc.insert_pdf(sources[ref.source], from_page=ref.page, to_page=ref.page + n - 1)
        i += n


def _targets(refs: list[PageRef]) -> Callable[[int, int], int | None]:
    """(row, page of the same source) -> the row a link there should lead to: the copy of that page nearest to it."""
    runs, rows = [0] * len(refs), {}
    for i, ref in enumerate(refs):
        rows.setdefault((ref.source, ref.page), []).append(i)
        if i:
            last = refs[i - 1]
            runs[i] = runs[i - 1] + ((ref.source, ref.page) != (last.source, last.page + 1))
    return lambda i, page: min(rows.get((refs[i].source, page), []), key=lambda t: (runs[t] != runs[i], abs(t - i)),
                               default=None)


def _restore_links(doc: pymupdf.Document, refs: list[PageRef], sources: list[pymupdf.Document | None],
                   first: int = 0) -> None:
    """Redoes the internal links of the pages, which start at `first`: insert_pdf leaves out those between
    separate runs and the named ones, and misplaces those to pages rotated or sized differently.

    Pages without a source keep their own."""
    target_of = _targets(refs)
    for i, ref in enumerate(refs):
        source = None if ref.source == BLANK else sources[ref.source]
        if not source:
            continue
        page = doc[first + i]
        for link in page.get_links():
            if link["kind"] in links.INTERNAL:
                page.delete_link(link)
        for link in source[ref.page].get_links():
            found = links.destination(source, link) if link["kind"] in links.INTERNAL else None
            target = target_of(i, found[0]) if found else None
            if target is None:
                continue
            page.insert_link({"kind": pymupdf.LINK_GOTO, "from": links.for_link(page, link["from"]),
                              "page": first + target, "to": pymupdf.Point(0, 0)})
            links.lead(doc, page.annot_xrefs()[-1][0], first + target, found[1])


def _own_links(page: pymupdf.Page) -> Iterator[tuple[int, int, str]]:
    """(xref, page it leads to, view of it) of each internal link."""
    for link in page.get_links():
        if link["kind"] in links.INTERNAL and link["xref"] and (found := links.destination(page.parent, link)):
            yield link["xref"], *found


def _retarget_links(doc: pymupdf.Document, refs: list[PageRef], originals: dict[int, int]) -> None:
    """Makes the links of duplicated pages lead to the pages of the same copy.

    originals: page xref -> its old number."""
    target_of = _targets(refs)
    for i, ref in enumerate(refs):
        if ref.source != 0:
            continue
        for xref, page, view in list(_own_links(doc[i])):
            old = originals.get(doc.page_xref(page))
            target = None if old is None else target_of(i, old)
            if target not in (None, page):
                links.lead(doc, xref, target, view)


def _turn(page: pymupdf.Page, ref: PageRef) -> None:
    if ref.turn:
        page.set_rotation((page.rotation + ref.turn) % 360)
