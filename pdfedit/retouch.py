"""Erases, lifts and places parts of a page by area, whatever they are made of: pixels, lines or text."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Iterator

import cv2
import numpy as np
import pymupdf

from .areas import pdf_to_view
from .content import (MAX_CONTENT, PATH, Glyph, Walk, balanced, erased_others, matrix, operators, page_glyphs, renamed,
                      resources_used, set_contents, text_blocks)
from .erase import JPEG, erase_bilevel, erase_pixels, image_pixels, is_bilevel
from .writer import erase_text, own_resources, resources_dict

_FILLS = {b"f", b"F", b"f*", b"B", b"B*", b"b", b"b*"}
_STROKES = {b"S", b"s", b"B", b"B*", b"b", b"b*"}
_NUMBERED = re.compile(rb"/([^\s/<>\[\]()]+)\s*<<[^<>]*/MCID\s+\d+[^<>]*>>\s*BDC\b")
_REF = re.compile(r"(\d+) \d+ R\b")
_BLENDED = re.compile(r"/BM\b(?!\s*/(?:Normal|Compatible)\b)")
_MULTIPLY = ("ExtGState", "RtMultiply")
FAR = 20000.0  # pt; beyond any page
GRID = 64  # cells a side, to tell how much of a form or inline image an area covers
MAX_FORM_DEPTH = 6
MAX_REFS = 12  # followed for one value: damaged files can loop

Lookup = Callable[[str, str], "str | None"]


class Region:
    """An area bounded by closed rings; a ring inside another is a hole."""

    def __init__(self, rings):
        self.rings = [np.asarray(r, float).reshape(-1, 2) for r in rings]
        self.rings = [r for r in self.rings if len(r) >= 3]
        points = np.concatenate(self.rings) if self.rings else np.zeros((1, 2))
        self.box = pymupdf.Rect(*points.min(0), *points.max(0))

    @classmethod
    def rect(cls, x0: float, y0: float, x1: float, y1: float) -> Region:
        return cls([[(x0, y0), (x1, y0), (x1, y1), (x0, y1)]])

    def __mul__(self, m: pymupdf.Matrix) -> Region:
        return Region([_transform(r, m) for r in self.rings])

    def contains(self, points: np.ndarray) -> np.ndarray:
        x, y = points[:, :1], points[:, 1:]
        inside = np.zeros(len(points), bool)
        for ring in self.rings:
            ax, ay = ring.T
            bx, by = np.roll(ring, -1, 0).T
            crosses = (ay > y) != (by > y)
            with np.errstate(divide="ignore", invalid="ignore"):
                at = ax + (y - ay) * (bx - ax) / (by - ay)
            inside ^= (crosses & (x < at)).sum(1) % 2 == 1
        return inside

    def mask(self, to_pixels: pymupdf.Matrix, w: int, h: int) -> np.ndarray:
        out = np.zeros((h, w), np.uint8)
        rings = [np.clip(_transform(r, to_pixels) - 0.5, -1e6, 1e6) for r in self.rings]
        cv2.fillPoly(out, [np.round(r * 16).astype(np.int32) for r in rings], 1, shift=4)
        return out.astype(bool)


@dataclass
class Fragment:
    """Part of a page, to be drawn again. Its resources belong to the document it was lifted from."""
    content: bytes  # in the PDF space of the page it comes from
    resources: dict[tuple[str, str], str]
    view: pymupdf.Matrix  # that space -> the page as displayed
    region: Region  # where it was, on the page as displayed


@dataclass
class _Hit:
    """Something the page draws in the region."""
    op: bytes
    start: int
    end: int
    ctm: pymupdf.Matrix
    state: bytes
    whole: bool
    backdrop: bool = False  # the region is on it, but not on any of its edges
    image: int = 0
    mask: np.ndarray | None = None


def _transform(points: np.ndarray, m: pymupdf.Matrix) -> np.ndarray:
    return points @ np.array([[m.a, m.b], [m.c, m.d]]) + (m.e, m.f)


def _invertible(m: pymupdf.Matrix) -> bool:
    return abs(m.a * m.d - m.b * m.c) > 1e-12


# --- what the page draws -------------------------------------------------------------------


def _segments(walk: Walk) -> np.ndarray:
    """The path being painted, flattened: n x 2 points x 2 coordinates, in PDF space."""
    out: list[tuple] = []
    pen = first = (0.0, 0.0)
    for op, src in walk.path:
        v = [float(x) for x in src.split()[:-1]]
        if op == b"m":
            pen = first = (v[0], v[1])
        elif op == b"l":
            out.append((pen, (v[0], v[1])))
            pen = (v[0], v[1])
        elif op == b"h":
            out.append((pen, first))
            pen = first
        elif op == b"re":
            x, y, w, h = v
            corners = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
            out += zip(corners, corners[1:] + corners[:1])
            pen = first = corners[0]
        else:
            p = [(v[i], v[i + 1]) for i in range(0, len(v), 2)]
            a, b, c = p if op == b"c" else (pen, *p) if op == b"v" else (p[0], p[1], p[1])
            t = np.linspace(0, 1, 17)[:, None]
            curve = (1 - t) ** 3 * np.array(pen) + 3 * (1 - t) ** 2 * t * np.array(a) \
                + 3 * (1 - t) * t ** 2 * np.array(b) + t ** 3 * np.array(c)
            out += zip(map(tuple, curve), map(tuple, curve[1:]))
            pen = c
    return _transform(np.array(out, float).reshape(-1, 2), walk.ctm).reshape(-1, 2, 2)


def _along(segments: np.ndarray, aside: float) -> np.ndarray:
    """Points every half pt on the segments, or beside them."""
    out = []
    for a, b in segments:
        d = b - a
        length = float(np.hypot(*d))
        normal = np.array([-d[1], d[0]]) / length if length else np.zeros(2)
        t = np.linspace(0, 1, min(4000, int(length * 2) + 2))[:, None]
        out.append(a + t * d + aside * normal)
    return np.concatenate(out)


def _ends(segments: np.ndarray, half: float, cap: int, join: int, limit: float) -> np.ndarray:
    """The outermost points of a stroke's caps and joins."""
    out: list[np.ndarray] = []

    def arc(p: np.ndarray, d: np.ndarray, spread: float) -> None:
        for t in np.linspace(-spread, spread, 7):
            c, s = np.cos(t), np.sin(t)
            out.append(p + half * np.array([c * d[0] - s * d[1], s * d[0] + c * d[1]]))

    def corner(p: np.ndarray, d: np.ndarray, e: np.ndarray) -> None:
        tip = d - e
        size = float(np.hypot(*tip))  # twice the cosine of half the angle between the segments
        if size < 0.2:  # as between the chords of a curve: nothing sticks out
            return
        sine = max(0.0, 1 - size ** 2 / 4) ** 0.5
        if join == 1:
            arc(p, tip / size, np.arcsin(min(1.0, size / 2)))
        elif join == 0 and sine * limit >= 1:
            out.append(p + half / sine * tip / size)

    breaks = np.nonzero(np.abs(segments[1:, 0] - segments[:-1, 1]).max(1) > 1e-6)[0] + 1
    for line in np.split(segments, breaks):
        steps = line[:, 1] - line[:, 0]
        lengths = np.hypot(*steps.T)
        real = lengths > 1e-6
        if not real.any():
            if cap:
                arc(line[0, 0], np.array([1.0, 0.0]), np.pi)
            continue
        line, dirs = line[real], steps[real] / lengths[real, None]
        for i in range(1, len(line)):
            corner(line[i, 0], dirs[i - 1], dirs[i])
        if np.abs(line[-1, 1] - line[0, 0]).max() <= 1e-6:
            corner(line[0, 0], dirs[-1], dirs[0])
            continue
        for p, d in ((line[0, 0], -dirs[0]), (line[-1, 1], dirs[-1])):
            if cap == 1:
                arc(p, d, np.pi / 2)
            elif cap == 2:
                normal = np.array([-d[1], d[0]])
                out += [p + half * (d + normal), p + half * (d - normal)]
    return np.array(out).reshape(-1, 2)


def _path_hit(walk: Walk, op: bytes, region: Region) -> tuple[bool, bool] | None:
    """(whole, backdrop) when the painted path meets the region."""
    segments = _segments(walk)
    if not len(segments):
        return None
    half = 0.0
    if op in _STROKES:
        width = float((walk.value(b"w") or b"1 w").split()[0])
        m = walk.ctm
        half = width * abs(m.a * m.d - m.b * m.c) ** 0.5 / 2
    points = segments.reshape(-1, 2)
    (x0, y0), (x1, y1) = points.min(0) - half, points.max(0) + half
    box = region.box
    if x1 < box.x0 or x0 > box.x1 or y1 < box.y0 or y0 > box.y1:
        return None
    sides = [region.contains(_along(segments, aside)) for aside in ((0, 0.9 * half, -0.9 * half) if half else (0,))]
    if half:
        cap, join, limit = (float((walk.value(op) or default).split()[0])
                            for op, default in ((b"J", b"0"), (b"j", b"0"), (b"M", b"10")))
        sides.append(region.contains(_ends(segments, 0.9 * half, int(cap), int(join), limit)))
    if any(s.any() for s in sides):
        return all(s.all() for s in sides), False
    if op in _FILLS:
        corners = np.concatenate(region.rings)
        if ((corners >= (x0, y0)) & (corners <= (x1, y1))).all(1).any():
            return False, True
    return None


def _coverage(region: Region, ctm: pymupdf.Matrix, w: int, h: int) -> np.ndarray | None:
    """The pixels of an image the region covers, if any."""
    if not _invertible(ctm):
        return None
    if not (pymupdf.Rect(0, 0, 1, 1) * ctm).intersects(region.box + (-0.01, -0.01, 0.01, 0.01)):
        return None
    mask = region.mask(~(pymupdf.Matrix(1 / w, 0, 0, -1 / h, 0, 1) * ctm), w, h)
    return mask if mask.any() else None


def _lookup(doc: pymupdf.Document, holder: int, prefix: str) -> Lookup:
    def value(category: str, name: str) -> str | None:
        kind, val = doc.xref_get_key(holder, f"{prefix}{category}/{name}")
        return None if kind == "null" else val
    return value


def _page_lookup(page: pymupdf.Page) -> Lookup:
    return _lookup(page.parent, *resources_dict(page.parent, page.xref))


def _xobject(doc: pymupdf.Document, lookup: Lookup, src: bytes) -> tuple[int, str]:
    value = lookup("XObject", src.split()[0][1:].decode("latin-1")) or ""
    if not value.endswith(" 0 R"):
        return 0, ""
    xref = int(value.split()[0])
    return xref, doc.xref_get_key(xref, "Subtype")[1]


def _box(doc: pymupdf.Document, xref: int) -> pymupdf.Matrix:
    """Unit square -> a form's box, in the space it is drawn in."""
    x0, y0, x1, y1 = _numbers(doc, xref, "BBox")
    return pymupdf.Matrix(x1 - x0, 0, 0, y1 - y0, x0, y0) * _form_matrix(doc, xref)


def _numbers(doc: pymupdf.Document, xref: int, key: str) -> list[float]:
    """The numbers under a key; none if there is something else. Any of them may be a reference."""
    val = doc.xref_get_key(xref, key)[1]
    for _ in range(MAX_REFS):
        if not (ref := _REF.search(val)):
            break
        val = val[:ref.start()] + doc.xref_object(int(ref[1]), compressed=True) + val[ref.end():]
    try:
        return [float(v) for v in val.strip("[] ").split()]
    except ValueError:
        return []


def _size(doc: pymupdf.Document, xref: int) -> tuple[int, int]:
    (w,), (h,) = (_numbers(doc, xref, k) for k in ("Width", "Height"))
    return int(w), int(h)


def _form_matrix(doc: pymupdf.Document, xref: int) -> pymupdf.Matrix:
    return pymupdf.Matrix(*(_numbers(doc, xref, "Matrix") or (1, 0, 0, 1, 0, 0)))


def _hits(page: pymupdf.Page, data: bytes, region: Region) -> Iterator[_Hit]:
    """Everything but text."""
    doc, lookup = page.parent, _page_lookup(page)
    walk = Walk(data)
    inline = 0
    for op, start, end in walk:
        hit = None
        if op in _FILLS or op in _STROKES:
            if not walk.clip and (found := _path_hit(walk, op, region)):
                hit = _Hit(op, walk.path_start, end, walk.ctm, b"", *found)
        elif op == b"sh":
            hit = _Hit(op, start, end, walk.ctm, b"", False, True)
        elif op == b"BI":
            inline = start
        elif op == b"ID":
            mask = _coverage(region, walk.ctm, GRID, GRID)
            if mask is not None:
                hit = _Hit(op, inline, end, walk.ctm, b"", bool(mask.all()))
        elif op == b"Do":
            xref, kind = _xobject(doc, lookup, data[start:end])
            if kind == "/Image":
                w, h = _size(doc, xref)
                mask = _coverage(region, walk.ctm, w, h)
                if mask is not None:
                    hit = _Hit(op, start, end, walk.ctm, b"", bool(mask.all()), image=xref, mask=mask)
            elif kind == "/Form":
                mask = _coverage(region, _box(doc, xref) * walk.ctm, GRID, GRID)
                if mask is not None:
                    hit = _Hit(op, start, end, walk.ctm, b"", bool(mask.all()))
        if hit and _invertible(hit.ctm):
            hit.state = b" ".join(walk.state)
            yield hit


def _parts(hit: _Hit, data: bytes) -> tuple[bytes, bytes]:
    """What the drawing is made of, without the state operators that some producers put inside a path; and those."""
    src = data[hit.start:hit.end]
    if hit.op not in _FILLS | _STROKES:
        return src, b""
    drawing, state = [], []
    for op, start, end in operators(src):
        (drawing if op in PATH or op == hit.op else state).append(src[start:end])
    return (b" ".join(drawing), b" ".join(state) + b" ") if state else (src, b"")


def _clip(region: Region, ctm: pymupdf.Matrix, outside: bool) -> bytes:
    rings = [np.array([(-FAR, -FAR), (FAR, -FAR), (FAR, FAR), (-FAR, FAR)])] if outside else []
    out = []
    for ring in rings + region.rings:
        points = [f"{x:.5f} {y:.5f}" for x, y in _transform(ring, ~ctm)]
        out.append(f"{points[0]} m " + " ".join(f"{p} l" for p in points[1:]) + " h")
    return (" ".join(out) + " W* n ").encode()


# --- resources -----------------------------------------------------------------------------


def _add_resources(page: pymupdf.Page, data: bytes, resources: dict[tuple[str, str], str]) -> bytes:
    """Makes what a stream names available to the page; the stream, with other names where the page's differ."""
    doc = page.parent
    own_resources(doc, page)
    holder, prefix = resources_dict(doc, page.xref)
    lookup = _lookup(doc, holder, prefix)
    names = {}
    for (category, name), value in resources.items():
        has = lookup(category, name)
        if has == value:
            continue
        if has is not None:
            n = 1
            while (other := lookup(category, f"{name}x{n}")) not in (None, value):
                n += 1
            names[category, name] = f"{name}x{n}"
            if other == value:
                continue
        kind, val = doc.xref_get_key(holder, prefix + category)
        at, inner = (int(val.split()[0]), "") if kind == "xref" else (holder, f"{prefix}{category}/")
        doc.xref_set_key(at, inner + names.get((category, name), name), value)
    return renamed(data, names) if names else data


def _blends(doc: pymupdf.Document, xref: int, outer: Lookup, depth: int = 0) -> bool:
    """Whether anything in the form is blended with what is under it, other than by covering it."""
    if depth > MAX_FORM_DEPTH:
        return True
    kind, val = doc.xref_get_key(xref, "Resources")
    lookup = outer if kind == "null" else \
        _lookup(doc, *((int(val.split()[0]), "") if kind == "xref" else (xref, "Resources/")))
    for (category, _), value in resources_used(doc.xref_stream(xref) or b"", lookup).items():
        ref = int(value.split()[0]) if value.endswith(" 0 R") else 0
        if category == "ExtGState" and _BLENDED.search(doc.xref_object(ref) if ref else value):
            return True
        if category == "XObject" and ref and doc.xref_get_key(ref, "Subtype")[1] == "/Form" \
                and _blends(doc, ref, lookup, depth + 1):
            return True
    return False


def _unpackable(doc: pymupdf.Document, xref: int, walk: Walk, lookup: Lookup) -> bool:
    if any(doc.xref_get_key(xref, k)[0] != "null" for k in ("OC", "Ref")) or len(_numbers(doc, xref, "BBox")) != 4:
        return False
    if doc.xref_get_key(xref, "Group")[0] == "null":
        return True
    # a group is blended as one: its parts can only stand alone when nothing is blended
    knockout = doc.xref_get_key(xref, "Group/K")[1] == "true"
    return walk.value(b"gs") is None and not knockout and not _blends(doc, xref, lookup)


def _unpack_forms(page: pymupdf.Page) -> None:
    """Draws the content of form XObjects directly: scanners and OCR tools nest images and text in them."""
    doc = page.parent
    own_resources(doc, page)
    for _ in range(MAX_FORM_DEPTH):
        data, lookup = page.read_contents(), _page_lookup(page)
        walk = Walk(data)
        found = []
        size = len(data)
        for op, start, end in walk:
            if op != b"Do":
                continue
            xref, kind = _xobject(doc, lookup, data[start:end])
            if kind == "/Form" and _unpackable(doc, xref, walk, lookup):
                size += len(doc.xref_stream(xref) or b"")
                if size <= MAX_CONTENT:
                    found.append((start, end, xref))
        if not found:
            return
        out, last = [], 0
        for start, end, xref in found:
            inner = _NUMBERED.sub(rb"/\1 BMC", balanced(doc.xref_stream(xref) or b""))
            kind, val = doc.xref_get_key(xref, "Resources")
            if kind != "null":
                holder = (int(val.split()[0]), "") if kind == "xref" else (xref, "Resources/")
                inner = _add_resources(page, inner, resources_used(inner, _lookup(doc, *holder)))
            x0, y0, x1, y1 = _numbers(doc, xref, "BBox")
            out += [data[last:start], b"q ", matrix(_form_matrix(doc, xref)).encode(),
                    f" cm {x0} {y0} {x1 - x0} {y1 - y0} re W n\n".encode(), inner, b"Q"]
            last = end
        set_contents(page, b"".join(out) + data[last:])


# --- images --------------------------------------------------------------------------------


def _paper(px: np.ndarray, erased: np.ndarray) -> np.ndarray:
    """The colour of the paper around some pixels: white, unless what is light there has a tint."""
    ys, xs = np.nonzero(erased.any(1))[0], np.nonzero(erased.any(0))[0]
    margin = max(8, max(erased.shape) // 50)
    near = np.s_[max(0, ys[0] - margin):ys[-1] + margin + 1, max(0, xs[0] - margin):xs[-1] + margin + 1]
    around = px[near][~erased[near]]
    light = around[around.min(1) >= 180] if len(around) else around
    if len(light) < 0.2 * len(around) or not len(light):
        return np.full(px.shape[2], 255, np.uint8)
    return np.median(light, 0).astype(np.uint8)


def _copy(doc: pymupdf.Document, xref: int) -> int:
    new = doc.get_new_xref()
    doc.update_object(new, "<< >>")
    doc.xref_copy(xref, new)
    return new


def _erase_image(doc: pymupdf.Document, xref: int, mask: np.ndarray) -> int | None:
    """A copy of the image without those pixels: undo, and other pages, need the original."""
    if doc.xref_get_key(xref, "Mask")[0] == "array":
        return None
    for key in ("SMask", "Mask"):
        kind, val = doc.xref_get_key(xref, key)
        if kind == "xref":
            alpha = _copy(doc, int(val.split()[0]))
            size = _size(doc, alpha)
            part = cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool)
            done = erase_bilevel(doc, alpha, part) if key == "Mask" else \
                erase_pixels(doc, alpha, part, lambda px, _: 0)
            if not done:
                return None
            new = _copy(doc, xref)
            doc.xref_set_key(new, key, f"{alpha} 0 R")
            return new
    new = _copy(doc, xref)
    done = erase_bilevel(doc, new, mask) if is_bilevel(doc, new) else erase_pixels(doc, new, mask, _paper)
    return new if done else None


def _new_image(doc: pymupdf.Document, px: np.ndarray, header: str, jpeg: bool = False) -> int:
    xref = doc.get_new_xref()
    doc.update_object(xref, f"<< /Type /XObject /Subtype /Image {header} >>")
    if jpeg:
        doc.update_stream(xref, cv2.imencode(".jpg", px if px.shape[2] == 1 else px[:, :, ::-1], JPEG)[1].tobytes(),
                          compress=False)
        doc.xref_set_key(xref, "Filter", "/DCTDecode")
    else:
        doc.update_stream(xref, px.tobytes(), compress=True)
    return xref


def _crop_image(doc: pymupdf.Document, xref: int, mask: np.ndarray) -> tuple[int, pymupdf.Matrix, bool] | None:
    """Those pixels as an image of their own, its place in the unit square of the whole, and whether it is opaque."""
    if doc.xref_get_key(xref, "Mask")[0] != "null":
        return None
    h, w = mask.shape
    ys, xs = np.nonzero(mask.any(1))[0], np.nonzero(mask.any(0))[0]
    y0, y1, x0, x1 = ys[0], ys[-1] + 1, xs[0], xs[-1] + 1
    inside = mask[y0:y1, x0:x1]
    place = pymupdf.Matrix((x1 - x0) / w, 0, 0, (y1 - y0) / h, x0 / w, 1 - y1 / h)
    size = f"/Width {x1 - x0} /Height {y1 - y0}"
    if is_bilevel(doc, xref):
        data, stride = doc.xref_stream(xref), (w + 7) // 8
        if data is None or len(data) < stride * h:
            return None
        bits = np.unpackbits(np.frombuffer(data, np.uint8, stride * h).reshape(h, stride)[y0:y1], axis=1)[:, x0:x1]
        kind, decode = doc.xref_get_key(xref, "Decode")
        blank = 0 if decode.replace(" ", "").startswith("[1") else 1
        stencil = doc.xref_get_key(xref, "ImageMask")[1] == "true"
        header = f"{size} /BitsPerComponent 1 " + ("/ImageMask true" if stencil else "/ColorSpace /DeviceGray") \
            + (f" /Decode {decode}" if kind == "array" else "")
        return _new_image(doc, np.packbits(np.where(inside, bits, blank), axis=1), header), place, not stencil
    px = image_pixels(doc, xref)
    if px is None or px.shape[:2] != mask.shape:
        return None
    header = f"{size} /BitsPerComponent 8 /ColorSpace /{'DeviceGray' if px.shape[2] == 1 else 'DeviceRGB'}"
    kind, val = doc.xref_get_key(xref, "SMask")
    part = px[y0:y1, x0:x1].copy()
    if kind == "xref":
        alpha = image_pixels(doc, int(val.split()[0]))
        if alpha is None or alpha.shape[2] != 1:
            return None
        alpha = cv2.resize(alpha, (w, h))[y0:y1, x0:x1] * inside
        soft = _new_image(doc, alpha, f"{size} /BitsPerComponent 8 /ColorSpace /DeviceGray")
        header += f" /SMask {soft} 0 R"
    else:
        # tinted paper would show wherever the piece is put
        paper = _paper(px, mask).astype(float)
        part = np.clip(part * (255 / paper) + 0.5, 0, 255).astype(np.uint8)
        part[~inside] = 255
    jpeg = "DCTDecode" in doc.xref_get_key(xref, "Filter")[1]
    return _new_image(doc, part, header, jpeg), place, kind != "xref"


# --- operations ----------------------------------------------------------------------------


def _chosen(page: pymupdf.Page, region: Region) -> Callable[[Glyph], bool]:
    """The letters whose middle is in the region (in PDF space)."""
    back = ~pdf_to_view(page, 0)

    def inside(g: Glyph) -> bool:
        p = g.middle * back
        return p in region.box and bool(region.contains(np.array([[p.x, p.y]]))[0])
    return inside


def _erase_letters(page: pymupdf.Page, chosen: Callable[[Glyph], bool]) -> bool:
    before = page_glyphs(page)
    own = [g for g in before if chosen(g)]
    if not own:
        return False
    bands = [pymupdf.Rect(g.middle, g.middle) + (-0.2, -0.2, 0.2, 0.2) for g in own]
    if not erase_text(page, chosen, bands) and erased_others(before, page_glyphs(page), chosen):
        raise ValueError("the text here can't be erased without losing other text")
    return True


def _erase(page: pymupdf.Page, region: Region, backdrops: bool) -> bool:
    doc = page.parent
    done = _erase_letters(page, _chosen(page, region))
    data = page.read_contents()
    out, last = [], 0
    resources: dict[tuple[str, str], str] = {}
    for hit in _hits(page, data, region):
        if hit.backdrop and not backdrops:
            continue
        src, state = _parts(hit, data)
        out += [data[last:hit.start], state]
        last = hit.end
        if hit.whole:
            continue
        if hit.image and (new := _erase_image(doc, hit.image, hit.mask)):
            resources["XObject", f"Rt{new}"] = f"{new} 0 R"
            out.append(f"/Rt{new} Do".encode())
        else:
            out += [b"q ", _clip(region, hit.ctm, outside=True), src, b" Q"]
    if out:
        set_contents(page, _add_resources(page, b"".join(out) + data[last:], resources))
    return done or bool(out)


def _lift(page: pymupdf.Page, region: Region) -> tuple[bytes, dict[tuple[str, str], str]]:
    doc, data = page.parent, page.read_contents()
    parts: list[bytes] = []
    made: dict[tuple[str, str], str] = {}
    for hit in _hits(page, data, region):
        if hit.backdrop:
            continue
        src, _ = _parts(hit, data)
        crop = _crop_image(doc, hit.image, hit.mask) if hit.image and not hit.whole else None
        if crop:
            new, place, opaque = crop
            made["XObject", f"Rt{new}"] = f"{new} 0 R"
            src = f"{matrix(place)} cm /Rt{new} Do".encode()
            if opaque:  # its white margins must not hide what it is put on
                made[_MULTIPLY] = "<</BM/Multiply>>"
                src = b"/" + _MULTIPLY[1].encode() + b" gs " + src
        elif not hit.whole:
            src = _clip(region, hit.ctm, outside=False) + src
        parts.append(b"q " + hit.state + b" " + src + b" Q")
    parts += text_blocks(page, _chosen(page, region), pdf_to_view(page, 0))
    content = b"\n".join(parts)
    lookup = _page_lookup(page)
    return content, resources_used(content, lambda c, n: made.get((c, n)) or lookup(c, n))


def erase(page: pymupdf.Page, region: Region) -> bool:
    """region: on the page as displayed. False when nothing is there."""
    _unpack_forms(page)
    return _erase(page, region * ~pdf_to_view(page), backdrops=True)


def lift(page: pymupdf.Page, region: Region, remove: bool = False) -> Fragment | None:
    """A copy of what is in the region, except fills that extend beyond it on every side; or that itself."""
    _unpack_forms(page)
    view = pdf_to_view(page)
    inner = region * ~view
    content, resources = _lift(page, inner)
    if not content:
        return None
    if remove:
        _erase(page, inner, backdrops=False)
    return Fragment(content, resources, view, region)


def place(page: pymupdf.Page, fragment: Fragment, dx: float, dy: float) -> None:
    """Draws the fragment on top of the page, shifted (as displayed) from where it was."""
    content = _add_resources(page, fragment.content, fragment.resources)
    shift = fragment.view * pymupdf.Matrix(1, 0, 0, 1, dx, dy) * ~pdf_to_view(page)
    set_contents(page, balanced(page.read_contents()) + b"q " + matrix(shift).encode() + b" cm\n" + content + b"\nQ\n")


def mark_at(page: pymupdf.Page, x: float, y: float, reach: float = 2.0) -> Region | None:
    """The outline of the connected ink at, or next to, a point of the page as displayed."""
    zoom = min(3.0, (2e7 / (page.rect.width * page.rect.height)) ** 0.5)
    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False, annots=False)
    px = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.stride)[:, :pix.w * 3].reshape(pix.h, pix.w, 3)
    paper = np.median(px[::8, ::8].reshape(-1, 3), 0)
    ink = (np.abs(px.astype(np.int16) - paper.astype(np.int16)).max(2) > 48).astype(np.uint8)
    labels = cv2.connectedComponents(ink, connectivity=8)[1]
    ys, xs = np.nonzero(ink)
    if not len(xs):
        return None
    away = (xs + 0.5 - x * zoom) ** 2 + (ys + 0.5 - y * zoom) ** 2
    near = int(away.argmin())
    if away[near] > (reach * zoom) ** 2:
        return None
    mark = (labels == labels[ys[near], xs[near]]).astype(np.uint8)
    mark = cv2.copyMakeBorder(mark, 4, 4, 4, 4, cv2.BORDER_CONSTANT)
    mark = cv2.dilate(mark, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    rings = cv2.findContours(mark, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)[0]
    return Region([(cv2.approxPolyDP(r, 0.7, True).reshape(-1, 2) - 4 + 0.5) / zoom for r in rings])
