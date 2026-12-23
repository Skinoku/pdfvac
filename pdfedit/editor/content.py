"""Finds the images drawn by a page's content stream, with the graphics state around them."""
from __future__ import annotations

import re
from dataclasses import dataclass

import pymupdf

from ..writer import _matrix

_TOKEN = re.compile(rb"\s+|%[^\r\n]*|<<|>>|<[^>]*>|[\[\]{}]|\(|/[^\s()<>\[\]{}/%]*|[^\s()<>\[\]{}/%]+")
_PAREN = re.compile(rb"\\.|[()]", re.S)
_OPERAND = re.compile(rb"[-+.\d]|(?:true|false|null)$")
_INLINE_END = re.compile(rb"\sEI(?=\s|$)")

_PATH = {b"m", b"l", b"c", b"v", b"y", b"h", b"re"}
_PAINT = {b"S", b"s", b"f", b"F", b"f*", b"B", b"B*", b"b", b"b*", b"n"}
_LAST_WINS = {b"w", b"J", b"j", b"M", b"d", b"ri", b"i", b"CS", b"cs", b"SC", b"SCN", b"sc", b"scn", b"G", b"g",
              b"RG", b"rg", b"K", b"k", b"Tc", b"Tw", b"Tz", b"TL", b"Tf", b"Tr", b"Ts"}


@dataclass
class Placement:
    start: int
    end: int
    ctm: pymupdf.Matrix  # image's unit square -> PDF space
    state: list[bytes]  # what set up the graphics state at each open q, outermost first
    clipped: bool


def _operators(data: bytes):
    """Yields (operator, start of its operands, end)."""
    pos, start = 0, None
    while pos < len(data):
        m = _TOKEN.match(data, pos)
        if not m:
            pos += 1
            continue
        tok, begin, pos = m.group(), pos, m.end()
        if tok.isspace() or tok[:1] == b"%":
            continue
        start = begin if start is None else start
        if tok == b"(":
            depth = 1
            while depth and (p := _PAREN.search(data, pos)):
                depth += {b"(": 1, b")": -1}.get(p.group(), 0)
                pos = p.end()
            if depth:
                return
        elif tok[:1] not in b"/<>[]{}" and not _OPERAND.match(tok):
            if tok == b"ID":
                end = _INLINE_END.search(data, pos)
                pos = end.end() if end else len(data)
            yield tok, start, pos
            start = None


def placements(data: bytes, names: tuple[str, ...]) -> list[Placement]:
    """Every time the stream itself draws one of these XObjects."""
    wanted = {n.encode() for n in names}
    out = []
    levels: list[list[tuple[bytes, bytes]]] = [[]]
    ctms = [pymupdf.Matrix(1, 1)]
    path = clip = b""
    for op, start, end in _operators(data):
        src = data[start:end]
        if op == b"q":
            levels.append([])
            ctms.append(ctms[-1])
        elif op == b"Q":
            if len(levels) > 1:
                levels.pop()
                ctms.pop()
        elif op == b"cm":
            levels[-1].append((op, src))
            ctms[-1] = pymupdf.Matrix(*map(float, src.split()[:6])) * ctms[-1]
        elif op in _PATH:
            path += src + b" "
        elif op in (b"W", b"W*"):
            clip = op
        elif op in _PAINT:
            if clip:
                levels[-1].append((b"W", path + clip + b" n"))
            path = clip = b""
        elif op in _LAST_WINS:
            levels[-1] = [e for e in levels[-1] if e[0] != op] + [(op, src)]
        elif op == b"gs":
            levels[-1] = [e for e in levels[-1] if e != (op, src)] + [(op, src)]
        elif op == b"Do" and src.split()[0][1:] in wanted:
            out.append(Placement(start, end, ctms[-1], [b" ".join(s for _, s in lv) for lv in levels],
                                 any(o == b"W" for lv in levels for o, _ in lv)))
    return out


def moved(data: bytes, at: Placement, change: pymupdf.Matrix) -> bytes:
    """The stream with that image, and what crops it, transformed by change (in PDF space)."""
    draw = data[at.start:at.end]
    if not at.clipped:
        m = at.ctm * change * ~at.ctm
        return data[:at.start] + b"q " + _matrix(m).encode() + b" cm " + draw + b" Q" + data[at.end:]
    # a clip can only be left by closing the q it is in: close them all, draw, then set them up again
    close = b"Q " * len(at.state)
    alone = b"q " + _matrix(change).encode() + b" cm " + b" ".join(at.state) + b" " + draw + b" Q "
    reopen = b" ".join(b"q " + s for s in at.state)
    return b"q " + data[:at.start] + close + alone + reopen + data[at.end:] + b" Q"
