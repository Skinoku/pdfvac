"""Changes a page's content stream in place: moves its images and removes text, leaving every other byte alone."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Callable

import pymupdf

_TOKEN = re.compile(rb"\s+|%[^\r\n]*|<<|>>|<[^>]*>|[\[\]{}]|\(|/[^\s()<>\[\]{}/%]*|[^\s()<>\[\]{}/%]+")
_PAREN = re.compile(rb"\\.|[()]", re.S)
_OPERAND = re.compile(rb"[-+.\d]|(?:true|false|null)$")
# most of a stream: numbers and an operator
_SIMPLE = re.compile(rb"\s*((?:[-+.\d]+\s+)*)([A-Za-z]+[01]?\*?|['\"])(?=[\s/\[(<%]|$)")
_WORDS = {b"true", b"false", b"null", b"ID"}
_INLINE_END = re.compile(rb"\sEI(?=\s|$)")

_PATH = {b"m", b"l", b"c", b"v", b"y", b"h", b"re"}
_PAINT = {b"S", b"s", b"f", b"F", b"f*", b"B", b"B*", b"b", b"b*", b"n"}
_LAST_WINS = {b"w", b"J", b"j", b"M", b"d", b"ri", b"i", b"CS", b"cs", b"SC", b"SCN", b"sc", b"scn", b"G", b"g",
              b"RG", b"rg", b"K", b"k", b"Tc", b"Tw", b"Tz", b"TL", b"Tf", b"Tr", b"Ts"}


def matrix(m: pymupdf.Matrix) -> str:
    return " ".join(f"{v:.6f}".rstrip("0").rstrip(".") for v in m)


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
        if start is None and (m := _SIMPLE.match(data, pos)) and m.group(2) not in _WORDS:
            pos = m.end()
            yield m.group(2), m.start(1), pos
            continue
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
        return data[:at.start] + b"q " + matrix(m).encode() + b" cm " + draw + b" Q" + data[at.end:]
    # a clip can only be left by closing the q it is in: close them all, draw, then set them up again
    close = b"Q " * len(at.state)
    alone = b"q " + matrix(change).encode() + b" cm " + b" ".join(at.state) + b" " + draw + b" Q "
    reopen = b" ".join(b"q " + s for s in at.state)
    return b"q " + data[:at.start] + close + alone + reopen + data[at.end:] + b" Q"


# --- text ----------------------------------------------------------------------------------

MAX_CONTENT = 5_000_000  # bytes; larger pages are mostly drawings and would take seconds
_POSITION = {b"Td", b"TD", b"T*", b"Tm"}
_SHOW = {b"Tj", b"TJ", b"'", b'"'}
_ESCAPE = re.compile(rb"\\([0-7]{1,3}|\r\n|.)", re.S)
_ESCAPES = {b"n": b"\n", b"r": b"\r", b"t": b"\t", b"b": b"\b", b"f": b"\f", b"\n": b"", b"\r": b"", b"\r\n": b""}


@dataclass
class Glyph:
    origin: pymupdf.Point
    visible: bool
    char: int = 0  # Unicode
    letter: pymupdf.Point | None = None  # of a mark: the origin of the letter it is on


def glyphs_at(origins) -> Callable[[Glyph], bool]:
    """Picks the glyphs at these places, within rounding, and the marks on them: extracted text has those elsewhere."""
    def cell(p) -> tuple[int, int]:
        return round(p[0] * 20), round(p[1] * 20)

    cells = {(x + i, y + j) for x, y in map(cell, origins) for i in (-1, 0, 1) for j in (-1, 0, 1)}
    return lambda g: cell(g.origin) in cells or g.letter is not None and cell(g.letter) in cells


class _Unsupported(Exception):
    pass


def _strings(src: bytes) -> list[bytes | float]:
    """The strings and numbers of a text-showing operator."""
    out: list[bytes | float] = []
    pos = 0
    while pos < len(src) and (m := _TOKEN.match(src, pos)):
        tok, pos = m.group(), m.end()
        if tok == b"(":
            start, depth = pos, 1
            while depth and (p := _PAREN.search(src, pos)):
                depth += {b"(": 1, b")": -1}.get(p.group(), 0)
                pos = p.end()
            out.append(_ESCAPE.sub(lambda e: bytes([int(e[1], 8) & 255]) if e[1][:1].isdigit() and e[1][:1] < b"8"
                                   else _ESCAPES.get(e[1], e[1]), src[start:pos - 1]))
        elif tok[:1] == b"<":
            digits = b"".join(tok[1:-1].split())
            out.append(bytes.fromhex((digits + b"0" * (len(digits) % 2)).decode()))
        elif re.match(rb"[-+.\d]", tok):
            out.append(float(tok))
    return out


def _code_lengths(page: pymupdf.Page) -> dict[bytes, int]:
    """Bytes per character of the page's fonts; those with other encodings are left out."""
    out = {}
    for _, _, kind, _, name, encoding, *_ in page.get_fonts():
        if kind == "Type0":
            if encoding == "Identity-H":
                out[name.encode()] = 2
        elif kind != "Type3":
            out[name.encode()] = 1
    return out


def page_glyphs(page: pymupdf.Page) -> list[Glyph]:
    """Everything the page writes, in order."""
    drawn = [(span, c) for span in page.get_texttrace() for c in span["chars"] if c[1] >= 0]  # -1: the rest of a ligature
    out = [Glyph(pymupdf.Point(c[2]), span["type"] != 3 and span["opacity"] > 0, c[0]) for span, c in drawn]
    marks = [unicodedata.category(chr(g.char)) == "Mn" for g in out]
    for i in (i for i, mark in enumerate(marks) if mark):
        # on either side: right-to-left text is written backwards
        near = [next((j for j in side if not marks[j]), None) for side in (range(i - 1, -1, -1), range(i + 1, len(out)))]
        em = drawn[i][0]["size"]  # letter spacing can part a mark from its letter
        near = [out[j].origin for j in near if j is not None
                and out[i].origin in pymupdf.Rect(drawn[j][1][3]) + (-em, -em, em, em)]
        out[i].letter = min(near, key=lambda p: abs(p - out[i].origin), default=None)
    return out


def _without(data: bytes, glyphs: list[Glyph], erased: list[bool], lengths: dict[bytes, int],
             view: pymupdf.Matrix) -> bytes:
    out: list[bytes] = []
    last = at = 0
    ctm, font, rise, leading = pymupdf.Matrix(1, 1), b"", 0.0, 0.0
    stack = []
    line = pymupdf.Matrix(1, 1)  # the text line matrix
    known = True  # the pen is where the line matrix says
    lost = dirty = False  # in what we write: the pen is not where it was | the line matrix differs

    def goto(g: Glyph) -> bytes:
        p = g.origin * ~view * ~ctm
        return matrix(pymupdf.Matrix(line.a, line.b, line.c, line.d, p.x - rise * line.c, p.y - rise * line.d)).encode() + b" Tm "

    for op, start, end in _operators(data):
        if op == b"q":
            stack.append((ctm, font, rise, leading))
        elif op == b"Q":
            if stack:
                ctm, font, rise, leading = stack.pop()
        elif op == b"cm":
            ctm = pymupdf.Matrix(*map(float, data[start:end].split()[:6])) * ctm
        elif op == b"BT":
            line, known, lost, dirty = pymupdf.Matrix(1, 1), True, False, False
        elif op == b"Tf":
            font = data[start:end].split()[0][1:]
        elif op == b"Ts":
            rise = float(data[start:end].split()[0])
        elif op == b"TL":
            leading = float(data[start:end].split()[0])
        elif op in _POSITION:
            v = [float(x) for x in data[start:end].split()[:-1]]
            if op != b"Tm" and dirty:
                out += [data[last:start], matrix(line).encode(), b" Tm "]
                last = start
            if op == b"Tm":
                line = pymupdf.Matrix(*v)
            else:
                leading = -v[1] if op == b"TD" else leading
                line = pymupdf.Matrix(1, 0, 0, 1, *(v or (0, -leading))) * line
            known, lost, dirty = True, False, False
        elif op in _SHOW:
            size = lengths.get(font)
            if not size:
                raise _Unsupported(font)
            items = _strings(data[start:end])
            before = b""
            if op in (b"'", b'"'):
                if op == b'"':
                    before = b"%.4f Tw %.4f Tc " % (items[0], items[1])
                    items = items[2:]
                if dirty:
                    before = matrix(line).encode() + b" Tm " + before
                before += b"T* "
                line = pymupdf.Matrix(1, 0, 0, 1, 0, -leading) * line
                known, lost, moved_line = True, False, dirty
                dirty = False
            else:
                moved_line = False
            codes = [i for i in items if isinstance(i, bytes)]
            if any(len(c) % size for c in codes):
                raise _Unsupported("odd string")
            count = sum(len(c) // size for c in codes)
            if at + count > len(glyphs):
                raise _Unsupported("fewer glyphs drawn than written")
            if count and known and not (items and isinstance(items[0], float)):
                want = pymupdf.Point(0, rise) * line * ctm * view
                if abs(want - glyphs[at].origin) > 0.5:
                    raise _Unsupported("glyphs drawn elsewhere")
            known = known and not count
            if any(erased[at:at + count]) or lost and count and isinstance(items[0], float):
                pieces, run, n = [before], [], at
                for item in items:
                    if isinstance(item, float):
                        if run:
                            run.append(b"%.4f" % item)
                        continue
                    for i in range(0, len(item), size):
                        if erased[n]:
                            if run:
                                pieces.append(b"[" + b" ".join(run) + b"] TJ ")
                            run = []
                        else:
                            if not run:
                                pieces.append(goto(glyphs[n]))
                            run.append(b"<" + item[i:i + size].hex().encode() + b">")
                        n += 1
                if run:
                    pieces.append(b"[" + b" ".join(run) + b"] TJ ")
                out += [data[last:start], *pieces]
                last = end
                lost = dirty = True
            elif lost and count:
                out += [data[last:start], goto(glyphs[at])]
                last = start
                lost, dirty = False, True
            elif moved_line:
                out += [data[last:start], matrix(pymupdf.Matrix(1, 0, 0, 1, 0, leading) * line).encode(), b" Tm "]
                last = start
            at += count
    if at != len(glyphs):
        raise _Unsupported("more glyphs drawn than written")  # by a form, for example
    return b"".join(out) + data[last:]


def erase_glyphs(page: pymupdf.Page, chosen: Callable[[Glyph], bool], view: pymupdf.Matrix) -> bool:
    """Removes the page's chosen glyphs; the others stay exactly where they are. False if the page is too
    unusual to do it safely. view: PDF space -> the one PyMuPDF reports text in."""
    data = page.read_contents()
    if len(data) > MAX_CONTENT:
        return False
    glyphs = page_glyphs(page)
    erased = [chosen(g) for g in glyphs]
    if any(erased):
        try:
            data = _without(data, glyphs, erased, _code_lengths(page), view)
        except (_Unsupported, ValueError, IndexError, TypeError):
            return False
        set_contents(page, data)
    return True


def set_contents(page: pymupdf.Page, data: bytes) -> None:
    """In a new stream: pages can share the old ones."""
    doc = page.parent
    xref = doc.get_new_xref()
    doc.update_object(xref, "<< >>")
    doc.update_stream(xref, data)
    doc.xref_set_key(page.xref, "Contents", f"{xref} 0 R")
