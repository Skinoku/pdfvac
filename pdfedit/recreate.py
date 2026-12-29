"""Rebuilds fonts that aren't installed from their scanned glyphs, as complete, embeddable TrueType files."""
from __future__ import annotations

import atexit
import functools
import hashlib
import io
import shutil
import statistics
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.boundsPen import BoundsPen
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.recordingPen import DecomposingRecordingPen, RecordingPen
from fontTools.pens.transformPen import TransformPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont

from . import match
from .fonts import FontFace, font_file, metrics
from .glyphs import ASCENT, EM, WIDTH, GlyphSet, Shape, _center, _centroid, set_distance
from .model import PageLayout, UnknownFont

PREFIX = "ScanFont"
UPEM = 1000
FINE = 4  # contours are traced on a finer grid than the averages
UNIT = UPEM / (EM * FINE)
TOLERANCE = 3.0  # font units
RIDGE_GAIN = 10.0
STRAY = 60  # font units a letter may sit above or below where the donor has it
SAME_FONT = 5.0  # outline distance under which two groups of glyphs are one font

# what an edit may need beyond the scanned characters
CHARSET = [*range(0x20, 0x7F), *range(0xA0, 0x180), 0x2013, 0x2014, 0x2018, 0x2019, 0x201A, 0x201C, 0x201D, 0x201E,
           0x2020, 0x2022, 0x2026, 0x2030, 0x2039, 0x203A, 0x20AC, 0x2122, 0x2212]


@functools.lru_cache(maxsize=1)
def _session_dir() -> Path:
    path = Path(tempfile.mkdtemp(prefix="pdfedit-fonts-"))
    atexit.register(shutil.rmtree, path, ignore_errors=True)
    return path


def load_face(data: bytes) -> FontFace:
    """Makes a recreated font (e.g. read back from a PDF) usable like an installed one."""
    font = TTFont(io.BytesIO(data))
    name = font["name"].getDebugName
    ps = name(6)
    path = _session_dir() / f"{hashlib.sha256(data).hexdigest()}.ttf"  # the name comes from the PDF: it could be a path
    if not path.exists():
        path.write_bytes(data)
    style = font["OS/2"].fsSelection
    return FontFace(name(1), bool(style & 32), bool(style & 1), str(path), ps=ps, recreated=True)


# --- outlines ------------------------------------------------------------------------------


def _spline_basis(t: np.ndarray, m: int, closed: bool) -> np.ndarray:
    """Weights of a TrueType curve's points at parameters t in [0, m], one off-curve point per unit.

    Columns: the m off-curve points, then (open curves) the first and last on-curve point."""
    j = np.minimum(t.astype(int), m - 1)
    u = t - j
    a = np.zeros((len(t), m + 2))
    r = np.arange(len(t))
    a[r, j] += 2 * u * (1 - u)
    for side, w in ((-1, (1 - u) ** 2), (1, u ** 2)):
        n = j + side
        edge = np.zeros(len(t), bool) if closed else (n < 0) | (n >= m)
        a[r[edge], np.where(n[edge] < 0, m, m + 1)] += w[edge]
        ok = ~edge
        a[r[ok], j[ok]] += w[ok] / 2
        a[r[ok], n[ok] % m] += w[ok] / 2
    return a


def _fit(pts: np.ndarray, closed: bool) -> np.ndarray:
    """Fewest off-curve points whose curve follows pts; none for a straight segment."""
    p = np.vstack([pts, pts[:1]]) if closed else pts
    arc = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    if not closed:
        chord = p[0] + (arc / arc[-1])[:, None] * (p[-1] - p[0])
        if np.abs(p - chord).max() <= TOLERANCE:
            return np.empty((0, 2))
    best = None
    for m in range(4 if closed else 1, 17):
        if len(p) < m + 3:
            break
        a = _spline_basis(arc / arc[-1] * m, m, closed)
        target = p if closed else p - a[:, m:] @ p[[0, -1]]
        best = np.linalg.lstsq(a[:, :m], target, rcond=None)[0]
        if np.hypot(*(a[:, :m] @ best - target).T).max() <= TOLERANCE:
            break
    lo, hi = p.min(axis=0), p.max(axis=0)
    slack = 0.3 * (hi - lo).max() + TOLERANCE
    if best is None or (best < lo - slack).any() or (best > hi + slack).any():  # too few points to fit
        inner = p[:-1] if closed else p[1:-1]
        return inner[::max(1, len(inner) // 8)]
    return best


def _corners(p: np.ndarray) -> list[int]:
    n, d = len(p), max(3, round(20 / UNIT))
    if n < 4 * d:
        d = max(2, n // 8)
    a, b = p - np.roll(p, d, axis=0), np.roll(p, -d, axis=0) - p
    turn = np.abs(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(axis=1)))
    out: list[int] = []
    for i in np.argsort(-turn):
        if turn[i] < np.radians(50):
            break
        if all(min(abs(i - j), n - abs(i - j)) > d for j in out):
            out.append(int(i))
    return sorted(out)


def _deblur(a: np.ndarray, sigma: float, rounds: int) -> np.ndarray:
    """Richardson-Lucy deconvolution: brings back the hairlines the scanner smeared out."""
    a = np.maximum(a.astype(np.float32), 0) / 255
    out = a + 1e-3
    for _ in range(rounds):
        out *= cv2.GaussianBlur(a / (cv2.GaussianBlur(out, (0, 0), sigma) + 1e-3), (0, 0), sigma)
    return np.clip(out, 0, 1) * 255


def _ridges(a: np.ndarray) -> np.ndarray:
    """Extra darkness along hairlines too faint to reach the ink threshold. A stroke's edge is
    where the curvature changes sign, so thick strokes keep their outline."""
    a = cv2.GaussianBlur(a.astype(np.float32), (0, 0), 1.5)
    xx, yy, xy = (cv2.Sobel(a, cv2.CV_32F, *d, ksize=3) / s for d, s in (((2, 0), 4), ((0, 2), 4), ((1, 1), 4)))
    bend = np.sqrt(((xx - yy) / 2) ** 2 + xy ** 2) - (xx + yy) / 2
    return RIDGE_GAIN * np.maximum(bend, 0) * (a > 40)


def _trace(shape: Shape, blur: float) -> RecordingPen:
    """The character's outline in font units, x measured from its ink centroid."""
    # averaging left little noise to amplify, except in characters seen once or twice
    pen = RecordingPen()
    rows, cols = np.nonzero(shape.mean > 40)
    if not len(rows):
        return pen
    y0, x0 = max(0, rows.min() - 12), max(0, cols.min() - 12)
    mean = shape.mean[y0:rows.max() + 13, x0:cols.max() + 13]
    a = _deblur(mean, max(blur, 2.0), 12 if shape.count >= 4 else 6)
    a = cv2.GaussianBlur(a, (0, 0), 1.0) + _ridges(mean)
    a = cv2.resize(a, None, fx=FINE, fy=FINE, interpolation=cv2.INTER_CUBIC)
    contours, _ = cv2.findContours((a > 127).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    contours = [c[:, 0, :].astype(float) + (x0 * FINE, y0 * FINE) for c in contours if cv2.contourArea(c) * UNIT ** 2 > 150]
    for c in contours:
        c = (c + 2 * np.roll(c, 1, axis=0) + np.roll(c, 2, axis=0)) / 4  # pixel stairs
        p = np.column_stack([(c[:, 0] + 0.5 - (WIDTH / 2 + 0.5) * FINE) * UNIT, ((ASCENT + 0.5) * FINE - c[:, 1] - 0.5) * UNIT])
        corners = _corners(p)
        if not corners:
            pen.qCurveTo(*map(tuple, _fit(p, True)), None)
            pen.closePath()
            continue
        pen.moveTo(tuple(p[corners[0]]))
        for i, j in zip(corners, corners[1:] + [corners[0] + len(p)]):
            off = _fit(p[np.arange(i, j + 1) % len(p)], False)
            end = tuple(p[j % len(p)])
            pen.qCurveTo(*map(tuple, off), end) if len(off) else pen.lineTo(end)
        pen.closePath()
    return pen


# --- spacing -------------------------------------------------------------------------------


def _bearings(gs: GlyphSet, guess: dict[str, tuple[float, float]]) -> dict[str, tuple[float, float]]:
    """(origin to ink centroid, centroid to the next origin) of every character, in em, that
    reproduce the distances between neighbours in the scan."""
    chars = sorted(guess)
    index = {ch: i for i, ch in enumerate(chars)}
    pairs: dict[tuple[str, str], list[float]] = {}
    for a, b, step in gs.steps:
        if a in index and b in index:
            pairs.setdefault((a, b), []).append(step)
    n = len(chars)
    rows, rhs = [], []

    def equation(cols: tuple[int, ...], value: float, weight: float) -> None:
        row = np.zeros(2 * n)
        row[list(cols)] = weight
        rows.append(row)
        rhs.append(weight * value)

    for (a, b), steps in pairs.items():
        equation((n + index[a], index[b]), statistics.median(steps), min(len(steps), 4) ** 0.5)
    # only sums are observed: the look-alike font tells how to share them out
    for ch, i in index.items():
        equation((i,), guess[ch][0], 0.15)
        equation((n + i,), guess[ch][1], 0.15)
    x = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)[0]
    return {ch: (float(x[i]), float(x[n + i])) for ch, i in index.items()}


# --- font file -----------------------------------------------------------------------------


class _Donor:
    """Glyphs of the closest installed font, in this font's units."""

    def __init__(self, face: FontFace, size: float):
        path, index = font_file(face)
        self.font = TTFont(path, fontNumber=index)
        self.m = metrics(face)
        self.k = UPEM / self.m.upem * size
        self.em = UPEM * size
        self.glyphs = self.font.getGlyphSet()
        self.order = self.font.getGlyphOrder()

    def __contains__(self, ch: str) -> bool:
        return self.m.gid(ch) > 0

    def advance(self, ch: str) -> float:
        return self.m.advances[self.m.gid(ch)] * self.k

    def outline(self, ch: str) -> RecordingPen:
        raw = DecomposingRecordingPen(self.glyphs)
        self.glyphs[self.order[self.m.gid(ch)]].draw(raw)
        out = RecordingPen()
        raw.replay(TransformPen(Cu2QuPen(out, 1.0 / self.k), (self.k, 0, 0, self.k, 0, 0)))
        return out


def _bounds(pen: RecordingPen) -> tuple[float, float, float, float] | None:
    b = BoundsPen(None)
    pen.replay(b)
    return b.bounds


def _contours(pen: RecordingPen) -> list[RecordingPen]:
    out: list[RecordingPen] = []
    cur = RecordingPen()
    for op in pen.value:
        cur.value.append(op)
        if op[0] in ("closePath", "endPath"):
            out.append(cur)
            cur = RecordingPen()
    return out


def _accented(ch: str, own: dict[str, tuple[RecordingPen, float]], donor: _Donor) -> tuple[RecordingPen, float] | None:
    """A scanned letter with the donor's mark above it, for accents the scan doesn't contain."""
    parts = unicodedata.normalize("NFD", ch)
    if len(parts) != 2 or parts[0] not in own or ch not in donor or unicodedata.combining(parts[1]) != 230:
        return None
    base, adv = own[parts[0]]
    letter = _contours(base)
    top = _bounds(donor.outline("\u0131" if parts[0] in "ij" and "\u0131" in donor else parts[0]))
    if parts[0] in "ij":
        letter = [c for c in letter if (b := _bounds(c)) and b[1] < 0.9 * donor.m.x_height * donor.em]
    marks = [c for c in _contours(donor.outline(ch)) if top and (b := _bounds(c)) and b[1] > top[3] - 15]
    boxes = [b for c in letter if (b := _bounds(c))]
    if not marks or not boxes:
        return None
    dx = (min(b[0] for b in boxes) + max(b[2] for b in boxes)) / 2 - (top[0] + top[2]) / 2
    dy = max(b[3] for b in boxes) - top[3]
    out = RecordingPen()
    for c in letter:
        c.replay(out)
    for c in marks:
        c.replay(TransformPen(out, (1, 0, 0, 1, dx, dy)))
    return out, adv


def _settle(traced: dict[str, RecordingPen], gs: GlyphSet, donor: _Donor) -> None:
    """Letters seen on one badly measured line can end up off the baseline: moves or drops them."""
    boxes = {ch: (_bounds(pen), _bounds(donor.outline(ch))) for ch, pen in traced.items() if ch.isalpha() and ch in donor}
    boxes = {ch: (b, d) for ch, (b, d) in boxes.items() if b and d}
    if len(boxes) < 5:
        return
    shift = {ch: (b[1] + b[3] - d[1] - d[3]) / 2 for ch, (b, d) in boxes.items()}
    usual = statistics.median(shift.values())
    for ch, (b, d) in boxes.items():
        if abs(shift[ch] - usual) <= STRAY:
            continue
        if abs((b[3] - b[1]) / (d[3] - d[1]) - 1) < 0.15:
            moved = RecordingPen()
            traced[ch].replay(TransformPen(moved, (1, 0, 0, 1, 0, usual - shift[ch])))
            traced[ch] = moved
        elif gs.shapes[ch].count < 3:
            del traced[ch]


def build(gs: GlyphSet, face: FontFace, family: str, size: float = 1.0, blur: float = 2.5) -> bytes:
    """A font with the scanned glyphs, completed from `face`, the closest installed font, at `size`."""
    donor = _Donor(face, size)
    traced, guess = {}, {}
    for ch, shape in gs.shapes.items():
        pen = _trace(shape, blur)
        if not (b := _bounds(pen)):
            continue
        traced[ch] = pen
        d = _bounds(donor.outline(ch)) if ch in donor else None
        lsb, rsb = (d[0], donor.advance(ch) - d[2]) if d else (50, 50)
        guess[ch] = (lsb - b[0]) / UPEM, (b[2] + rsb) / UPEM
    _settle(traced, gs, donor)
    guess = {ch: g for ch, g in guess.items() if ch in traced}
    own: dict[str, tuple[RecordingPen, float]] = {}
    for ch, (left, right) in (_bearings(gs, guess) if guess else {}).items():
        pen = RecordingPen()
        traced[ch].replay(TransformPen(pen, (1, 0, 0, 1, left * UPEM, 0)))
        own[ch] = pen, max((left + right) * UPEM, 1.0)
    drawn = dict(own)
    for ch in map(chr, CHARSET):
        if ch not in drawn:
            if made := _accented(ch, own, donor):
                drawn[ch] = made
            elif ch in donor:
                drawn[ch] = donor.outline(ch), donor.advance(ch)

    glyphs, widths, cmap = {}, {}, {}
    notdef = TTGlyphPen(None)
    for x0, y0, x1, y1 in ((50, 0, 450, 700), (100, 50, 400, 650)):
        pts = [(x0, y0), (x0, y1), (x1, y1), (x1, y0)]
        pts = pts if x0 == 50 else pts[::-1]
        notdef.moveTo(pts[0])
        for p in pts[1:]:
            notdef.lineTo(p)
        notdef.closePath()
    glyphs[".notdef"], widths[".notdef"] = notdef.glyph(), 500
    for ch, (pen, adv) in sorted(drawn.items()):
        name = f"uni{ord(ch):04X}" if ord(ch) < 0x10000 else f"u{ord(ch):X}"
        tt = TTGlyphPen(None)
        pen.replay(tt)
        glyphs[name], widths[name], cmap[ord(ch)] = tt.glyph(), round(adv), name

    style = " ".join(w for w, on in (("Bold", face.bold), ("Italic", face.italic)) if on) or "Regular"
    fb = FontBuilder(UPEM, isTTF=True)
    fb.setupGlyphOrder(list(glyphs))
    fb.setupCharacterMap(cmap)
    fb.setupGlyf(glyphs)
    glyf = fb.font["glyf"]
    for g in glyphs.values():
        g.recalcBounds(glyf)
    fb.setupHorizontalMetrics({n: (w, getattr(glyphs[n], "xMin", 0)) for n, w in widths.items()})
    asc, desc = round(donor.m.ascent * donor.em), round(donor.m.descent * donor.em)
    fb.setupHorizontalHeader(ascent=asc, descent=desc)
    fb.setupNameTable({"familyName": family, "styleName": style, "uniqueFontIdentifier": f"{family} {style}",
                       "fullName": f"{family} {style}", "version": "Version 1.000",
                       "psName": f"{family.replace(' ', '-')}-{style.replace(' ', '')}"})
    selection = (32 if face.bold else 0) | (1 if face.italic else 0) or 64
    fb.setupOS2(sTypoAscender=asc, sTypoDescender=desc, usWinAscent=max(asc, 0), usWinDescent=max(-desc, 0),
                sxHeight=round(donor.m.x_height * donor.em), sCapHeight=round(donor.m.cap_height * donor.em),
                usWeightClass=700 if face.bold else 400, fsSelection=selection, fsType=0)
    fb.setupPost(italicAngle=donor.m.italic_angle, isFixedPitch=int(face.monospace))
    fb.font["head"].macStyle = (1 if face.bold else 0) | (2 if face.italic else 0)
    fb.font["head"].created = fb.font["head"].modified = 3_000_000_000  # same scan, same file
    fb.font.recalcTimestamp = False
    buf = io.BytesIO()
    fb.save(buf)
    return buf.getvalue()


# --- document ------------------------------------------------------------------------------


@dataclass
class _Cluster:
    lead: UnknownFont
    glyphs: GlyphSet
    members: list[UnknownFont]


def _merge(into: GlyphSet, other: GlyphSet, k: float) -> None:
    """Adds other's glyphs, k times too large, to the averages."""
    for ch, sh in other.shapes.items():
        cy = (ASCENT - _centroid(sh.mean)[1]) / k
        scaled = _center(sh.mean, 1 / k, cy)
        mine = into.shapes.get(ch)
        if mine is None:
            into.shapes[ch] = Shape(scaled, sh.count)
            continue
        n = mine.count + sh.count
        x, y = _centroid(mine.mean)
        y = (y * mine.count + (ASCENT - cy) * sh.count) / n
        a = _center(mine.mean, 1.0, ASCENT - y).astype(np.float32) * mine.count
        b = _center(sh.mean, 1 / k, ASCENT - y).astype(np.float32) * sh.count
        into.shapes[ch] = Shape(((a + b) / n).astype(np.uint8), n)
    into.steps += [(a, b, d / k) for a, b, d in other.steps]


def _namesake(u: UnknownFont, clusters: list[_Cluster]) -> tuple[float, _Cluster] | None:
    """The font looking like the same installed one, and u's size in it, for text with too few letters to compare."""
    for c in clusters:
        if c.lead.face == u.face and sum(ch.isalnum() for ch in u.glyphs.shapes.keys() & c.glyphs.shapes.keys()) < 2:
            return u.size / c.lead.size, c
    return None


def recreate(layouts: list[PageLayout], check: Callable[[], None] = lambda: None) -> list[FontFace]:
    """Turns the pages' unidentified fonts into real ones, sharing each font across pages.

    `check` is called between the steps, and may raise to stop."""
    clusters: list[_Cluster] = []
    unknown = sorted((u for p in layouts for u in p.unknown),
                     key=lambda u: (u.limit is not None or u.forced, -sum(s.count for s in u.glyphs.shapes.values())))
    for u in unknown:
        check()
        if u.forced and all(w.suspect for _, ws in u.lines for w in ws):
            continue
        # by shape alone: against a wrong family, bold and italic were guesses
        options = [(*set_distance(u.glyphs, c.glyphs, 2 if u.forced or u.limit is not None else 5), c) for c in clusters]
        options = [o for o in options if o[0] < min(SAME_FONT, u.limit or SAME_FONT)]
        found = min(options, key=lambda o: o[0])[1:] if options else _namesake(u, clusters) if u.forced else None
        if found:
            k, c = found
            _merge(c.glyphs, u.glyphs, k)
            c.members.append(u)
            words = {id(w) for _, ws in u.lines for w in ws}
            for ln, _ in u.lines:
                if all(id(w) in words for w in ln.words):
                    ln.size_px *= k
        elif u.limit is None:
            clusters.append(_Cluster(u, GlyphSet(dict(u.glyphs.shapes), list(u.glyphs.steps)), [u]))
    names: dict[tuple[str, tuple[bool, bool]], str] = {}
    faces = []
    for c in clusters:
        check()
        style = (c.lead.face.bold, c.lead.face.italic)
        digest = hashlib.sha256(b"".join(s.mean.tobytes() for _, s in sorted(c.glyphs.shapes.items()))).hexdigest()
        # the bold of a text font belongs to its family, so the editor's bold button finds it
        kin = next((n for (fam, st), n in names.items() if fam == c.lead.face.family and st != style
                    and (fam, style) not in names), None)
        family = kin or f"{PREFIX} {digest[:6].upper()}"
        names.setdefault((c.lead.face.family, style), family)
        face = load_face(build(c.glyphs, c.lead.face, family, c.lead.size, c.lead.blur))
        faces.append(face)
        for u in c.members:
            for ln, words in u.lines:
                for w in words:
                    w.face = face
                match.place_line(ln)
    return faces
