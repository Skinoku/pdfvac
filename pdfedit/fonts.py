"""System font discovery and metrics."""
from __future__ import annotations

import functools
import hashlib
import io
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import uharfbuzz as hb
from fontTools.ttLib import TTFont

# Matching tries every installed family; between look-alikes these win, in this order.
# Each group holds metric-compatible families.
DEFAULT_FAMILIES: list[tuple[str, ...]] = [
    ("Times New Roman", "Liberation Serif", "Tinos", "Nimbus Roman"),
    ("Arial", "Helvetica", "Liberation Sans", "Arimo", "Nimbus Sans"),
    ("Courier New", "Liberation Mono", "Cousine", "Nimbus Mono PS"),
    ("Calibri", "Carlito"),
    ("Cambria", "Caladea"),
    ("Georgia", "Gelasio"),
    ("Verdana", "DejaVu Sans"),
    ("Tahoma",),
    ("Segoe UI",),
    ("Trebuchet MS",),
    ("Garamond", "EB Garamond"),
    ("Book Antiqua", "Palatino Linotype", "TeX Gyre Pagella", "P052"),
    ("Century Schoolbook", "TeX Gyre Schola", "C059"),
    ("Bookman Old Style", "URW Bookman"),
    ("Century Gothic", "URW Gothic"),
    ("Franklin Gothic Book",),
    ("DejaVu Serif",),
    ("Consolas",),
    ("Aptos",),
    ("Source Sans 3", "Source Sans Pro"),
    ("Open Sans",),
    ("Roboto",),
    ("Noto Sans",),
    ("Noto Serif",),
]

_FORMATS = {"TrueType", "CFF"}


@dataclass(frozen=True)
class FontFace:
    family: str
    bold: bool
    italic: bool
    path: str
    index: int = 0
    monospace: bool = False
    ps: str = field(default="", compare=False)
    recreated: bool = False  # built from a scan: always embedded whole, so it stays editable

    @property
    def key(self) -> str:
        return f"{self.family}|{'B' if self.bold else ''}{'I' if self.italic else ''}"

    @property
    def postscript_name(self) -> str:
        return self.ps or metrics(self).ps_name


def cache_dir() -> Path:
    d = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "pdfedit" / "fonts"
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_cached(name: str, data: bytes) -> str:
    """Stores a font file atomically: parallel page workers may write the same one."""
    path = cache_dir() / name
    if not path.exists():
        fd, tmp = tempfile.mkstemp(dir=path.parent)
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp, path)
    return str(path)


def _style_name(bold: bool, italic: bool) -> str:
    return "".join(w for w, on in (("Bold", bold), ("Italic", italic)) if on) or "Regular"


@functools.lru_cache(maxsize=None)
def font_file(face: FontFace) -> tuple[str, int]:
    """(path, index) of a static font: named instances of variable fonts are written out once."""
    instance = face.index >> 16
    if not instance:
        return face.path, face.index
    st = os.stat(face.path)
    key = hashlib.sha256(f"{face.path}|{face.index}|{st.st_mtime_ns}|{st.st_size}|{face.key}".encode()).hexdigest()[:20]
    path = cache_dir() / f"{key}.ttf"
    if not path.exists():
        from fontTools.varLib import instancer
        font = TTFont(face.path, fontNumber=face.index & 0xFFFF)
        coords = font["fvar"].instances[instance - 1].coordinates
        for tag in ("GDEF", "GPOS"):  # some fonts' kerning variations break the instancer
            if tag in font:
                del font[tag]
        font = instancer.instantiateVariableFont(font, coords, downgradeCFF2="CFF2" in font)
        style = _style_name(face.bold, face.italic)
        for name_id, text in ((1, face.family), (2, style), (4, f"{face.family} {style}"), (6, face.ps)):
            font["name"].removeNames(nameID=name_id)
            font["name"].setName(text, name_id, 3, 1, 0x409)
        buf = io.BytesIO()
        font.save(buf)
        write_cached(path.name, buf.getvalue())
    return str(path), 0


@functools.lru_cache(maxsize=None)
def hb_font(path: str, index: int) -> hb.Font:
    """Unlike font_file, this reads named instances in place: cheap enough to scan every font."""
    font = hb.Font(hb.Face(hb.Blob.from_file_path(path), index & 0xFFFF))
    if index >> 16:
        font.var_named_instance = (index >> 16) - 1
    return font


def advance(face: FontFace, ch: str) -> float:
    """Unhinted advance as a fraction of the em."""
    font = hb_font(face.path, face.index)
    return font.get_glyph_h_advance(font.get_nominal_glyph(ord(ch)) or 0) / font.face.upem


@dataclass
class Metrics:
    upem: int
    x_height: float  # all vertical metrics as a fraction of the em
    cap_height: float
    ascent: float
    descent: float
    ps_name: str
    cmap: dict[int, int]
    advances: list[int]
    is_cff: bool
    italic_angle: float
    bbox: tuple[int, int, int, int]

    def gid(self, ch: str) -> int:
        return self.cmap.get(ord(ch), 0)


def _cmap(font: TTFont) -> dict[int, str]:
    if best := font.getBestCmap():
        return best
    # symbol fonts map their characters into the private use area
    return {cp & 0xFF if 0xF000 <= cp <= 0xF0FF else cp: g
            for t in (font["cmap"].tables if "cmap" in font else []) for cp, g in t.cmap.items()}


@functools.lru_cache(maxsize=None)
def _metrics(path: str, index: int) -> Metrics:
    f = TTFont(path, fontNumber=index, lazy=True)
    upem = f["head"].unitsPerEm
    os2 = f["OS/2"] if "OS/2" in f else None
    glyph_set = f.getGlyphSet()
    cmap = _cmap(f)

    def height_of(ch: str) -> float | None:
        name = cmap.get(ord(ch))
        if not name:
            return None
        from fontTools.pens.boundsPen import BoundsPen
        pen = BoundsPen(glyph_set)
        glyph_set[name].draw(pen)
        return pen.bounds[3] if pen.bounds else None

    xh = getattr(os2, "sxHeight", 0) if os2 and os2.version >= 2 else 0
    ch = getattr(os2, "sCapHeight", 0) if os2 and os2.version >= 2 else 0
    xh = xh or height_of("x") or upem * 0.5
    ch = ch or height_of("H") or upem * 0.7
    hhea = f["hhea"]
    order = f.getGlyphOrder()
    hmtx = f["hmtx"].metrics
    name = f["name"].getDebugName(6) or f["name"].getDebugName(4) or "Font"
    head = f["head"]
    return Metrics(
        upem=upem,
        x_height=xh / upem,
        cap_height=ch / upem,
        ascent=hhea.ascent / upem,
        descent=hhea.descent / upem,
        ps_name="".join(c for c in name if c.isalnum() or c in "-_") or "Font",
        cmap={cp: f.getGlyphID(g) for cp, g in cmap.items()},
        advances=[hmtx[g][0] for g in order],
        is_cff="CFF " in f or "CFF2" in f,
        italic_angle=float(f["post"].italicAngle),
        bbox=(head.xMin, head.yMin, head.xMax, head.yMax),
    )


def metrics(face: FontFace) -> Metrics:
    return _metrics(*font_file(face))


class FontCatalog:
    def __init__(self, faces: dict[str, dict[tuple[bool, bool], FontFace]]):
        self._faces = faces

    @property
    def families(self) -> list[str]:
        return list(self._faces)

    @functools.cached_property
    def faces(self) -> list[FontFace]:
        return [f for styles in self._faces.values() for f in styles.values()]

    def face(self, family: str, bold: bool, italic: bool) -> FontFace:
        styles = self._faces[family]
        for b, i in ((bold, italic), (bold, False), (False, italic), (False, False)):
            if (bool(b), bool(i)) in styles:
                return styles[(bool(b), bool(i))]
        return next(iter(styles.values()))

    def has_style(self, family: str, bold: bool, italic: bool) -> bool:
        return (bold, italic) in self._faces[family]

    def with_faces(self, faces: list[FontFace]) -> FontCatalog:
        merged = {fam: dict(styles) for fam, styles in self._faces.items()}
        for f in faces:
            merged.setdefault(f.family, {})[(f.bold, f.italic)] = f
        return FontCatalog(merged)

    @classmethod
    @functools.lru_cache(maxsize=1)
    def system(cls) -> FontCatalog:
        """Every installed family with Latin letters, for matching; the common ones come first."""
        installed = _fc_list(latin=True)
        common = [fam for group in DEFAULT_FAMILIES for fam in group if fam in installed]
        faces, seen = {}, set()
        for fam in common + sorted(set(installed) - set(common), key=lambda f: (len(f), f)):
            # e.g. every Noto Sans script family carries the same Latin letters
            prints = {k: fp for k, f in installed[fam].items() if (fp := _fingerprint(f))}
            styles = {k: installed[fam][k] for k, fp in prints.items() if fp not in seen}
            if styles:
                faces[fam] = styles
                seen.update(prints.values())
        if not faces:
            raise RuntimeError("No usable fonts found (fontconfig returned no TrueType/OpenType fonts)")
        return cls(faces)

    @classmethod
    @functools.lru_cache(maxsize=1)
    def installed(cls) -> FontCatalog:
        """Every family, whatever its script, for editing."""
        return cls(dict(sorted(_fc_list().items())))


_PROBE = "aegnorstxyzAEGMRSQ0123456789"


def _fingerprint(face: FontFace) -> tuple | None:
    """Rounded glyph boxes and advances: equal for fonts that draw the same letters."""
    try:
        font = hb_font(face.path, face.index)
    except (OSError, hb.HarfBuzzError):
        return None
    k = 500 / font.face.upem
    out = []
    for ch in _PROBE:
        gid = font.get_nominal_glyph(ord(ch))
        ext = font.get_glyph_extents(gid) if gid else None
        if ext is None or not ext.width or not ext.height:
            return None
        out.append(tuple(round(v * k) for v in (ext.x_bearing, ext.y_bearing, ext.width, ext.height,
                                                font.get_glyph_h_advance(gid))))
    return tuple(out)


_PLAIN_WORDS = re.compile(r"\b(regular|normal|roman|bold|italic|oblique)\b", re.I)
_WEIGHTS = [(0, "Thin"), (40, "ExtraLight"), (50, "Light"), (55, "SemiLight"), (80, ""), (100, "Medium"),
            (180, "SemiBold"), (200, ""), (205, "ExtraBold"), (210, "Black")]
_WIDTHS = [(50, "UltraCondensed"), (63, "ExtraCondensed"), (75, "Condensed"), (87, "SemiCondensed"), (100, ""),
           (113, "SemiExpanded"), (125, "Expanded"), (150, "ExtraExpanded"), (200, "UltraExpanded")]


def _label(table: list[tuple[int, str]], value: float) -> str:
    return min(table, key=lambda t: abs(t[0] - value))[1]


@dataclass
class _Row:
    families: list[str]
    style: str
    weight: float
    italic: bool
    width: float
    mono: bool
    index: int
    path: str
    ps: str


def _variant_family(r: _Row, plain_weight: float, plain_width: float) -> str:
    """Families are regular/bold/italic sets: other weights and widths become families of their own."""
    base = r.families[0]
    named = next((f for f in r.families[1:] if f.startswith(base + " ")), None)
    if named:
        return named
    if r.index >> 16:
        suffix = " ".join(_PLAIN_WORDS.sub("", r.style).split())
    else:
        # some sets give their italic a slightly different width class
        same_width = r.width == plain_width or 100 <= r.width < plain_width + 20
        suffix = " ".join(filter(None, ("" if same_width else _label(_WIDTHS, r.width),
                                        "" if r.weight == plain_weight else _label(_WEIGHTS, r.weight))))
    return f"{base} {suffix}".strip()


@functools.lru_cache(maxsize=1024)
def files_covering(chars: str) -> frozenset[str]:
    """The installed font files that have all these characters."""
    pattern = ":charset=" + " ".join(f"{ord(c):x}" for c in chars)
    return frozenset(subprocess.run(["fc-list", "--format", "%{file}\n", pattern],
                                    capture_output=True, text=True, check=True).stdout.splitlines())


def _fc_rows(latin: bool) -> list[_Row]:
    if not shutil.which("fc-list"):
        raise RuntimeError("fc-list not found: install fontconfig with your package manager")
    fmt = ("%{family}\t%{style[0]}\t%{weight}\t%{slant}\t%{width}\t%{spacing}\t%{index}\t%{fontformat}\t"
           "%{variable}\t%{postscriptname}\t%{file}\n")
    out = subprocess.run(["fc-list", "--format", fmt, *([":lang=en"] if latin else [])],
                         capture_output=True, text=True, check=True).stdout
    rows = []
    for line in out.splitlines():
        parts = line.split("\t")
        if len(parts) != 11:
            continue
        fams, style, weight, slant, width, spacing, index, fmt_, variable, ps, path = parts
        if fmt_ not in _FORMATS or variable == "True" or not path.lower().endswith((".ttf", ".otf", ".ttc", ".otc")):
            continue
        try:
            rows.append(_Row(fams.split(","), style, float(weight or 80), float(slant or 0) > 0, float(width or 100),
                             spacing == "100", int(index or 0), path, ps))
        except ValueError:
            continue
    # static files before instances of variable fonts, then a stable order
    return sorted(rows, key=lambda r: (r.index >> 16 > 0, r.path, r.index))


def _fc_list(latin: bool = False) -> dict[str, dict[tuple[bool, bool], FontFace]]:
    rows = _fc_rows(latin)
    plain: dict[str, tuple[float, float]] = {}
    for r in sorted(rows, key=lambda r: (r.italic, abs(r.weight - 80), abs(r.width - 100))):
        plain.setdefault(r.families[0], (r.weight, r.width))
    found: dict[str, dict[tuple[bool, bool], FontFace]] = {}
    for r in rows:
        fam = _variant_family(r, *plain[r.families[0]])
        bold = _label(_WEIGHTS, r.weight) == "" and r.weight >= 180
        ps = f"{re.sub(r'[^A-Za-z0-9]', '', fam)}-{_style_name(bold, r.italic)}" if r.index >> 16 else r.ps
        face = FontFace(fam, bold, r.italic, r.path, r.index, r.mono, "".join(c for c in ps if c.isalnum() or c in "-_"))
        found.setdefault(fam, {}).setdefault((bold, r.italic), face)
    return found
