"""System font discovery and metrics."""
from __future__ import annotations

import functools
import subprocess
from dataclasses import dataclass

from fontTools.ttLib import TTFont

# Each group holds metric-compatible families: only the first one installed is used.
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

    @property
    def key(self) -> str:
        return f"{self.family}|{'B' if self.bold else ''}{'I' if self.italic else ''}"

    @property
    def postscript_name(self) -> str:
        return metrics(self).ps_name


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


@functools.lru_cache(maxsize=None)
def _metrics(path: str, index: int) -> Metrics:
    f = TTFont(path, fontNumber=index, lazy=True)
    upem = f["head"].unitsPerEm
    os2 = f["OS/2"] if "OS/2" in f else None
    glyph_set = f.getGlyphSet()

    def height_of(ch: str) -> float | None:
        name = f.getBestCmap().get(ord(ch))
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
        cmap={cp: f.getGlyphID(g) for cp, g in f.getBestCmap().items()},
        advances=[hmtx[g][0] for g in order],
        is_cff="CFF " in f or "CFF2" in f,
        italic_angle=float(f["post"].italicAngle),
        bbox=(head.xMin, head.yMin, head.xMax, head.yMax),
    )


def metrics(face: FontFace) -> Metrics:
    return _metrics(face.path, face.index)


class FontCatalog:
    def __init__(self, faces: dict[str, dict[tuple[bool, bool], FontFace]]):
        self._faces = faces

    @property
    def families(self) -> list[str]:
        return list(self._faces)

    def face(self, family: str, bold: bool, italic: bool) -> FontFace:
        styles = self._faces[family]
        for b, i in ((bold, italic), (bold, False), (False, italic), (False, False)):
            if (bool(b), bool(i)) in styles:
                return styles[(bool(b), bool(i))]
        return next(iter(styles.values()))

    def has_style(self, family: str, bold: bool, italic: bool) -> bool:
        return (bold, italic) in self._faces[family]

    @classmethod
    @functools.lru_cache(maxsize=4)
    def system(cls, groups: tuple[tuple[str, ...], ...] | None = None) -> FontCatalog:
        groups = groups or tuple(DEFAULT_FAMILIES)
        installed = _fc_list()
        faces = {}
        for group in groups:
            for fam in group:
                if fam in installed and (False, False) in installed[fam]:
                    faces[fam] = installed[fam]
                    break
        if not faces:
            raise RuntimeError("No usable fonts found (fontconfig returned no TrueType/OpenType fonts)")
        return cls(faces)


    @classmethod
    @functools.lru_cache(maxsize=1)
    def installed(cls) -> FontCatalog:
        """Every family with a regular face, for editing (matching uses the curated list)."""
        faces = {fam: styles for fam, styles in sorted(_fc_list().items()) if (False, False) in styles}
        return cls(faces)


def _fc_list() -> dict[str, dict[tuple[bool, bool], FontFace]]:
    fmt = "%{family[0]}\t%{weight}\t%{slant}\t%{width}\t%{spacing}\t%{index}\t%{fontformat}\t%{variable}\t%{file}\n"
    out = subprocess.run(["fc-list", "--format", fmt], capture_output=True, text=True, check=True).stdout
    best: dict[str, dict[tuple[bool, bool], tuple[float, FontFace]]] = {}
    for row in out.splitlines():
        parts = row.split("\t")
        if len(parts) != 9:
            continue
        fam, weight, slant, width, spacing, index, fmt_, variable, path = parts
        if fmt_ not in _FORMATS or variable == "True" or not path.lower().endswith((".ttf", ".otf", ".ttc")):
            continue
        try:
            weight_n, slant_n, width_n = float(weight), float(slant), float(width or 100)
        except ValueError:
            continue
        if width_n != 100:
            continue
        bold = weight_n >= 180
        italic = slant_n > 0
        target = 200 if bold else 80
        dist = abs(weight_n - target)
        if dist > 30:  # light, black, semibold...: not a plain style
            continue
        face = FontFace(fam, bold, italic, path, int(index or 0), spacing == "100")
        cur = best.setdefault(fam, {}).get((bold, italic))
        if cur is None or dist < cur[0]:
            best[fam][(bold, italic)] = (dist, face)
    return {fam: {k: v[1] for k, v in styles.items()} for fam, styles in best.items()}
