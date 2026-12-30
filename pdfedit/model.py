"""Page layout recovered from a scan. Coordinates are image pixels, origin top-left."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .fonts import FontFace

if TYPE_CHECKING:
    from .glyphs import GlyphSet

Box = tuple[int, int, int, int]  # x0, y0, x1, y1 (exclusive)
RGB = tuple[int, int, int]


@dataclass
class Word:
    text: str
    box: Box  # OCR box
    conf: float
    ink: Box | None = None  # tight box of the word's ink
    face: FontFace | None = None
    color: RGB = (0, 0, 0)
    origin_x: float = 0.0  # pen position of the first glyph
    tracking: float = 0.0  # px added between letters, so that the word is as wide as in the scan
    suspect: bool = False  # kept as image, emitted as invisible text
    anchors: list[tuple[int, float]] = field(default_factory=list)  # (character index, x of its ink centroid)


@dataclass
class Line:
    words: list[Word]
    box: Box
    baseline: float = 0.0  # y of the baseline at box[0]
    slope: float = 0.0
    size_px: float = 0.0  # font size in pixels
    hscale: float = 1.0
    ocr_par: int = -1
    split: bool = False  # cut out of a longer OCR line (e.g. columns merged by the OCR)


@dataclass
class Paragraph:
    lines: list[Line]
    box: Box


@dataclass
class Figure:
    box: Box
    image: bytes
    filter: str  # "DCTDecode" | "FlateDecode"
    colorspace: str  # "DeviceRGB" | "DeviceGray"
    bpc: int
    size: tuple[int, int]


@dataclass
class Rule:
    """Straight horizontal/vertical line, emitted as a vector stroke."""
    x0: float
    y0: float
    x1: float
    y1: float
    width: float
    color: RGB


@dataclass
class UnknownFont:
    """Text in a font that isn't installed; `face` is the closest one."""
    face: FontFace
    glyphs: GlyphSet
    lines: list[tuple[Line, list[Word]]]
    size: float = 1.0  # scanned glyphs relative to that face's at the lines' font size
    blur: float = 0.0  # the scanner's, px of the averaged glyphs
    limit: float | None = None  # too few letters to rebuild: only joins a font closer than this
    unmatched: bool = False  # no installed font fits, so its words can't be checked against one
    forced: bool = False  # few letters too, but rebuilt when it joins no other font


@dataclass
class PageLayout:
    width: int
    height: int
    dpi: float
    paragraphs: list[Paragraph] = field(default_factory=list)
    figures: list[Figure] = field(default_factory=list)
    rules: list[Rule] = field(default_factory=list)
    background: Figure | None = None
    unknown: list[UnknownFont] = field(default_factory=list)
    stencils: list[Figure] = field(default_factory=list)  # text kept as scanned, on white: drawn multiplied
    original: list[tuple[float, float, float, float]] | None = None  # where the source page shows, in its own pixels
    drift: float = 0.0  # px that straightening moves the converted content at most, next to a source page
