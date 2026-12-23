import cv2
import numpy as np
import pymupdf
import pytest

from pdfedit import fonts
from pdfedit.fonts import FontCatalog, _Row
from pdfedit.match import canon
from pdfedit.model import Line, PageLayout, Paragraph, Word
from pdfedit.writer import PdfBuilder


def _row(families, style="Regular", weight=80, width=100, italic=False, index=0):
    return _Row(families.split(","), style, weight, italic, width, False, index, f"/{families}{style}{index}.ttf", "")


def test_every_weight_and_width_is_reachable(monkeypatch):
    rows = [_row("Foo"), _row("Foo", "Bold", 200), _row("Foo,Foo Light", "Light", 50),
            _row("Foo,Foo Narrow", "Bold", 200, 75), _row("Foo", "Black", 210),
            _row("Poster", "Normale", 80, 75),  # only exists condensed: that is its plain width
            _row("Var", index=1 << 16), _row("Var", "Bold Condensed", 200, 75, index=2 << 16)]
    monkeypatch.setattr(fonts, "_fc_rows", lambda latin: rows)
    found = fonts._fc_list()
    assert {(fam, bold) for fam, styles in found.items() for bold, _ in styles} == {
        ("Foo", False), ("Foo", True), ("Foo Light", False), ("Foo Narrow", True), ("Foo Black", False),
        ("Poster", False), ("Var", False), ("Var Condensed", True)}


def test_matching_catalog_covers_the_installed_latin_fonts():
    cat = FontCatalog.system()
    prints = {fonts._fingerprint(f) for f in cat.faces}
    for styles in fonts._fc_list(latin=True).values():
        for face in styles.values():
            fp = fonts._fingerprint(face)
            assert fp is None or fp in prints, face  # left out only when another face draws the same letters


def _rendered(face, tmp_path):
    w = Word("Prova123", (0, 0, 1, 1), 99, face=face, origin_x=200)
    line = Line([w], (0, 0, 1, 1), baseline=200, size_px=64)
    b = PdfBuilder(FontCatalog.system())
    b.add_page(PageLayout(1000, 400, 72, [Paragraph([line], line.box)]), 1000, 400)
    b.save(str(tmp_path / "o.pdf"))
    page = pymupdf.open(tmp_path / "o.pdf")[0]
    assert page.get_text().strip() == "Prova123"
    pix = page.get_pixmap(colorspace=pymupdf.csGRAY)
    ink = 1 - np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w) / 255
    ys, xs = np.nonzero(ink > 0.5)
    assert len(ys), f"{face.key} renders blank"
    return ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


@pytest.mark.parametrize("kind", ["cid-keyed", "variable"])
def test_unusual_fonts_render_from_the_pdf(kind, tmp_path):
    faces = FontCatalog.system().faces
    if kind == "variable":
        face = next((f for f in faces if f.index >> 16 and "Thin" not in f.family), None)
    else:
        face = next((f for f in faces if "CJK" in f.family and f.path.endswith((".ttc", ".otf")) and f.bold), None)
    if face is None:
        pytest.skip(f"no {kind} font installed")
    got, want = _rendered(face, tmp_path), canon(face, "Prova123").cov.astype(np.float32) / 255
    assert got.shape[1] == pytest.approx(want.shape[1], rel=0.05)
    want = cv2.resize(want, got.shape[::-1], interpolation=cv2.INTER_AREA)
    assert np.minimum(got, want).sum() / np.maximum(got, want).sum() > 0.5
