import unicodedata
import zlib

import cv2
import numpy as np
import pymupdf
import pytest
import uharfbuzz as hb

from pdfedit import links
from pdfedit.areas import PageAreas, pdf_to_view
from pdfedit.fonts import FontCatalog, hb_font, metrics
from pdfedit.model import Figure, Line, PageLayout, Paragraph, Rule, Word
from pdfedit.writer import FontSet, PdfBuilder


@pytest.fixture(scope="module")
def catalog():
    return FontCatalog.system()


def _layout(catalog):
    fam = next((f for f in catalog.families if catalog.has_style(f, False, False) and catalog.has_style(f, True, False)),
               None)
    if fam is None:
        pytest.skip("no installed family has both a regular and a bold face")
    regular, bold = catalog.face(fam, False, False), catalog.face(fam, True, False)
    words = [Word("Prezzo", (0, 0, 0, 0), 99, face=bold), Word("più", (0, 0, 0, 0), 99, face=regular),
             Word("basso", (0, 0, 0, 0), 99, face=regular, color=(200, 0, 0)),
             Word("fino", (0, 0, 0, 0), 99, face=regular, suspect=True)]
    for i, w in enumerate(words):
        w.origin_x = 300 + i * 250
    line = Line(words, (300, 400, 1300, 460), baseline=450, size_px=50, hscale=1.0)
    return PageLayout(width=2480, height=3508, dpi=300, paragraphs=[Paragraph([line], line.box)],
                      rules=[Rule(300, 600, 2000, 600, 4, (0, 0, 0))])


def test_text_is_real_extractable_and_placed(tmp_path, catalog):
    b = PdfBuilder(catalog, "ita")
    b.add_page(_layout(catalog), 595.2, 841.92)
    out = tmp_path / "o.pdf"
    b.save(str(out))
    doc = pymupdf.open(out)
    page = doc[0]
    assert page.get_text().split() == ["Prezzo", "più", "basso", "fino"]
    spans = [s for blk in page.get_text("dict")["blocks"] for ln in blk["lines"] for s in ln["spans"]]
    assert spans[0]["font"].endswith("Bold") or "Bold" in spans[0]["font"]
    assert abs(spans[0]["size"] - 12) < 0.01  # 50 px at 300 dpi
    assert abs(spans[0]["origin"][0] - 72) < 0.5 and abs(spans[0]["origin"][1] - 108) < 0.5
    words = page.get_text("words")
    basso = next(w for w in words if w[4] == "basso")
    assert abs(basso[0] - (300 + 2 * 250) * 0.24) < 1.5  # pen position honoured
    trace = page.get_texttrace()
    assert any(t["type"] == 3 for t in trace)  # the suspect word is invisible
    assert any(t["color"][0] > 0.7 and t["color"][1] < 0.1 for t in trace)
    fonts = page.get_fonts()
    assert all("+" in f[3] and f[2] == "Type0" for f in fonts)  # subset, CID-keyed
    assert doc.pdf_catalog() and "StructTreeRoot" in doc.xref_object(doc.pdf_catalog())
    assert "(it)" in doc.xref_object(doc.pdf_catalog())
    assert len(page.get_drawings()) == 1


def _write(tmp_path, build):
    b = PdfBuilder(FontCatalog.system())
    build(b)
    b.save(str(tmp_path / "o.pdf"))
    return pymupdf.open(tmp_path / "o.pdf")


def _shaped(face, text):
    """What HarfBuzz itself says, so that FontSet is not checked against its own results."""
    buf = hb.Buffer()
    buf.add_str(text)
    buf.guess_segment_properties()
    hb.shape(hb_font(face.path, face.index), buf)
    return [] if any(i.codepoint == 0 for i in buf.glyph_infos) else buf.glyph_positions


def _marks_face(catalog):
    for face in catalog.faces:
        glyphs = _shaped(face, "x\u0323\u0301x")
        if len(glyphs) == 4 and any(g.y_offset for g in glyphs):
            return face
    pytest.skip("no font places combining marks")


def test_letters_with_marks_are_read_once_and_drawn_in_place(tmp_path, catalog):
    face, text = _marks_face(catalog), "x\u0323\u0301x q\u0301x"
    words = [Word(t, (0, 0, 0, 0), 99, face=face, origin_x=300 + 400 * i) for i, t in enumerate(text.split())]
    line = Line(words, (300, 400, 1300, 460), baseline=450, size_px=100)
    layout = PageLayout(width=2480, height=3508, dpi=300, paragraphs=[Paragraph([line], line.box)])
    page = _write(tmp_path, lambda b: b.add_page(layout, 595.2, 841.92))[0]
    assert unicodedata.normalize("NFD", page.get_text()).split() == text.split()
    k, pen = 24 / metrics(face).upem, 72
    drawn = [c[2] for s in page.get_texttrace() for c in s["chars"]]
    for (x, y), g in zip(drawn, _shaped(face, words[0].text)):
        assert (x, y) == pytest.approx((pen + g.x_offset * k, 108 - g.y_offset * k), abs=0.1)
        pen += g.x_advance * k


def test_glyphs_that_stand_for_part_of_a_letter_carry_its_text(tmp_path, catalog):
    text = "\u0e01\u0e33\u0e01"  # sara am is drawn as two glyphs
    face = next((f for f in FontCatalog.installed().faces if len(_shaped(f, text)) == 4), None)
    if face is None:
        pytest.skip("no Thai font")
    assert len(FontSet(catalog).shape(face, text).gids) == 4
    word = Word(text, (0, 0, 0, 0), 99, face=face, origin_x=300)
    line = Line([word], (300, 400, 1300, 460), baseline=450, size_px=100)
    layout = PageLayout(width=2480, height=3508, dpi=300, paragraphs=[Paragraph([line], line.box)])
    page = _write(tmp_path, lambda b: b.add_page(layout, 595.2, 841.92))[0]
    assert page.get_text().strip() == text


def test_a_kept_background_is_not_hidden_by_the_erased_source(tmp_path):
    def picture(color):
        return cv2.imencode(".png", np.full((400, 300, 3), color, np.uint8))[1].tobytes()

    src = pymupdf.open()
    src.new_page(width=300, height=400).insert_image((0, 0, 300, 400), stream=picture(60))
    pixels = np.full((400, 300, 3), 200, np.uint8)
    background = Figure((0, 0, 300, 400), zlib.compress(pixels.tobytes()), "FlateDecode", "DeviceRGB", 8, (300, 400))
    layout = PageLayout(width=300, height=400, dpi=72, background=background, original=[(0, 0, 300, 200)])
    page = _write(tmp_path, lambda b: b.overlay_page(src, 0, layout, PageAreas(True, ((0, 200, 300, 400),)), 0))[0]
    pix = page.get_pixmap()
    assert pix.pixel(150, 100) == (60, 60, 60) and pix.pixel(150, 300) == (200, 200, 200)


@pytest.mark.parametrize("rotate", [0, 90])
@pytest.mark.parametrize("turns", [0, 1, 2, 3])
def test_links_lead_to_the_same_place_of_a_turned_page(tmp_path, rotate, turns):
    src = pymupdf.open()
    for _ in range(2):
        src.new_page(width=300, height=400)
    src[1].set_rotation(rotate)
    src = pymupdf.open("pdf", src.tobytes())
    src[0].insert_link({"kind": pymupdf.LINK_GOTO, "from": pymupdf.Rect(9, 9, 20, 20), "page": 1,
                        "to": pymupdf.Point(0, 0)})
    src.set_toc([[1, "There", 2], [1, "Top", 2]])
    raw = f"[{src[1].xref} 0 R /XYZ 100 300 0]"
    src.xref_set_key(src[0].get_links()[0]["xref"], "A/D", raw)
    src.xref_set_key(src.get_toc(simple=False)[0][3]["xref"], "A/D", raw)
    src.xref_set_key(src.get_toc(simple=False)[1][3]["xref"], "A/D", f"[{src[1].xref} 0 R /Fit]")
    src = pymupdf.open("pdf", src.tobytes())
    w, h = src[1].rect.width, src[1].rect.height
    x, y = pymupdf.Point(100, 300) * pdf_to_view(src[1])
    want = [(x, y), (h - y, x), (w - x, h - y), (y, w - x)][turns]

    def build(b):
        b.copy_page(src, 0)
        size = (h, w) if turns % 2 else (w, h)
        b.add_page(PageLayout(width=round(size[0]), height=round(size[1]), dpi=72), *size)
        b.carry_over(src, [0, 1], [0, turns])
    out = _write(tmp_path, build)
    link, = out[0].get_links()
    there, top = out.get_toc(simple=False)
    assert tuple(link["to"]) == pytest.approx(want, abs=0.1)
    assert tuple(there[3]["to"]) == pytest.approx(want, abs=0.1)
    assert tuple(top[3]["to"]) == pytest.approx((0, 0), abs=0.1)


@pytest.mark.parametrize("rotation", [0, 90, 270])
def test_destinations_on_copied_pages_do_not_move(tmp_path, rotation):
    src = pymupdf.open()
    src.new_page(width=300, height=400)
    src.xref_set_key(src[0].xref, "CropBox", "[20 30 280 390]")
    src.xref_set_key(src[0].xref, "Rotate", str(rotation))
    src = pymupdf.open("pdf", src.tobytes())
    src.set_toc([[1, "There", 1]])
    src.xref_set_key(src.get_toc(simple=False)[0][3]["xref"], "A/D", f"[{src[0].xref} 0 R /XYZ 100 300 0]")
    src = pymupdf.open("pdf", src.tobytes())
    out = _write(tmp_path, lambda b: (b.copy_page(src, 0), b.carry_over(src, [0], [0])))
    want = pymupdf.Point(100, 300) * pdf_to_view(src[0])
    assert tuple(out.get_toc(simple=False)[0][3]["to"]) == pytest.approx(tuple(want), abs=0.1)


@pytest.mark.parametrize("view, turned", [
    ("/Fit", ["/Fit"] * 4),
    ("/FitH 300", ["/FitH 300", "/FitV 300", "/FitH 100", "/FitV 100"]),
    ("/FitBV 100", ["/FitBV 100", "/FitBH 200", "/FitBV 200", "/FitBH 100"]),
    ("/FitH null", ["/FitH null", "/FitV null", "/FitH null", "/FitV null"]),
    ("/FitR 10 20 200 300", ["/FitR 10 20 200 300", "/FitR 20 100 300 290", "/FitR 100 100 290 380",
                             "/FitR 100 10 380 200"]),
    ("/XYZ 100 300 2", ["/XYZ 100 300 2", "/XYZ 300 200 2", "/XYZ 200 100 2", "/XYZ 100 100 2"]),
    ("/XYZ null 300 null", ["/XYZ null 300 null", "/XYZ 300 null null", "/XYZ null 100 null", "/XYZ 100 null null"]),
])
@pytest.mark.parametrize("turns", [0, 1, 2, 3])
def test_links_keep_their_view_on_a_turned_page(tmp_path, view, turned, turns):
    src = _linking(view, 1)
    size = (400, 300) if turns % 2 else (300, 400)

    def build(b):
        b.copy_page(src, 0)
        b.add_page(PageLayout(width=size[0], height=size[1], dpi=72), *size)
        b.carry_over(src, [0, 1], [0, turns])
    out = _write(tmp_path, build)
    link, = out[0].get_links()
    assert links.destination(out, link) == (1, turned[turns])
    assert _outline(out) == [(1, turned[turns])]


@pytest.mark.parametrize("named", [False, True])
def test_a_link_within_a_copied_page_keeps_its_view(tmp_path, named):
    src = _linking("/FitH 300", 0, named)
    out = _write(tmp_path, lambda b: (b.copy_page(src, 0), b.carry_over(src, [0], [0])))
    link, = out[0].get_links()
    assert links.destination(out, link) == (0, "/FitH 300")
    assert _outline(out) == [(0, "/FitH 300")]


def test_outline_entries_keep_their_look_and_order(tmp_path):
    src = _linking("/Fit", 1)
    src.set_toc([[1, "Gone", 2], [1, "Web", -1, {"kind": pymupdf.LINK_URI, "uri": "https://example.com"}],
                 [1, "Here", 1, {"kind": pymupdf.LINK_GOTO, "to": pymupdf.Point(0, 0), "bold": True,
                                 "color": (1, 0, 0)}]])
    links.lead(src, src.get_outline_xrefs()[2], 0, "/FitV 100")
    out = _write(tmp_path, lambda b: (b.copy_page(src, 0), b.carry_over(src, [0], [0])))
    web, here = out.get_toc(simple=False)
    assert (web[1], web[3]["uri"]) == ("Web", "https://example.com")
    assert here[1:3] == ["Here", 1] and here[3]["bold"] and tuple(here[3]["color"]) == (1, 0, 0)
    assert _outline(out) == [None, (0, "/FitV 100")]


def _outline(doc):
    return [links.destination(doc, entry[3]) for entry in doc.get_toc(simple=False)]


def _linking(view, target, named=False):
    """Two pages, 300 x 400, with a link on the first and an outline entry that lead to the same view."""
    src = pymupdf.open()
    for _ in range(2):
        src.new_page(width=300, height=400)
    src[0].insert_link({"kind": pymupdf.LINK_GOTO, "from": pymupdf.Rect(9, 9, 20, 20), "page": target,
                        "to": pymupdf.Point(0, 0)})
    src.set_toc([[1, "There", target + 1]])
    if named:
        src.xref_set_key(src.pdf_catalog(), "Dests", f"<</there [{src[target].xref} 0 R {view}]>>")
    for xref in (src[0].get_links()[0]["xref"], src.get_outline_xrefs()[0]):
        if named:
            src.xref_set_key(xref, "Dest", "null")
            src.xref_set_key(xref, "A", "<</S/GoTo/D/there>>")
        else:
            links.lead(src, xref, target, view)
    return pymupdf.open("pdf", src.tobytes())
