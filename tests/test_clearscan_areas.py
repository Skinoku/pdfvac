import re

import numpy as np
import pymupdf
import pytest

from pdfedit import clearscan
from pdfedit.areas import PageAreas, pdf_to_view, text_centre, visible_box
from pdfedit.clearscan import Options, _clip_rules, _merge_cells, _Zone, convert
from pdfedit.model import Line, Paragraph, Rule, Word

from .conftest import needs_families, needs_tesseract
from .synth import make_mixed, scan

H = 842
CUT = (130, H - 380, 390, H - 150)  # cuts words of both columns and the table


def _gray(page, clip=None, dpi=100):
    pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY, clip=clip)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w).astype(np.int16)


def _words(page):
    return [w[4] for w in page.get_text("words")]


def _visible(page):
    return " ".join(s["text"] for b in page.get_text("dict")["blocks"] for ln in b.get("lines", [])
                    for s in ln["spans"] if s["alpha"] and s["char_flags"] & 48)


def _image_streams(doc):
    return {doc.xref_stream_raw(x) for x in range(1, doc.xref_length())
            if doc.xref_get_key(x, "Subtype")[1] == "/Image"}


def _source(tmp_path, pages=1, ocr_layer=False, **scan_args):
    pdf, _ = make_mixed()
    doc = pymupdf.open("pdf", scan(pdf, **{"dpi": 200, "angle": 0, "noise": 5, "seed": 3} | scan_args))
    if ocr_layer:
        for w in pymupdf.open("pdf", pdf)[0].get_text("words"):
            doc[0].insert_text((w[0], w[3] - 3), w[4], fontsize=9, render_mode=3)
    for _ in range(pages - 1):
        doc.insert_pdf(doc, to_page=0)
    src = tmp_path / "scan.pdf"
    doc.save(src)
    return src


def _zone(areas, keep, size=(400, 300)):
    page = pymupdf.open().new_page(width=size[0], height=size[1])
    return _Zone.create(page, areas, keep, (size[1], size[0]))


def _par(*words):
    ws = [Word(t, box, 90) for t, box in words]
    return Paragraph([Line(ws, (min(w.box[0] for w in ws), 100, max(w.box[2] for w in ws), 120), baseline=115)],
                     (0, 100, 400, 120))


def test_words_go_whole_where_their_centre_is():
    zone = _zone(PageAreas(True, ((100, 0, 200, 300),)), True)
    par = _par(("in", (10, 100, 60, 120)), ("mostly-in", (65, 100, 120, 120)), ("out", (125, 100, 180, 120)),
               ("mostly-out", (185, 100, 210, 120)), ("in-again", (220, 100, 260, 120)))
    par.lines[0].words[3].box = (182, 100, 212, 120)
    included, excluded, ordered = zone.split([par])
    assert [[w.text for w in ln.words] for ln in included[0].lines] == [["in", "mostly-in"], ["in-again"]]
    assert [[w.text for w in ln.words] for ln in excluded[0].lines] == [["out", "mostly-out"]]
    assert [w.text for ln in ordered[0].lines for w in ln.words] == ["in", "mostly-in", "out", "mostly-out", "in-again"]

    own, source = zone.claim(included, excluded, 100)
    assert own[110, 65:120].all()  # past the edge at 100, but the word is converted
    assert not own[110, 182:212].any()
    assert own[50, 50] and not own[50, 150]
    shown = np.zeros(own.shape, bool)
    for x0, y0, x1, y1 in source:
        assert not shown[round(y0):round(y1), round(x0):round(x1)].any()  # no overlaps
        shown[round(y0):round(y1), round(x0):round(x1)] = True
    assert (shown == ~own).all()  # every pixel comes from exactly one side


def test_zone_follows_turns_and_deskew():
    zone = _zone(PageAreas(False, ((0, 0, 100, 50),)), True)  # bottom left in PDF coordinates
    assert zone.included[290, 10] and not zone.included[10, 10]
    turned = zone.turned(1)
    assert turned.included.shape == (400, 300) and turned.included[10, 10]
    assert (turned.to_page @ [10, 10, 1])[:2] == pytest.approx((10, 290))
    tilted = zone.rotated(2.0)
    assert tilted.pivot == pytest.approx(zone.pivot, abs=2)  # stays in place
    x, y = zone.pivot
    assert (tilted.to_page @ [x, y, 1])[:2] == pytest.approx((x, y), abs=0.01)
    assert zone.drift == turned.drift == 0
    assert tilted.drift == pytest.approx(np.hypot(100, 50) / 2 * np.deg2rad(2), abs=0.2)


def test_rules_are_cut_at_the_masks():
    own = np.ones((100, 200), bool)
    own[:, 50:80] = False
    parts = _clip_rules([Rule(10, 20.5, 150, 20.5, 2, (0, 0, 0)), Rule(60, 5, 60, 90, 2, (0, 0, 0))], own)
    assert [(r.x0, r.x1) for r in parts] == [(10, 50), (80, 150)]


def test_merged_cells_cover_the_same_area():
    on = np.array([[1, 1, 0], [1, 1, 0], [0, 1, 1]], bool)
    rects = _merge_cells(on, np.arange(4.0), np.arange(4.0))
    assert len(rects) == 2 and sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in rects) == on.sum()


def test_scanned_ink_matches_the_weight_of_the_original():
    pdf, _ = make_mixed()
    page = pymupdf.open("pdf", scan(pdf, dpi=300, angle=0, noise=5))[0]
    rgb, dpi = clearscan.render(page)
    x0, y0, x1, y1 = (round(v * dpi / 72) for v in (55, 105, 290, 205))
    box = (0, 0, x1 - x0, y1 - y0)
    crop = rgb[y0:y1, x0:x1]
    norm = clearscan.imaging.normalize(g := clearscan.imaging.to_gray(crop), clearscan.imaging.background(g, dpi))
    ink = clearscan.imaging.binarize(norm)
    dark = (255.0 - norm) / 255
    par = Paragraph([Line([Word("text", box, 90)], box)], box)
    rec = clearscan._Recognized(crop, norm, ink, ink & False, [], ink & False, [], [par], [par], None, None)
    fig, = clearscan._stencils(rec, dark.astype(np.float32), ink.copy(), ink.copy(), Options())
    doc = pymupdf.open()
    xref = doc.get_new_xref()
    doc.update_object(xref, f"<< /Type /XObject /Subtype /Image /Width {fig.size[0]} /Height {fig.size[1]} "
                            f"/ColorSpace /{fig.colorspace} /BitsPerComponent {fig.bpc} >>")
    doc.update_stream(xref, fig.image, compress=False)
    doc.xref_set_key(xref, "Filter", "/FlateDecode")
    got = (255 - np.frombuffer(pymupdf.Pixmap(doc, xref).samples, np.uint8).astype(int)).sum()
    pix = pymupdf.open("pdf", pdf)[0].get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
    want = (255 - np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w)[y0:y1, x0:x1].astype(int)).sum()
    assert got / want == pytest.approx(1, abs=0.12)


@needs_families("Georgia", "Calibri")
@needs_tesseract("ita", "eng")
def test_untouched_area_keeps_its_pixels_and_text(tmp_path):
    src = _source(tmp_path, ocr_layer=True)
    out = tmp_path / "out.pdf"
    stats = convert(src, out, Options(lang="ita+eng", jobs=1), areas=[PageAreas(True, (CUT,))], rest="keep")
    assert stats["converted"] == 1
    before, after = pymupdf.open(src), pymupdf.open(out)
    inside = pymupdf.Rect(200, 215, 300, 320)  # clear of the words at the edges
    assert np.abs(_gray(before[0], inside) - _gray(after[0], inside)).max() <= 6
    # the old OCR layer survives inside and is replaced outside: nothing twice, nothing lost
    assert sorted(_words(after[0])) == sorted(_words(pymupdf.open("pdf", make_mixed()[0])[0]))
    visible = _visible(after[0])
    assert "società" in visible and "investimenti" in visible
    assert "prossimi" not in visible and "1.204" not in visible


@needs_tesseract("eng")
def test_a_drawing_around_an_untouched_area_does_not_cover_it(tmp_path):
    doc = pymupdf.open()
    page = doc.new_page(width=400, height=400)
    page.draw_oval(pymupdf.Rect(40, 40, 360, 360), width=3)
    page.insert_text((170, 200), "Inside", fontsize=14)
    page.insert_text((20, 390), "Some words outside of the drawing", fontsize=12)
    src, out = tmp_path / "scan.pdf", tmp_path / "out.pdf"
    src.write_bytes(scan(doc.tobytes(), angle=0))
    convert(src, out, Options(lang="eng", jobs=1), areas=[PageAreas(True, ((120, 150, 280, 250),))], rest="keep")
    before, after, inside = pymupdf.open(src)[0], pymupdf.open(out)[0], pymupdf.Rect(130, 160, 270, 240)
    assert _gray(before, inside).min() < 100
    assert np.abs(_gray(before, inside) - _gray(after, inside)).max() <= 6
    assert _gray(after, pymupdf.Rect(30, 180, 60, 220)).min() < 100  # the drawing itself is still there


@needs_tesseract("ita", "eng")
def test_classic_ocr_area_has_no_seams(tmp_path):
    src = _source(tmp_path, ocr_layer=True)
    out = tmp_path / "out.pdf"
    convert(src, out, Options(lang="ita+eng", jobs=1), areas=[PageAreas(True, (CUT,))], rest="ocr")
    page, truth = pymupdf.open(out)[0], pymupdf.open("pdf", make_mixed()[0])[0]
    assert sorted(_words(page)) == sorted(_words(truth))
    assert "prossimi" not in _visible(page) and "società" in _visible(page)
    assert (_gray(page, pymupdf.Rect(100, 250, 420, 325)) == 255).all()  # same paper on both sides of the edges
    assert np.abs(_gray(page) - _gray(truth)).mean() < 3
    assert out.stat().st_size < src.stat().st_size / 5


@needs_tesseract("ita", "eng")
@pytest.mark.parametrize("rotation", [90, 180])
def test_rotated_page_with_cropbox(tmp_path, rotation):
    pdf, _ = make_mixed()
    # displayed upright only thanks to /Rotate
    upright = pymupdf.open("pdf", scan(pdf, dpi=200, angle=0, noise=3))
    doc = pymupdf.open()
    w, h = (842, 595) if rotation == 90 else (595, 842)
    page = doc.new_page(width=w, height=h)
    page.show_pdf_page(page.rect, upright, 0, rotate=rotation)
    page.set_cropbox(pymupdf.Rect(10, 10, w - 10, h - 10))
    page.set_rotation(rotation)
    doc = pymupdf.open("pdf", doc.tobytes())
    shown = pymupdf.Rect(295, 100, 575, 240)  # the right column, as displayed
    mask = tuple(shown * ~pdf_to_view(doc[0]))
    src, out = tmp_path / "scan.pdf", tmp_path / "out.pdf"
    doc.save(src)
    convert(src, out, Options(lang="ita+eng", jobs=1), areas=[PageAreas(False, (mask,))], rest="keep")
    before, after = doc[0], pymupdf.open(out)[0]
    assert after.rect == before.rect
    visible = _visible(after)
    assert "column is reconstructed" in visible and "società" not in visible
    left = np.s_[80:700, 30:360]  # rendered whole: pages crop in different spaces
    assert np.abs(_gray(before)[left] - _gray(after)[left]).mean() < 2
    line = next(ln for b in after.get_text("dict")["blocks"] for ln in b.get("lines", []))
    assert line["dir"] == pytest.approx((1, 0))  # editable: horizontal in the page itself


def test_untouched_and_written_pages_are_not_processed(tmp_path, monkeypatch):
    doc = pymupdf.open()
    for text in ("one", "two", "three"):
        doc.new_page(width=300, height=300).insert_text((50, 50), text)
    src, out = tmp_path / "s.pdf", tmp_path / "o.pdf"
    doc.save(src)
    monkeypatch.setattr(clearscan.ocr, "check_tesseract", lambda lang: None)
    monkeypatch.setattr(clearscan, "analyze", lambda *a: 1 / 0)
    mask = (40, 200, 140, 260)
    areas = [PageAreas(False), PageAreas(False, (mask,)), PageAreas(False)]
    for rest in ("keep", "ocr"):  # page 2's area already holds real text
        stats = convert(src, out, Options(jobs=1), areas=areas, rest=rest)
        assert stats == {"converted": 0, "copied": 3, "recreated": 0}
        assert [p.get_text().strip() for p in pymupdf.open(out)] == ["one", "two", "three"]
    seen = []
    monkeypatch.setattr(clearscan, "_work", lambda args: seen.append(args[1]) or (args[1], None, 0, 0, 0))
    convert(src, out, Options(jobs=1), areas=areas, rest="keep")
    assert seen == [1]


@needs_tesseract("ita", "eng")
def test_whole_document_is_the_same_with_and_without_areas(tmp_path):
    src = _source(tmp_path)
    pages = []
    for name, areas in (("a.pdf", None), ("b.pdf", [PageAreas(True)])):
        convert(src, tmp_path / name, Options(lang="ita+eng", jobs=1), areas=areas, rest="ocr")
        doc = pymupdf.open(tmp_path / name)
        content = re.sub(rb"\s+", b" ", doc[0].read_contents())
        pages.append((content, _image_streams(doc), doc[0].get_pixmap().samples))
    assert pages[0] == pages[1]


def test_text_centre_ignores_the_page_rotation():
    doc = pymupdf.open()
    page = doc.new_page(width=300, height=400)
    page.insert_text((100, 150), "word")
    page.set_cropbox(pymupdf.Rect(20, 30, 290, 390))
    for rotation in (0, 90, 180, 270):
        page.set_rotation(rotation)
        x, y = text_centre(page.get_text("words")[0][:4], page)
        assert (x, y) == pytest.approx((111, 400 - 147), abs=4)
        assert pymupdf.Point(x, y) in pymupdf.Rect(visible_box(page))


def test_words_partly_in_a_reversed_box_stay_in_the_picture():
    ink = np.zeros((60, 200), bool)
    for x in range(10, 190, 20):
        ink[20:40, x:x + 8] = True
    norm = np.where(ink, 0, 255).astype(np.uint8)
    box = (5, 15, 195, 45)
    for start, stays in ((150, True), (200, False)):
        flipped = np.zeros(ink.shape, bool)
        flipped[:, start:] = True
        par = Paragraph([Line([Word("text", box, 90)], box)], box)
        rec = clearscan._Recognized(np.dstack([norm] * 3), norm, ink, flipped, [], ink & False, [], [par], [par])
        text_mask, kept = ink & False, ink & False
        stencils = clearscan._stencils(rec, ink.astype(np.float32), text_mask, kept, Options())
        assert (not stencils, kept[ink].all(), not text_mask.any()) == (stays,) * 3
