import io

import pymupdf
import pytest
from fontTools.ttLib import TTFont
from PIL import Image

from pdfedit.editor.document import EditableDocument, TextLine, _build_block
from pdfedit.editor.typeset import BREAK, Frame, Para, Span, flatten, layout, typeset
from pdfedit.fonts import FontCatalog
from pdfedit.recreate import GlyphSet, build, load_face
from pdfedit.writer import FontSet

from .conftest import needs_families
from .synth import installed, make_born_digital, make_mixed


@pytest.fixture
def mixed():
    return EditableDocument(make_mixed()[0])


def _block(doc, start):
    return next(b for b in doc.blocks(0) if b.text.startswith(start))


def _restyled(block, text):
    s = block.paras[0].spans[0]
    return [Para([Span(text, s.face, s.size, s.color)], block.paras[0].align)]


def test_paragraphs_and_table_cells(mixed):
    texts = [b.text for b in mixed.blocks(0)]
    assert texts[:2] == ["Relazione annuale 2026",
                         "La società ha approvato il bilancio dell'esercizio con un utile più alto del previsto. "
                         "Il consiglio proporrà la distribuzione di un dividendo e un piano di investimenti per i "
                         "prossimi tre anni, perché la crescita resti sostenibile anche nei periodi più difficili."]
    assert {"Voce", "2025", "2026", "Utile"} <= set(texts)  # cells, not rows
    nota = _block(mixed, "Nota")
    assert [(s.text, s.face.bold, s.color[0] > 150) for s in nota.paras[0].spans] == \
        [("Nota: ", False, False), ("urgente ", True, True), ("da firmare.", False, False)]


def test_unchanged_reflow_keeps_line_breaks(mixed):
    b = _block(mixed, "La società")
    mixed.replace_block(b, b.paras)
    after = _block(mixed, "La società")
    assert len(after.lines) == len(b.lines)
    for a, r in zip(after.lines, b.lines):
        assert "".join(s.text for s in a.spans) == "".join(s.text for s in r.spans)
        assert abs(a.rect.x0 - r.rect.x0) < 0.5 and abs(a.rect.x1 - r.rect.x1) < 1
        assert abs(a.baseline - r.baseline) < 0.1


def test_edit_reflows_and_touches_nothing_else(mixed):
    others = {b.text for b in mixed.blocks(0) if not b.text.startswith("Each column")}
    b = _block(mixed, "Each column")
    new = "Nuovo testo con caratteri mai visti nel font originale: € ñ ß. " * 3
    mixed.replace_block(b, _restyled(b, new.strip()))
    edited = _block(mixed, "Nuovo testo")
    assert edited.text == new.strip()
    assert edited.paras[0].spans[0].face.family == installed("Georgia")
    assert edited.rect.x0 == pytest.approx(b.rect.x0, abs=0.5)
    assert max(ln.rect.x1 for ln in edited.lines) <= b.rect.x0 + b.frame.width + 0.5
    assert {x.text for x in mixed.blocks(0)} - {edited.text} == others
    assert mixed.modified and mixed.can_undo()
    mixed.undo()
    assert _block(mixed, "Each column").text == b.text
    mixed.redo()
    assert _block(mixed, "Nuovo testo")


def test_empty_text_deletes_block_and_new_text_is_added(mixed):
    b = _block(mixed, "Nota")
    mixed.replace_block(b, [Para([])])
    assert not any(x.text.startswith("Nota") for x in mixed.blocks(0))
    face = b.paras[0].spans[0].face
    mixed.add_text(0, [Para([Span("Aggiunto", face, 14, (0, 0, 200))], "left")],
                   Frame(x0=300, width=200, first_baseline=700))
    added = _block(mixed, "Aggiunto")
    assert added.paras[0].spans[0].size == 14 and added.paras[0].spans[0].color == (0, 0, 200)
    assert added.lines[0].baseline == pytest.approx(700, abs=0.1)


def test_alignments_and_paragraphs(mixed):
    b = _block(mixed, "Relazione")
    s = b.paras[0].spans[0]
    paras = [Para([Span("Centrato", s.face, 12)], "center"), Para([Span("A destra", s.face, 12)], "right", gap=6),
             Para([Span("parola " * 30, s.face, 12)], "justify", gap=6)]
    frame = Frame(x0=100, width=300, first_baseline=500, leading=1.2)
    mixed.add_text(0, paras, frame)
    words = mixed.doc[0].get_text("words")
    centro = next(w for w in words if w[4] == "Centrato")
    destra = [w for w in words if w[4] == "destra"][-1]
    assert (centro[0] + centro[2]) / 2 == pytest.approx(250, abs=1)
    assert destra[2] == pytest.approx(400, abs=1)
    first_line = [w for w in words if w[4] == "parola" and abs(w[3] - words[-1][3]) > 1]
    assert max(w[2] for w in first_line) == pytest.approx(400, abs=1)  # justified to the edge


def _png(path, size=(60, 30), **kw):
    Image.new("RGB", size, "red").save(path, **kw)
    return path


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
@pytest.mark.parametrize("crop", [False, True])
def test_added_image_is_upright_where_asked(tmp_path, rotation, crop):
    src = pymupdf.open()
    page = src.new_page(width=400, height=600)
    if crop:
        page.set_cropbox(pymupdf.Rect(30, 40, 380, 580))
    page.set_rotation(rotation)
    doc = EditableDocument(src.tobytes())
    doc.add_image(0, _png(tmp_path / "a.png", dpi=(72, 72)), pymupdf.Point(150, 200))
    r = doc.images(0)[0].rect
    assert ((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2) == pytest.approx((150, 200), abs=0.01)
    shown = pymupdf.Matrix(doc.doc[0].get_image_info()[0]["transform"]) * doc.doc[0].rotation_matrix
    assert (shown.a, shown.b, shown.c, shown.d) == pytest.approx((60, 0, 0, 30), abs=0.1)


def test_added_image_stays_on_the_page(tmp_path):
    doc = EditableDocument(make_born_digital()[0])
    n, page = len(doc.images(0)), doc.page_rect(0)
    doc.add_image(0, _png(tmp_path / "big.png", (4000, 1000)), pymupdf.Point(0, 0))
    r = doc.images(0)[-1].rect
    assert tuple(r) == pytest.approx((0, 0, page.width / 2, page.width / 8), abs=0.1)
    doc.undo()
    assert len(doc.images(0)) == n
    doc.redo()
    assert len(doc.images(0)) == n + 1


def test_added_photo_follows_its_exif_orientation(tmp_path):
    exif = Image.Exif()
    exif[0x0112] = 6
    doc = EditableDocument(make_mixed()[0])
    doc.add_image(0, _png(tmp_path / "p.jpg", exif=exif, dpi=(72, 72)), pymupdf.Point(200, 200))
    r = doc.images(0)[-1].rect
    assert (r.width, r.height) == pytest.approx((30, 60), abs=0.1)


def test_same_image_added_twice_moves_independently(tmp_path):
    src = pymupdf.open()
    src.new_page()
    doc = EditableDocument(src.tobytes())
    path = _png(tmp_path / "a.png", dpi=(72, 72))
    for x in (100, 300):
        doc.add_image(0, path, pymupdf.Point(x, 100))
    for i, y in ((0, 400), (1, 500)):
        doc.move_image(doc.images(0)[i], pymupdf.Rect(100, y, 160, y + 30))
    assert [round(i.rect.y0) for i in doc.images(0)] == [400, 500]
    doc.delete_image(doc.images(0)[0])
    assert [round(i.rect.y0) for i in doc.images(0)] == [500]


def test_undo_and_adding_images_work_after_saving(tmp_path):
    src = pymupdf.open()
    for t in "abc":
        src.new_page().insert_text((50, 50), t)
    src.delete_page(0)  # an unused object, so that saving renumbers
    doc = EditableDocument(src.tobytes())
    path = _png(tmp_path / "a.png")
    doc.add_image(1, path, pymupdf.Point(200, 200))
    doc.save(tmp_path / "out.pdf")
    doc.undo()
    assert doc.images(1) == []
    doc.add_image(0, path, pymupdf.Point(200, 200))
    assert len(doc.images(0)) == 1
    assert [p.get_text().strip() for p in doc.doc] == ["b", "c"]


def test_move_and_delete_image(tmp_path):
    doc = EditableDocument(make_born_digital()[0])
    img = doc.images(0)[0]
    target = pymupdf.Rect(300, 500, 390, 560)
    doc.move_image(img, target)
    moved = doc.images(0)[0]
    assert tuple(moved.rect) == pytest.approx(tuple(target), abs=0.01)
    doc.delete_image(moved)
    assert doc.images(0) == []
    doc.undo()
    assert len(doc.images(0)) == 1
    out = doc.save(tmp_path / "e.pdf")
    reopened = EditableDocument(out)
    assert tuple(reopened.images(0)[0].rect) == pytest.approx(tuple(target), abs=0.01)
    assert not reopened.modified


@pytest.mark.parametrize("rotation", [0, 90])
@pytest.mark.parametrize("crop", [False, True])
def test_rotated_and_offset_pages(rotation, crop):
    src = pymupdf.open()
    page = src.new_page(width=400, height=600)
    page.set_mediabox(pymupdf.Rect(0, 0, 400, 600) + (10, 20, 10, 20))
    if crop:
        page.set_cropbox(pymupdf.Rect(30, 40, 380, 580))
    page.insert_text((50, 100), "Testo ruotato", fontname="helv", fontsize=12)
    page.set_rotation(rotation)
    doc = EditableDocument(src.tobytes())
    b = doc.blocks(0)[0]
    doc.replace_block(b, _restyled(b, "Testo modificato"))
    nb = doc.blocks(0)[0]
    assert nb.text == "Testo modificato"
    assert nb.lines[0].rect.x0 == pytest.approx(b.lines[0].rect.x0, abs=1)
    assert nb.lines[0].baseline == pytest.approx(b.lines[0].baseline, abs=1)


@needs_families("Georgia")  # kerning counts too
def test_horizontal_scale_and_word_spacing_read_back(mixed):
    s = _block(mixed, "Relazione").paras[0].spans[0]
    text = "Testo stretto con spazi larghi"
    mixed.add_text(0, [Para([Span(text, s.face, 12, stretch=0.9, word_spacing=3)])],
                   Frame(x0=60, width=480, first_baseline=700))
    span = _block(mixed, "Testo stretto").paras[0].spans[0]
    assert span.size == pytest.approx(12, abs=0.05)  # MuPDF alone reports 12 * sqrt(0.9)
    assert span.stretch == pytest.approx(0.9, abs=0.005)
    assert span.word_spacing == pytest.approx(3, abs=0.1)


@pytest.mark.parametrize("rotation", [0, 90])
@pytest.mark.parametrize("stretch", [1.0, 0.9])
def test_edits_keep_the_size_of_a_font_less_than_an_em_tall(stretch, rotation):
    catalog = FontCatalog.installed()
    font = TTFont(io.BytesIO(build(GlyphSet({}, []), catalog.faces[0], "ScanFont TEST")))
    font["hhea"].ascent = font["OS/2"].sTypoAscender = 700
    font["hhea"].descent = font["OS/2"].sTypoDescender = -200
    buf = io.BytesIO()
    font.save(buf)
    face = load_face(buf.getvalue())
    src = pymupdf.open()
    page = src.new_page()
    page.set_rotation(rotation)
    typeset(src, page, [Para([Span("Hello wonderful world", face, 11, stretch=stretch)])],
            Frame(x0=72, width=400, first_baseline=100, upright=bool(rotation)), catalog.with_faces([face]))
    doc = EditableDocument(src.tobytes())
    for text in ("Hello marvellous world", "Hello great big world", "Hello small world"):
        block = doc.blocks(0)[0]
        span = block.paras[0].spans[0]
        assert (span.size, span.stretch) == (pytest.approx(11, abs=0.02), pytest.approx(stretch, abs=0.011))
        doc.replace_block(block, [Para([Span(text, span.face, span.size, stretch=span.stretch)])])
    assert doc.blocks(0)[0].paras[0].spans[0].size == pytest.approx(11, abs=0.02)


def test_flatten_released_breaks():
    assert flatten(f"contin-{BREAK}uation, 2026 -{BREAK}Roma{BREAK}fine") == "contin-uation, 2026 - Roma fine"


def test_unchanged_block_keeps_every_word_in_place(mixed):
    b = _block(mixed, "Each column")

    def words():
        return [w for w in mixed.doc[0].get_text("words")
                if b.rect.contains(pymupdf.Point((w[0] + w[2]) / 2, (w[1] + w[3]) / 2))]

    before = words()
    assert BREAK in b.paras[0].text
    mixed.replace_block(b, b.paras)
    after = words()
    assert [w[4] for w in after] == [w[4] for w in before]
    for w0, w1 in zip(before, after):
        assert w1[0] == pytest.approx(w0[0], abs=0.3) and w1[3] == pytest.approx(w0[3], abs=0.3)


def test_words_kept_as_image_are_not_edited_away():
    src = pymupdf.open()
    page = src.new_page(width=400, height=300)
    page.insert_image(pymupdf.Rect(80, 88, 125, 104), stream=pymupdf.Pixmap(pymupdf.csGRAY, (0, 0, 8, 4), 0).tobytes())
    page.insert_font(fontname="helv")
    line = src.get_new_xref()
    src.update_object(line, "<< >>")
    # one line, its middle word only invisible OCR text over the scanned image
    src.update_stream(line, b"BT /helv 12 Tf 50 200 Td (Nome ) Tj 3 Tr (Mario ) Tj 0 Tr (Rossi) Tj ET")
    kind, val = src.xref_get_key(page.xref, "Contents")
    src.xref_set_key(page.xref, "Contents", f"[{val} {line} 0 R]" if kind == "xref" else val[:-1] + f" {line} 0 R]")
    doc = EditableDocument(src.tobytes())
    b = doc.blocks(0)[0]
    assert b.text == "Nome Rossi"
    doc.replace_block(b, _restyled(b, "Nome Bianchi"))
    assert len(doc.images(0)) == 1
    assert "Mario" in doc.doc[0].get_text()  # still found by a search, where the image shows it
    assert "Rossi" not in doc.doc[0].get_text()


def test_returning_to_the_saved_state_is_not_a_change(mixed, tmp_path):
    def edit():
        block = mixed.blocks(0)[0]
        mixed.replace_block(block, _restyled(block, block.text + "!"))
    edit()
    assert mixed.modified
    mixed.undo()
    assert not mixed.modified
    mixed.redo()
    mixed.save(tmp_path / "a.pdf")
    edit()
    mixed.undo()
    assert not mixed.modified
    mixed.undo()
    assert mixed.modified
    edit()  # as many steps as when it was saved, but another one
    assert mixed.modified


def _stacked(rows):
    face = FontCatalog.system().face(installed("Arial"), False, False)
    src = pymupdf.open()
    page = src.new_page()
    page.insert_font(fontname="F", fontfile=face.path)
    for y, text in rows:
        page.insert_text((72, y), text, fontname="F", fontsize=11)
    return EditableDocument(src.tobytes())


@pytest.mark.parametrize("rows", [["Mario Rossi", "Via Garibaldi 25", "20100 Milano", "Telefono 02123456"],
                                  ["tel. 06 44596811", "fax 06 445966290"], ["Rilasciato a:", "nome e cognome"]])
def test_stacked_short_lines_are_not_wrapped_text(rows):
    b = _stacked([(100 + 14 * i, text) for i, text in enumerate(rows)]).blocks(0)[0]
    assert [p.text for p in b.paras] == rows


def test_a_sentence_wrapped_in_a_narrow_box_still_reflows():
    b = _stacked([(100, "Testo che va"), (114, "accapo due"), (128, "volte sole")]).blocks(0)[0]
    assert [p.text for p in b.paras] == [f"Testo che va{BREAK}accapo due{BREAK}volte sole"]


def test_a_label_does_not_stop_the_text_below_from_reflowing():
    rows = ["Declaration of the pilot", "The commander declares to be aware of the contents of the log, of any",
            "remarks reported before this page, to have checked all the deferred", "defects of this log"]
    b = _stacked([(100 + 14 * i, text) for i, text in enumerate(rows)]).blocks(0)[0]
    assert [p.text for p in b.paras] == [rows[0], BREAK.join(rows[1:])]


def test_blank_lines_survive_among_single_spaced_ones():
    face = FontCatalog.system().face(installed("Arial"), False, False)
    baselines = [100, 114, 142, 156, 170, 184]
    lines = [TextLine(pymupdf.Rect(72, y - 10, 130 + 5 * i, y + 3), y, [Span(f"Voce {i}", face, 11)])
             for i, y in enumerate(baselines)]
    fonts = FontSet(FontCatalog.system())
    b = _build_block(0, lines, fonts)
    assert [round(p.gap) for p in b.paras] == [0, 0, 14, 0, 0, 0]
    assert [ln.baseline for ln in layout(b.paras, b.frame, fonts)] == pytest.approx(baselines, abs=0.1)
