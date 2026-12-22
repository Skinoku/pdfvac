import pymupdf
import pytest

from pdfedit.editor.document import EditableDocument
from pdfedit.editor.typeset import BREAK, Frame, Para, Span, flatten

from .synth import make_born_digital, make_mixed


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
    assert edited.paras[0].spans[0].face.family == "Georgia"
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
    paras = [Para([Span("Centrato", s.face, 12)], "center"), Para([Span("A destra", s.face, 12)], "right"),
             Para([Span("parola " * 30, s.face, 12)], "justify")]
    frame = Frame(x0=100, width=300, first_baseline=500, leading=1.2, para_gap=6)
    mixed.add_text(0, paras, frame)
    words = mixed.doc[0].get_text("words")
    centro = next(w for w in words if w[4] == "Centrato")
    destra = [w for w in words if w[4] == "destra"][-1]
    assert (centro[0] + centro[2]) / 2 == pytest.approx(250, abs=1)
    assert destra[2] == pytest.approx(400, abs=1)
    first_line = [w for w in words if w[4] == "parola" and abs(w[3] - words[-1][3]) > 1]
    assert max(w[2] for w in first_line) == pytest.approx(400, abs=1)  # justified to the edge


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


def test_horizontal_scale_and_word_spacing_read_back(mixed):
    s = _block(mixed, "Relazione").paras[0].spans[0]
    text = "Testo stretto con spazi larghi"
    mixed.add_text(0, [Para([Span(text, s.face, 12, stretch=0.9, word_spacing=3)])],
                   Frame(x0=60, width=480, first_baseline=700))
    span = _block(mixed, "Testo stretto").paras[0].spans[0]
    assert span.size == pytest.approx(12, abs=0.05)  # MuPDF alone reports 12 * sqrt(0.9)
    assert span.stretch == pytest.approx(0.9, abs=0.005)
    assert span.word_spacing == pytest.approx(3, abs=0.1)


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
    assert "Mario" not in doc.doc[0].get_text()  # erased with its line, the image keeps the word
