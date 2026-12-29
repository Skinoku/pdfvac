"""PDFs written by other programs, and files that must survive editing and saving."""
import io
import os
import unicodedata

import pymupdf
import pytest
from PIL import Image

from pdfedit import clearscan
from pdfedit.areas import pdf_to_view
from pdfedit.content import erase_glyphs, page_glyphs, placements, set_contents
from pdfedit.editor.document import EditableDocument
from pdfedit.editor.typeset import Frame, Para, Span
from pdfedit.fonts import FontCatalog, _fc_rows
from pdfedit.writer import PdfBuilder


def _png(color="red"):
    out = io.BytesIO()
    Image.new("RGB", (60, 60), color).save(out, "PNG")
    return out.getvalue()


def _pdf(text=None, pages=1):
    doc = pymupdf.open()
    for _ in range(pages):
        doc.new_page()
    for i, t in enumerate(text or []):
        doc[0].insert_text((72, 100 + 200 * i), t)
    return doc


def _open(doc):
    return EditableDocument(doc.tobytes())


def _para(doc, text, family=None):
    families = doc.catalog.families
    return [Para([Span(text, doc.catalog.face(family or ("Arial" if "Arial" in families else families[0]), False, False),
                       12, (0, 0, 0))])]


def _words(doc, pno=0):
    return doc.doc[pno].get_text().split()


def _reds(doc, clip):
    pix = doc.doc[0].get_pixmap(clip=pymupdf.Rect(clip))
    return sum(pix.pixel(x, y)[0] > 200 and pix.pixel(x, y)[1] < 60
               for x in range(0, pix.width, 4) for y in range(0, pix.height, 4)) / (pix.width * pix.height / 16)


def test_moving_an_image_never_writes_exponents():
    for k in range(1, 40):
        dx = k * .73
        src = _pdf()
        src[0].insert_image((72 + dx / 7, 100.7, 221.3 + dx / 3, 210.9 + dx / 9), stream=_png())
        doc = _open(src)
        want = doc.images(0)[0].rect + (dx, 0, dx, 0)
        doc.move_image(doc.images(0)[0], want)
        assert max(abs(a - b) for a, b in zip(doc.images(0)[0].rect, want)) < 0.01


def test_adding_text_when_contents_point_to_an_array():
    src = _pdf(["Original"])
    ref = src.get_new_xref()
    src.update_object(ref, f"[{src[0].get_contents()[0]} 0 R]")
    src.xref_set_key(src[0].xref, "Contents", f"{ref} 0 R")
    doc = _open(src)
    doc.add_text(0, _para(doc, "Added"), Frame(72, 200, 300))
    assert _words(doc) == ["Original", "Added"]
    doc.undo()
    assert _words(doc) == ["Original"]


def test_edited_text_stays_in_place_with_an_inherited_cropbox():
    src = _pdf()
    src[0].insert_text((150, 300), "Cropped")
    parent = int(src.xref_get_key(src[0].xref, "Parent")[1].split()[0])
    src.xref_set_key(parent, "CropBox", "[50 50 500 700]")
    doc = _open(src)
    block = doc.blocks(0)[0]
    doc.replace_block(block, block.paras)
    assert doc.blocks(0)[0].frame.x0 == pytest.approx(block.frame.x0, abs=0.1)
    assert doc.blocks(0)[0].frame.first_baseline == pytest.approx(block.frame.first_baseline, abs=0.1)


def test_editing_keeps_other_redactions_and_links():
    src = _pdf(["Edit me", "Keep me"])
    src[0].insert_link({"kind": pymupdf.LINK_URI, "from": pymupdf.Rect(70, 88, 120, 104), "uri": "https://example.com"})
    src[0].add_redact_annot((70, 285, 130, 305))
    doc = _open(src)
    doc.replace_block(doc.blocks(0)[0], _para(doc, "Edited"))
    out = pymupdf.open("pdf", doc.doc.tobytes())
    assert out[0].get_text().split() == ["Keep", "me", "Edited"]
    assert [link["uri"] for link in out[0].get_links()] == ["https://example.com"]
    assert [a.type[1] for a in out[0].annots()] == ["Redact"]


def test_images_inside_forms_do_not_shift_the_others():
    logo = _pdf()
    logo[0].insert_image((0, 0, 50, 50), stream=_png())
    src = _pdf()
    src[0].show_pdf_page(pymupdf.Rect(72, 50, 272, 250), logo, 0)
    xref = src[0].insert_image((72, 300, 132, 360), stream=_png())
    src[0].insert_image((72, 500, 132, 560), xref=xref)
    doc = EditableDocument(src.tobytes(garbage=4))
    assert [round(i.rect.y0) for i in doc.images(0)] == [300, 500]
    doc.delete_image(doc.images(0)[0])
    assert [round(i.rect.y0) for i in doc.images(0)] == [500]


def test_a_cropped_image_moves_with_its_crop():
    src = _pdf()
    src[0].insert_image((100, 250, 250, 400), stream=_png())
    ref = src[0].get_contents()[0]
    src.update_stream(ref, b"q 100 442 75 150 re W n " + src.xref_stream(ref) + b" Q 0 0 1 rg 10 10 50 50 re f")
    doc = _open(src)
    assert _reds(doc, (102, 252, 173, 398)) > 0.95 and _reds(doc, (177, 250, 250, 400)) == 0
    for _ in range(2):
        img = doc.images(0)[0]
        doc.move_image(img, img.rect + (100, 50, 100, 50))
    assert _reds(doc, (302, 352, 373, 498)) > 0.95 and _reds(doc, (377, 350, 450, 500)) == 0
    assert _reds(doc, (100, 250, 250, 340)) == 0
    assert doc.doc[0].get_pixmap().pixel(30, 800) == (0, 0, 255)  # what follows is drawn as before


def test_operators_inside_strings_and_inline_images_are_not_drawn():
    data = (b"BT (a \\) /Im Do (nested) ) Tj ET % /Im Do\n BI /W 1 /H 1 /BPC 8 /CS /G ID /Im Do EI "
            b"q 2 0 0 2 5 5 cm /Im Do Q /Other Do")
    found = placements(data, ("Im",))
    assert [data[p.start:p.end] for p in found] == [b"/Im Do"]
    assert found[0].ctm == pymupdf.Matrix(2, 0, 0, 2, 5, 5) and not found[0].clipped


@pytest.mark.parametrize("rotation", [90, 180, 270])
def test_text_added_to_a_rotated_page_is_upright_and_editable(rotation):
    src = _pdf()
    src[0].set_rotation(rotation)
    doc = _open(src)
    doc.add_text(0, _para(doc, "Upright"), Frame(72, 200, 300, upright=True))
    for text in ("Upright", "Edited"):
        block, = doc.blocks(0)
        assert block.text == text and block.frame.upright
        assert block.frame.x0 == pytest.approx(72, abs=1.5) and block.frame.first_baseline == pytest.approx(300, abs=0.1)
        pix = doc.doc[0].get_pixmap(clip=pymupdf.Rect(70, 285, 130, 306))
        assert min(pix.samples) < 100
        doc.replace_block(block, _para(doc, "Edited"), block.frame)


def test_password_protected_files_are_refused(tmp_path):
    _pdf().save(tmp_path / "p.pdf", encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="x", owner_pw="y")
    with pytest.raises(ValueError, match="password"):
        EditableDocument(tmp_path / "p.pdf")


def test_saving_keeps_permissions_and_links(tmp_path):
    real, link = tmp_path / "real.pdf", tmp_path / "link.pdf"
    _pdf(["Old"]).save(real)
    real.chmod(0o600)
    link.symlink_to(real)
    doc = EditableDocument(link)
    doc.add_text(0, _para(doc, "New"), Frame(72, 200, 300))
    doc.save()
    assert link.is_symlink() and real.stat().st_mode & 0o777 == 0o600
    assert pymupdf.open(real)[0].get_text().split() == ["Old", "New"]
    assert sorted(os.listdir(tmp_path)) == ["link.pdf", "real.pdf"]


def test_characters_the_font_lacks():
    doc = _open(_pdf())
    chinese = next((f.family for f in doc.catalog.faces if "CJK" in f.family), None)
    if chinese:
        doc.add_text(0, _para(doc, "你好世界"), Frame(72, 200, 300))
        assert _words(doc) == ["你好世界"]
        doc.undo()
    with pytest.raises(ValueError, match="no installed font"):
        doc.add_text(0, _para(doc, "a\U000e8fff\ue123"), Frame(72, 200, 300))
    assert _words(doc) == [] and not doc.can_undo()


def test_hebrew_can_be_searched():
    doc = _open(_pdf())
    family = next((f for f in ("DejaVu Sans", "Arial", "Noto Sans Hebrew") if f in doc.catalog.families), None)
    if not family:
        pytest.skip("no Hebrew font")
    doc.add_text(0, _para(doc, "שלום", family), Frame(72, 200, 300))
    assert _words(doc) == ["שלום"]


def test_missing_fontconfig_is_named(monkeypatch):
    monkeypatch.setenv("PATH", "/nonexistent")
    with pytest.raises(RuntimeError, match="fontconfig"):
        _fc_rows(False)


def test_vector_drawings_are_not_scans():
    doc = _pdf()
    doc[0].draw_circle((200, 200), 80)
    assert not clearscan.page_needs_clearscan(doc[0])
    doc[0].insert_image((0, 0, 100, 100), stream=_png())
    assert clearscan.page_needs_clearscan(doc[0])


@pytest.mark.parametrize("rotation, crop", [(0, "null"), (90, "null"), (270, "[50 142 500 782]")])
def test_copied_pages_keep_outline_metadata_and_links(tmp_path, rotation, crop):
    src = _pdf(pages=3)
    src.xref_set_key(src[0].xref, "Rotate", str(rotation))
    src.xref_set_key(src[0].xref, "CropBox", crop)
    src = pymupdf.open("pdf", src.tobytes())
    src[0].insert_link({"kind": pymupdf.LINK_GOTO, "from": pymupdf.Rect(10, 20, 60, 40), "page": 2})
    src[0].insert_link({"kind": pymupdf.LINK_GOTO, "from": pymupdf.Rect(10, 60, 60, 80), "page": 1})
    src.set_toc([[1, "One", 1], [2, "Two", 2], [3, "Three", 3]])
    src.set_metadata({"title": "Title"})
    src = pymupdf.open("pdf", src.tobytes())
    builder = PdfBuilder(FontCatalog.installed())
    for p in (0, 2):
        builder.copy_page(src, p)
    builder.carry_over(src, [0, 2], [0, 0])
    builder.save(str(tmp_path / "out.pdf"))
    out = pymupdf.open(tmp_path / "out.pdf")
    assert out.get_toc() == [[1, "One", 1], [2, "Three", 2]] and out.metadata["title"] == "Title"
    link, = out[0].get_links()
    assert link["page"] == 1 and max(abs(a - b) for a, b in zip(link["from"], src[0].get_links()[0]["from"])) < 0.1


def test_editing_keeps_the_hidden_words_on_the_line():
    src = _pdf()
    font = pymupdf.Font("helv")
    x = 72
    for word, mode in (("Before ", 0), ("hidden ", 3), ("after", 0)):
        src[0].insert_text((x, 100), word, render_mode=mode)
        x += font.text_length(word, 11)
    doc = _open(src)
    for _ in range(2):  # and again, once the line has been rewritten
        for block in list(doc.blocks(0)):
            doc.replace_block(block, block.paras)
        assert sorted(_words(doc)) == ["Before", "after", "hidden"]


def test_hidden_words_survive_even_under_the_edited_line():
    src = _pdf()
    src[0].insert_text((72, 100), "Visible words", fontsize=12)
    src[0].insert_text((80, 103), "Hidden", fontsize=16, render_mode=3)
    doc = _open(src)
    before = doc.doc[0].search_for("Hidden")[0]
    doc.replace_block(doc.blocks(0)[0], _para(doc, "Edited"))
    assert sorted(_words(doc)) == ["Edited", "Hidden"]
    assert doc.doc[0].search_for("Hidden")[0] == before
    doc.undo()
    assert sorted(_words(doc)) == ["Hidden", "Visible", "words"]


def _origins(page):
    return {c["c"]: c["origin"] for b in page.get_text("rawdict", flags=0)["blocks"] for ln in b["lines"]
            for s in ln["spans"] for c in s["chars"] if c["c"] != " "}


@pytest.mark.parametrize("ops, gone", [
    ("1 0 0 1 72 700 Tm (ABCDE) Tj (FG) Tj", "BC"),
    ("50 Tz 1 0 0 1 72 700 Tm [(AB) -500 (CD) 100 (E)] TJ [-300 (F)] TJ", "BD"),
    ("150 Tz 3 Tc 5 Tw 1 0 0 1 72 700 Tm [(A B) -500 (\\103 D)] TJ 0 -20 TD (EF) Tj T* (G) Tj", "AE"),
    ("14 TL 72 700 Td (AB) Tj (CD) ' 2 1 (EF) \" 5 -20 TD <4748> Tj T* (I\\)J) Tj", "BCEG"),
    ("14 TL 72 700 Td (AB) ' (C) ' (D) '", "AB"),
    ("4 Ts 0 1 -1 0 300 400 Tm (ABC) Tj 0 Ts (D) Tj 20 0 Td (E) Tj", "AD"),
    ("72 700 Td (AB) Tj 0 -20 Td (C) Tj ET Q q 2 0 0 2 10 10 cm BT /helv 9 Tf 50 200 Td (DEF) Tj", "ADE"),
])
def test_erasing_moves_nothing_else(ops, gone):
    doc = _pdf()
    page = doc[0]
    page.insert_font(fontname="helv")
    set_contents(page, f"q BT /helv 20 Tf {ops} ET Q".encode())
    before = _origins(page)
    points = [pymupdf.Point(before[c]) for c in gone]
    assert erase_glyphs(page, lambda g: any(abs(g.origin - p) < 0.01 for p in points), pdf_to_view(page, 0))
    after = _origins(page)
    assert set(after) == set(before) - set(gone)
    assert all(abs(pymupdf.Point(after[c]) - pymupdf.Point(before[c])) < 0.01 for c in after)


def test_text_inside_a_form_is_still_erased():
    form = _pdf(["Letterhead"])
    src = _pdf()
    src[0].show_pdf_page(src[0].rect, form, 0)
    src[0].insert_text((72, 400), "Body")
    doc = _open(src)
    doc.replace_block(next(b for b in doc.blocks(0) if b.text == "Letterhead"), _para(doc, "Changed"))
    assert sorted(_words(doc)) == ["Body", "Changed"]


def test_a_title_is_apart_from_the_smaller_text_above_it():
    src = _pdf()
    src[0].insert_text((338, 82), "Motor type 125-02", fontsize=8)
    src[0].insert_text((338, 91), "Power 270", fontsize=8)
    src[0].insert_text((73, 105), "The following flights were made in the first half of the year", fontsize=12.5)
    doc = _open(src)
    title = next(b for b in doc.blocks(0) if b.text.startswith("The following"))
    assert "Power" not in title.text
    doc.replace_block(title, title.paras)
    after = next(b for b in doc.blocks(0) if b.text.startswith("The following"))
    assert after.text == title.text and after.frame.x0 == pytest.approx(title.frame.x0, abs=0.5)
    assert after.frame.first_baseline == pytest.approx(title.frame.first_baseline, abs=0.1)


def test_stacked_table_cells_are_separate_boxes():
    src = _pdf()
    for i, row in enumerate((("BORDESE Alessandro", "14:04"), ("AUTINO Ruben", "17:42"), ("PACOTTI Alex", "10:30"))):
        for x, text in zip((72, 300), row):
            src[0].insert_text((x, 100 + 13.4 * i), text, fontsize=9)
    for i, text in enumerate(("Widely spaced lines of a paragraph", "that has nothing beside it", "stay together")):
        src[0].insert_text((72, 300 + 13.4 * i), text, fontsize=9)
    for i, text in enumerate(("Two lines", "in one cell")):
        src[0].insert_text((72, 400 + 11 * i), text, fontsize=9)
        src[0].insert_text((300, 400 + 11 * i), "beside", fontsize=9)
    texts = [b.text for b in _open(src).blocks(0)]
    assert {"BORDESE Alessandro", "AUTINO Ruben", "PACOTTI Alex", "14:04", "17:42", "10:30"} <= set(texts)
    assert any(t.startswith("Widely") and t.endswith("stay together") for t in texts)
    assert any(t.split() == ["Two", "lines", "in", "one", "cell"] for t in texts)


@pytest.mark.parametrize("align", ["center", "right"])
def test_lines_that_do_not_start_at_the_left_stay_in_place(align):
    src = _pdf()
    font = pymupdf.Font("helv")
    for i, text in enumerate(("Egr. Sig.", "ROSSI MARIO GIOVANNI", "CF: RSSMRA80A01L219X", "VIA GIUSEPPE GARIBALDI 104",
                              "10073 CIRIE' (TO)")):
        width = font.text_length(text, 10)
        src[0].insert_text((300 - width * (0.5 if align == "center" else 1), 100 + 11.5 * i), text, fontsize=10)
    doc = _open(src)
    block = max(doc.blocks(0), key=lambda b: len(b.lines))
    assert len(block.lines) >= 4
    assert {p.align for p in block.paras} == {align} and not any(p.indent for p in block.paras)
    before = {round(ln.baseline): ln.rect.x0 for b in doc.blocks(0) for ln in b.lines}
    doc.replace_block(block, block.paras)
    after = {round(ln.baseline): ln.rect.x0 for b in doc.blocks(0) for ln in b.lines}
    assert after == pytest.approx(before, abs=1)


def test_an_edit_that_would_lose_hidden_words_is_refused():
    form = _pdf()
    form[0].insert_text((72, 100), "Visible words", fontsize=12)
    form[0].insert_text((80, 103), "Hidden", fontsize=16, render_mode=3)
    src = _pdf()
    src[0].show_pdf_page(src[0].rect, form, 0)  # text in a form can only be erased by area
    doc = _open(src)
    before = doc.doc[0].get_pixmap().samples
    with pytest.raises(ValueError, match="losing"):
        doc.replace_block(doc.blocks(0)[0], _para(doc, "Edited"))
    assert sorted(_words(doc)) == ["Hidden", "Visible", "words"] and not doc.can_undo()
    assert doc.doc[0].get_pixmap().samples == before


def test_fake_bold_inside_a_form_can_be_edited():
    form = _pdf()
    for dx in (0, 0.3):
        form[0].insert_text((72 + dx, 100), "Letterhead", fontsize=12)
    src = _pdf()
    src[0].show_pdf_page(src[0].rect, form, 0)
    doc = _open(src)
    doc.replace_block(doc.blocks(0)[0], _para(doc, "Changed"))
    assert _words(doc) == ["Changed"]


@pytest.mark.parametrize("text", ["x\u0323\u0301x and q\u0301", "\u0e01\u0e33 again"])
def test_text_with_marks_can_be_edited_again(text):
    doc = _open(_pdf())
    try:
        doc.add_text(0, _para(doc, text), Frame(72, 200, 300))
    except ValueError as e:
        if "no installed font" not in str(e):
            raise
        pytest.skip(str(e))
    block, = doc.blocks(0)
    assert unicodedata.normalize("NFD", block.text) == text
    doc.replace_block(block, block.paras)
    assert unicodedata.normalize("NFD", doc.blocks(0)[0].text) == text
    doc.replace_block(doc.blocks(0)[0], [])
    assert _words(doc) == []


@pytest.mark.parametrize("spacing, drop, own", [(0, 0, True), (3, 0, True), (0, 300, False)])
def test_only_marks_near_a_letter_belong_to_it(spacing, drop, own):
    path = next((f.path for f in FontCatalog.system().faces if pymupdf.Font(fontfile=f.path).has_glyph(0x301)), None)
    if not path:
        pytest.skip("no font with combining marks")
    font, page = pymupdf.Font(fontfile=path), pymupdf.open().new_page()
    writer = pymupdf.TextWriter(page.rect)
    _, end = writer.append((72, 100), "o", font, 12)
    writer.append((end.x + spacing, end.y + drop), "\u0301", font, 12)
    writer.write_text(page)
    letter, mark = page_glyphs(page)
    assert mark.letter == (letter.origin if own else None)


@pytest.mark.parametrize("text", ["\u05e9\u05b8\u05dc\u05d5\u05b9\u05dd", "\u0645\u064f\u062d\u064e\u0645\u064e\u0651\u062f"])
def test_right_to_left_text_with_marks(text):
    doc = _open(_pdf())
    family = next((f for f in ("DejaVu Sans", "Arial") if f in doc.catalog.families), None)
    if not family:
        pytest.skip("no Hebrew and Arabic font")
    doc.add_text(0, _para(doc, text, family), Frame(72, 200, 300))
    assert sorted("".join(_words(doc))) == sorted(text)
    for block in list(doc.blocks(0)):
        doc.replace_block(block, [])
    assert _words(doc) == []
