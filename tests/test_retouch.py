import io

import numpy as np
import pymupdf
import pytest
from PIL import Image, ImageDraw

from pdfedit.content import balanced
from pdfedit.editor.document import EditableDocument
from pdfedit.retouch import Region


def _gray(doc, pno=0):
    pix = doc.doc[pno].get_pixmap(colorspace=pymupdf.csGRAY)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.stride)[:, :pix.w].astype(int)


def _open(source: pymupdf.Document) -> EditableDocument:
    return EditableDocument(source.tobytes(), name="t.pdf")


def _scan(mode="RGB", fmt="PNG", paper=255, rotation=0, crop=None) -> pymupdf.Document:
    """A 300 x 200 page image with two marks, at (50..70, 40..50) and (200..220, 140..150)."""
    img = Image.new("L", (900, 600), paper)
    draw = ImageDraw.Draw(img)
    for x, y in ((50, 40), (200, 140)):
        draw.rectangle((3 * x, 3 * y, 3 * x + 60, 3 * y + 30), fill=0)
    img = img.convert(mode)
    buf = io.BytesIO()
    img.save(buf, fmt)
    doc = pymupdf.open()
    page = doc.new_page(width=300, height=200)
    page.insert_image(page.rect, stream=buf.getvalue())
    if crop:
        page.set_cropbox(crop)
    page.set_rotation(rotation)
    return doc


KINDS = [("RGB", "PNG"), ("L", "PNG"), ("1", "PNG"), ("RGB", "JPEG"), ("L", "JPEG"), ("RGBA", "PNG"), ("CMYK", "JPEG")]


@pytest.mark.parametrize("mode, fmt", KINDS)
def test_erasing_a_mark_from_a_scan(mode, fmt):
    doc = _open(_scan(mode, fmt))
    before = _gray(doc)
    assert doc.erase_region(0, Region.rect(45, 35, 75, 55))
    after = _gray(doc)
    assert after[:100].min() > 240
    assert np.abs(after[100:] - before[100:]).max() <= (20 if mode == "CMYK" else 6)
    doc.undo()
    assert (_gray(doc) == before).all()
    doc.redo()
    assert (_gray(doc) == after).all()


@pytest.mark.parametrize("mode, fmt", KINDS)
def test_moving_a_mark_of_a_scan(mode, fmt):
    doc = _open(_scan(mode, fmt))
    assert doc.move_region(0, Region.rect(45, 35, 75, 55), 100, 20)
    gray = _gray(doc)
    assert gray[35:55, 45:75].min() > 240
    assert gray[62:68, 153:167].max() < 40
    assert gray[142:148, 203:217].max() < 40
    assert (gray < 128).sum() == pytest.approx((_gray(_open(_scan(mode, fmt))) < 128).sum(), abs=60)


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_regions_are_on_the_page_as_displayed(rotation):
    doc = _open(_scan(rotation=rotation, crop=pymupdf.Rect(20, 10, 280, 190)))
    gray = _gray(doc)
    ys, xs = np.nonzero(gray < 128)
    x, y = xs[0], ys[0]
    mark = doc.mark_at(0, x + 2, y + 2)
    b = mark.box
    assert {round(b.width), round(b.height)} <= {10, 11, 12, 20, 21, 22}
    assert doc.move_region(0, mark, 30, 5)
    moved = _gray(doc)
    x0, y0, x1, y1 = int(b.x0), int(b.y0), int(b.x1) + 1, int(b.y1) + 1
    want = np.pad(gray, ((0, 40), (0, 40)), constant_values=255)
    want[y0:y1, x0:x1] = 255
    want[y0 + 5:y1 + 5, x0 + 30:x1 + 30] = gray[y0:y1, x0:x1]
    want = want[:gray.shape[0], :gray.shape[1]]
    assert (np.abs(moved - want) > 100).sum() < 30


def test_tinted_paper_is_left_behind_and_not_carried_along():
    doc = _open(_scan("L", paper=225))
    doc.doc[0].draw_rect((0, 180, 300, 200), fill=(1, 1, 1), color=None)
    doc.move_region(0, Region.rect(45, 35, 75, 55), 0, 143)
    gray = _gray(doc)
    assert np.abs(gray[35:55, 45:75] - 225).max() <= 2
    assert gray[185:191, 53:67].max() < 20 and gray[195:198, 46:74].min() > 250


def _drawing() -> pymupdf.Document:
    doc = pymupdf.open()
    page = doc.new_page(width=300, height=200)
    page.draw_rect((0, 0, 300, 200), fill=(1, 1, 1), color=None)
    page.draw_line((20, 100), (280, 100), width=2)
    page.draw_rect((10, 10, 290, 190), width=1)
    page.insert_text((30, 60), "Hello world.", fontsize=20)
    return doc


def test_a_line_is_erased_in_part_and_whole():
    doc = _open(_drawing())
    doc.erase_region(0, Region.rect(100, 90, 200, 110))
    gray = _gray(doc)
    assert gray[95:105, 102:198].min() == 255 and gray[100, 50] < 50 and gray[100, 250] < 50
    doc.undo()
    count = len(doc.doc[0].get_drawings())
    doc.erase_region(0, Region.rect(15, 90, 285, 110))
    drawings = doc.doc[0].get_drawings()
    assert (_gray(doc)[95:105, 20:280] == 255).all() and _gray(doc)[100, 10] < 200
    assert not any(d["rect"].width == 260 for d in drawings) and len(drawings) == count - 1


def test_the_backdrop_stays_when_a_line_moves_over_text():
    doc = _open(_drawing())
    before = _gray(doc)
    doc.move_region(0, Region.rect(100, 90, 200, 110), 0, -45)
    gray = _gray(doc)
    assert gray[95:105, 102:198].min() == 255 and gray[55, 102:198].max() < 50
    assert (gray[40:53] == before[40:53]).all()  # the area around the line hides nothing


def test_letters_move_whole_and_stay_text():
    doc = _open(_drawing())
    words = {w[4]: w for w in doc.doc[0].get_text("words")}
    x0, y0, x1, y1 = words["world."][:4]
    assert doc.move_region(0, Region.rect(x0, y0, x1, y1), 50, 80)
    moved = {w[4]: w for w in doc.doc[0].get_text("words")}
    assert moved["Hello"][:4] == pytest.approx(words["Hello"][:4], abs=0.01)
    assert moved["world."][:4] == pytest.approx((x0 + 50, y0 + 80, x1 + 50, y1 + 80), abs=0.05)
    assert any(b.text == "world." for b in doc.blocks(0))


def test_a_speck_read_as_a_dot_goes_when_its_ink_is_erased():
    doc = _open(_drawing())
    x1 = next(w for w in doc.doc[0].get_text("words") if w[4] == "world.")[2]
    doc.erase_region(0, Region.rect(x1 - 5, 56, x1, 61))
    assert [w[4] for w in doc.doc[0].get_text("words")] == ["Hello", "world"]


def test_copy_changes_nothing_and_pastes_on_another_page():
    src = _drawing()
    page = src.new_page(width=300, height=200)
    page.insert_text((30, 60), "Other", fontname="helv", fontsize=20)
    page.insert_font(fontname="tiro")
    page.set_rotation(90)
    doc = _open(src)
    before, other = _gray(doc), _gray(doc, 1)
    fragment = doc.lift_region(0, Region.rect(25, 40, 160, 105))
    assert not doc.modified and not doc.can_undo() and (_gray(doc) == before).all()
    doc.place_fragment(1, fragment, 20, 100)
    gray = _gray(doc, 1)
    assert gray[200, 50:180].max() < 80
    assert "Hello" in doc.doc[1].get_text() and "Other" in doc.doc[1].get_text()
    assert (gray[:100] == other[:100]).all()
    doc.undo()
    assert (_gray(doc, 1) == other).all()


def test_names_that_mean_something_else_on_the_target_page():
    src = pymupdf.open()
    for font, text in (("helv", "Sans"), ("tiro", "Serif")):
        page = src.new_page(width=300, height=200)
        page.insert_text((30, 60), text, fontname=font, fontsize=20)
        xref = page.get_fonts()[0][0]
        src.xref_set_key(page.xref, "Resources", f"<</Font<</F1 {xref} 0 R>>>>")
        content = page.read_contents().replace(b"/" + font.encode(), b"/F1")
        src.update_stream(page.get_contents()[0], content)
    doc = _open(src)
    doc.place_fragment(1, doc.lift_region(0, Region.rect(0, 0, 300, 200)), 0, 60)
    spans = [s for b in doc.doc[1].get_text("dict")["blocks"] for ln in b["lines"] for s in ln["spans"]]
    assert {s["text"]: s["font"] for s in spans} == {"Serif": "Times-Roman", "Sans": "Helvetica"}


def test_content_nested_in_forms_can_be_edited():
    inner = _scan()
    inner[0].insert_text((60, 100), "hidden layer", render_mode=3)
    src = pymupdf.open()
    page = src.new_page(width=300, height=200)
    page.show_pdf_page(page.rect, inner, 0)
    page.insert_text((60, 180), "visible", fontname="tiro")
    doc = _open(src)
    before = _gray(doc)
    assert doc.doc[0].get_xobjects()
    assert doc.erase_region(0, Region.rect(45, 35, 75, 55))
    after = _gray(doc)
    assert after[35:55, 45:75].min() == 255 and (np.abs(after - before)[60:] <= 2).all()
    assert doc.images(0)  # directly on the page now
    doc.move_region(0, Region.rect(55, 85, 140, 105), 10, 0)
    assert "hidden layer" in doc.doc[0].get_text() and "visible" in doc.doc[0].get_text()


def test_an_image_used_by_two_pages_changes_on_one():
    src = _scan()
    src.fullcopy_page(0)
    src.new_page()
    src[2].insert_image((0, 0, 300, 200), xref=src[0].get_images()[0][0])
    doc = _open(src)
    others = [_gray(doc, 1), _gray(doc, 2)]
    doc.erase_region(0, Region.rect(45, 35, 75, 55))
    assert (_gray(doc, 1) == others[0]).all() and (_gray(doc, 2) == others[1]).all()


def test_a_mark_is_its_own_shape():
    src = _drawing()
    doc = _open(src)
    frame = doc.mark_at(0, 10, 150)
    assert tuple(frame.box) == pytest.approx((9, 9, 291, 191), abs=1.5)
    doc.erase_region(0, frame)
    gray = _gray(doc)
    assert gray[100, 100] < 50 and "Hello world." in doc.doc[0].get_text()
    assert gray[:15].min() > 250 and gray[:, :15].min() > 250
    assert doc.mark_at(0, 150, 150) is None


def test_nothing_there_is_no_change():
    doc = _open(_drawing())
    before = doc.doc[0].read_contents()
    assert not doc.move_region(0, Region.rect(100, 130, 150, 160), 10, 10)
    assert not doc.can_undo() and not doc.modified and doc.doc[0].read_contents() == before


def test_saved_file_is_sound(tmp_path):
    doc = _open(_scan("L", "JPEG"))
    for i in range(3):
        doc.move_region(0, Region.rect(45 + 10 * i, 35, 75 + 10 * i, 55), 10, 0)
    gray = _gray(doc)
    pymupdf.TOOLS.mupdf_warnings()
    doc.save(tmp_path / "out.pdf")
    again = EditableDocument(tmp_path / "out.pdf")
    assert (_gray(again) == gray).all() and not pymupdf.TOOLS.mupdf_warnings()


def test_balanced_closes_what_the_stream_leaves_open():
    assert balanced(b"q 1 0 0 1 5 5 cm Q") == b"q 1 0 0 1 5 5 cm Q\n"
    assert balanced(b"2 w q 1 0 0 1 5 5 cm").split() == b"q 2 w q 1 0 0 1 5 5 cm Q Q".split()


def _page(content: bytes, resources="<<>>") -> pymupdf.Document:
    src = pymupdf.open()
    page = src.new_page(width=300, height=200)
    xref = src.get_new_xref()
    src.update_object(xref, "<<>>")
    src.update_stream(xref, content)
    src.xref_set_key(page.xref, "Contents", f"{xref} 0 R")
    src.xref_set_key(page.xref, "Resources", resources)
    return src


def _form(src, content: bytes, entries="") -> int:
    xref = src.get_new_xref()
    src.update_object(xref, f"<</Type/XObject/Subtype/Form/BBox[0 0 300 200]{entries}>>")
    src.update_stream(xref, content)
    return xref


@pytest.mark.parametrize("setup, path, whole, partial", [
    ("2 J", "100 100 m 200 100 l", (75, 85, 225, 115), (95, 85, 205, 115)),
    ("1 J", "100 100 m 200 100 l", (75, 85, 225, 115), (95, 85, 205, 115)),
    ("0 J", "100 100 m 200 100 l", (99, 85, 201, 115), None),
    ("0 j", "100 50 m 150 150 l 200 50 l", (80, 20, 220, 160), (80, 38, 220, 160)),
    ("2 j", "100 50 m 150 150 l 200 50 l", (80, 38, 220, 160), None),
])
def test_a_stroke_is_whole_only_with_its_caps_and_joins(setup, path, whole, partial):
    source = _page(f"20 w {setup} {path} S".encode())
    doc = _open(source)
    doc.erase_region(0, Region.rect(*whole))
    assert not doc.doc[0].get_drawings()
    if partial:
        doc = _open(source)
        doc.erase_region(0, Region.rect(*partial))
        assert doc.doc[0].get_drawings() and _gray(doc).min() < 50


def test_state_set_inside_an_erased_path_still_counts():
    source = _page(b"20 120 30 30 re 0 0 1 rg f 100 120 30 30 re f")
    want = source[0].get_pixmap().pixel(115, 65)
    for region in (Region.rect(10, 40, 60, 90), Region.rect(30, 40, 60, 90)):
        doc = _open(source)
        doc.erase_region(0, region)
        assert doc.doc[0].get_pixmap().pixel(115, 65) == want == (0, 0, 255)


def test_a_group_that_blends_inside_is_not_taken_apart():
    source = _page(b"1 1 0 rg 0 0 300 200 re f /F Do")
    state = "/Resources<</ExtGState<</M<</BM/Multiply>>>>>>/Group<</S/Transparency/I true>>"
    xref = _form(source, b"/M gs 0 1 1 rg 20 120 30 30 re f 100 120 30 30 re f", state)
    source.xref_set_key(source[0].xref, "Resources", f"<</XObject<</F {xref} 0 R>>>>")
    doc = _open(source)
    want = doc.doc[0].get_pixmap().pixel(115, 65)
    doc.erase_region(0, Region.rect(15, 45, 55, 85))
    pix = doc.doc[0].get_pixmap()
    assert pix.pixel(115, 65) == want == (0, 255, 255) and pix.pixel(35, 65) != want


def test_inherited_resources_are_found():
    source = _page(b"/F Do")
    xref = _form(source, b"20 120 30 30 re f 100 120 30 30 re f")
    parent = int(source.xref_get_key(source[0].xref, "Parent")[1].split()[0])
    source.xref_set_key(parent, "Resources", f"<</XObject<</F {xref} 0 R>>>>")
    source.xref_set_key(source[0].xref, "Resources", "null")
    doc = _open(source)
    before = _gray(doc)
    assert doc.move_region(0, Region.rect(15, 45, 55, 85), 0, 60)
    gray = _gray(doc)
    assert gray[45:85, 15:55].min() == 255 and gray[112:138, 22:48].max() == 0
    assert (gray[:, 90:] == before[:, 90:]).all()
    doc.undo()
    assert (_gray(doc) == before).all()


def _refer(doc, xref, key, inside=False):
    """Moves a value, or the first number inside it, to an object of its own."""
    val = doc.xref_get_key(xref, key)[1]
    whole = val
    if inside:
        val = val.strip("[]").split()[0]
    ref = doc.get_new_xref()
    doc.update_object(ref, val)
    doc.xref_set_key(xref, key, whole.replace(val, f"{ref} 0 R", 1))


def test_image_sizes_can_be_references():
    src = _scan()
    xref = src[0].get_images()[0][0]
    for key in ("Width", "Height"):
        _refer(src, xref, key)
    doc = _open(src)
    assert doc.erase_region(0, Region.rect(45, 35, 75, 55))
    gray = _gray(doc)
    assert gray[41:49, 51:69].min() > 250 and gray[141:149, 201:219].max() < 5


@pytest.mark.parametrize("inside", [False, True])
def test_form_boxes_can_be_references(inside):
    form = pymupdf.open()
    form.new_page(width=300, height=200).draw_rect(pymupdf.Rect(50, 40, 70, 50), fill=0)
    src = pymupdf.open()
    src.new_page(width=300, height=200).show_pdf_page(pymupdf.Rect(0, 0, 300, 200), form, 0)
    _refer(src, src[0].get_xobjects()[0][0], "BBox", inside)
    doc = _open(src)
    assert _gray(doc)[45, 60] < 5
    assert doc.erase_region(0, Region.rect(45, 35, 75, 55))
    assert _gray(doc).min() > 250
