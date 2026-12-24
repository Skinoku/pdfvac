import numpy as np
import pymupdf
import pytest

from pdfedit.areas import AreaSelection, PageAreas, cells, convert, is_included, pdf_to_view, visible_box

BOXES = {"plain": None, "cropped": "[50 60 280 400]", "crop larger than the page": "[50 60 400 400]"}


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
@pytest.mark.parametrize("crop", BOXES)
@pytest.mark.parametrize("unit", [1, 2])
def test_pdf_coordinates_match_the_displayed_pixels(rotation, crop, unit):
    doc = pymupdf.open()
    page = doc.new_page(width=300, height=400)
    doc.xref_set_key(page.xref, "MediaBox", "[10 20 310 420]")
    if BOXES[crop]:
        doc.xref_set_key(page.xref, "CropBox", BOXES[crop])
    if unit != 1:
        doc.xref_set_key(page.xref, "UserUnit", str(unit))
    stream = doc.get_new_xref()
    doc.update_object(stream, "<<>>")
    doc.update_stream(stream, b"1 0 0 rg 100 110 40 20 re f")
    doc.xref_set_key(page.xref, "Contents", f"{stream} 0 R")
    page.set_rotation(rotation)
    page = pymupdf.open("pdf", doc.tobytes())[0]
    zoom = 3
    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom))
    img = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, 3)
    ys, xs = np.nonzero(img[:, :, 1] < 128)
    shown = convert((100, 110, 140, 130), pdf_to_view(page))
    assert [v * zoom for v in shown] == pytest.approx([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], abs=1.01)
    assert convert(visible_box(page), pdf_to_view(page)) == pytest.approx(tuple(page.rect), abs=0.01)
    assert convert(shown, ~pdf_to_view(page)) == pytest.approx((100, 110, 140, 130), abs=0.01)


def test_overlapping_masks_are_a_union_and_never_invert_again():
    masks = ((0, 0, 10, 10), (5, 5, 15, 15))
    for base in (True, False):
        assert is_included(base, masks, 7, 7) is not base  # in both
        assert is_included(base, masks, 2, 2) is not base
        assert is_included(base, masks, 12, 2) is base
        x, y = np.arange(20)[None, :], np.arange(20)[:, None]
        grid = is_included(base, masks, x, y)
        assert (grid != base).sum() == 100 + 100 - 25
        assert all(grid[int(y0), int(x0)] == state for (x0, y0, _, _), state in cells(base, masks, (0, 0, 20, 20)))


def test_inverting_a_page_flips_everything_on_it():
    sel = AreaSelection(3, base=True)
    sel.add(1, (0, 0, 10, 10))
    sel.invert(1)
    assert sel.inverted(1) and not sel.inverted(0)
    assert sel.pages[1].included(5, 5) and not sel.pages[1].included(50, 50)
    assert sel.pages[0].included(5, 5)


def test_states_of_a_page():
    page = (0, 0, 100, 100)
    assert PageAreas(True).states(page) == {True}
    assert PageAreas(True, ((0, 0, 50, 100),)).states(page) == {True, False}
    assert PageAreas(True, ((0, 0, 60, 100), (40, 0, 100, 100))).states(page) == {False}  # covered together


def test_undo_and_redo():
    sel = AreaSelection(2, base=False)
    sel.add(0, (0, 0, 10, 10))
    sel.change(0, 0, (5, 5, 15, 15))
    sel.invert(1)
    sel.remove(0, 0)
    assert [sel.undo() for _ in range(3)] == [0, 1, 0]
    assert sel.pages[0].masks == ((0, 0, 10, 10),) and not sel.pages[1].base
    assert sel.redo() == 0 and sel.pages[0].masks == ((5, 5, 15, 15),)
    sel.add(1, (0, 0, 1, 1))
    assert not sel.can_redo()
