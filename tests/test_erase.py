import io

import numpy as np
import pymupdf
import pytest
from PIL import Image

from pdfedit.areas import PageAreas, pdf_to_view
from pdfedit.erase import erase_converted
from pdfedit.writer import _remove_text

RIGHT = pymupdf.Rect(100, 0, 200, 100)  # of a 200 x 100 page: what stays


def _page(pixels, fmt, rotation=0):
    buf = io.BytesIO()
    pixels.save(buf, fmt, **({"quality": 95} if fmt == "JPEG" else {}))
    page = pymupdf.open().new_page(width=200, height=100)
    page.insert_image(page.rect, stream=buf.getvalue(), rotate=rotation, keep_proportion=False)
    return page


def _shown(page):
    return [tuple(RIGHT * ~pdf_to_view(page, 0))]


def _gray(page):
    pix = page.get_pixmap(colorspace=pymupdf.csGRAY)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w)


@pytest.mark.parametrize("mode, fmt", [("RGB", "JPEG"), ("L", "JPEG"), ("RGB", "PNG"), ("1", "PNG")])
@pytest.mark.parametrize("rotation", [0, 90])
def test_only_the_converted_side_is_erased(mode, fmt, rotation):
    page = _page(Image.new("RGB", (401, 203), (40, 40, 40)).convert(mode, dither=0), fmt, rotation)
    before = _gray(page).astype(int)
    assert erase_converted(page, _shown(page))
    after = _gray(page).astype(int)
    assert (after[:, :98] == 255).all()
    assert np.abs(after[:, 102:] - before[:, 102:]).max() <= 2


@pytest.mark.parametrize("decode, painted", [("[0 1]", 0), ("[1 0]", 1)])
def test_stencils_become_transparent(decode, painted):
    page = _page(Image.new("1", (400, 200), painted), "PNG")
    doc, xref = page.parent, page.get_images()[0][0]
    doc.xref_set_key(xref, "ImageMask", "true")
    doc.xref_set_key(xref, "ColorSpace", "null")
    doc.xref_set_key(xref, "Decode", decode)
    page = doc.reload_page(page)
    assert (_gray(page) == 0).all()
    assert erase_converted(page, _shown(page))
    gray = _gray(page)
    assert (gray[:, :98] == 255).all() and (gray[:, 102:] == 0).all()


def test_images_that_stay_whole_are_not_recompressed():
    page = _page(Image.new("RGB", (400, 200), (40, 40, 40)), "JPEG")
    xref = page.get_images()[0][0]
    before = page.parent.xref_stream_raw(xref)
    assert erase_converted(page, [(-1, -1, 201, 101)])
    assert page.parent.xref_stream_raw(xref) == before


def test_other_content_still_needs_a_clip():
    page = _page(Image.new("RGB", (400, 200), (40, 40, 40)), "JPEG")
    page.draw_line((0, 0), (200, 100))
    assert not erase_converted(page, _shown(page))


def test_an_image_placed_twice_is_left_alone():
    page = _page(Image.new("RGB", (400, 200), (40, 40, 40)), "JPEG")
    page.insert_image(pymupdf.Rect(0, 0, 50, 50), xref=page.get_images()[0][0])
    assert not erase_converted(page, _shown(page))
    assert (_gray(page)[60:, :98] < 60).all()


@pytest.mark.parametrize("rotate", [0, 90])
def test_short_words_of_an_old_text_layer_are_removed_whole(rotate):
    page = pymupdf.open().new_page()
    page.insert_text((100, 300), "di la is firmare", fontsize=12, render_mode=3, rotate=rotate)
    page.insert_text((300, 300), "resta", fontsize=12)
    page = page.parent.reload_page(page)
    _remove_text(page, PageAreas(False, ((0, 0, 250, 842),)))
    assert [w[4] for w in page.get_text("words")] == ["resta"]


def test_transparent_colours_are_left_to_the_clip():
    img = Image.new("RGB", (400, 200), (40, 40, 40))
    img.paste((0, 255, 0), (200, 50, 400, 150))
    page = _page(img, "PNG")
    doc, xref = page.parent, page.get_images()[0][0]
    doc.xref_set_key(xref, "Mask", "[0 0 255 255 0 0]")
    page = doc.reload_page(page)
    before = page.get_pixmap().samples
    assert not erase_converted(page, _shown(page))
    assert page.get_pixmap().samples == before
