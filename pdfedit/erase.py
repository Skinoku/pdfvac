"""Removes the converted areas from the images of a page that keeps the rest of its content."""
from __future__ import annotations

import cv2
import numpy as np
import pymupdf

from .areas import Rect, pdf_to_view

JPEG = [cv2.IMWRITE_JPEG_QUALITY, 95, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]


def _outside(info: dict, to_pdf: pymupdf.Matrix, shown: list[Rect]) -> np.ndarray:
    """The pixels of a placed image whose centre is in none of the rectangles that stay visible."""
    w, h = info["width"], info["height"]
    m = pymupdf.Matrix(1 / w, 1 / h) * pymupdf.Matrix(info["transform"]) * to_pdf
    u, v = np.arange(w, dtype=np.float32)[None, :] + 0.5, np.arange(h, dtype=np.float32)[:, None] + 0.5
    x, y = m.a * u + m.c * v + m.e, m.b * u + m.d * v + m.f
    keep = np.zeros((h, w), bool)
    for x0, y0, x1, y1 in shown:
        keep |= (x >= x0) & (x < x1) & (y >= y0) & (y < y1)
    return ~keep


def is_bilevel(doc: pymupdf.Document, xref: int) -> bool:
    return doc.xref_get_key(xref, "ImageMask")[1] == "true" or (
        doc.xref_get_key(xref, "BitsPerComponent")[1] == "1"
        and doc.xref_get_key(xref, "ColorSpace")[1] == "/DeviceGray")


def erase_bilevel(doc: pymupdf.Document, xref: int, erased: np.ndarray) -> bool:
    h, w = erased.shape
    stride = (w + 7) // 8
    data = doc.xref_stream(xref)
    if data is None or len(data) < stride * h:
        return False
    bits = np.frombuffer(data, np.uint8, stride * h).reshape(h, stride)
    inverted = doc.xref_get_key(xref, "Decode")[1].replace(" ", "").startswith("[1")
    mask = np.packbits(erased, axis=1)
    # 1 is white in a picture and unpainted in a stencil, unless Decode swaps them
    bits = bits & ~mask if inverted else bits | mask
    doc.update_stream(xref, bits.tobytes(), compress=True)
    doc.xref_set_key(xref, "DecodeParms", "null")
    return True


def image_pixels(doc: pymupdf.Document, xref: int) -> np.ndarray | None:
    """Height x width x 1 (gray) or 3 (RGB), without transparency."""
    pix = pymupdf.Pixmap(doc, xref)
    if pix.alpha:
        pix = pymupdf.Pixmap(pix, 0)
    if pix.colorspace is None:
        return None
    if pix.colorspace.n not in (1, 3):
        pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.stride)[:, :pix.w * pix.n].reshape(pix.h, pix.w, pix.n)


def erase_pixels(doc: pymupdf.Document, xref: int, erased: np.ndarray, fill=None) -> bool:
    """fill: gives the value of the erased pixels from the image's own ones; white by default."""
    if doc.xref_get_key(xref, "Mask")[0] == "array":  # a range of colours that is transparent: rewriting shifts them
        return False
    jpeg = "DCTDecode" in doc.xref_get_key(xref, "Filter")[1]
    px = image_pixels(doc, xref)
    if px is None or px.shape[:2] != erased.shape:
        return False
    px = px.copy()
    gray = px.shape[2] == 1
    px[erased] = 255 if fill is None else fill(px, erased)
    space = "/DeviceGray" if gray else "/DeviceRGB"
    if jpeg:
        data = cv2.imencode(".jpg", px if gray else px[:, :, ::-1], JPEG)[1]
        doc.update_stream(xref, data.tobytes(), compress=False)
        doc.xref_set_key(xref, "Filter", "/DCTDecode")
    else:
        doc.update_stream(xref, px.tobytes(), compress=True)
    for key, value in (("ColorSpace", space), ("BitsPerComponent", "8"), ("Decode", "null"), ("DecodeParms", "null")):
        doc.xref_set_key(xref, key, value)
    return True


def erase_converted(page: pymupdf.Page, shown: list[Rect]) -> bool:
    """Erases from the images what lies outside `shown` (PDF coordinates).

    False when something else than those images may still show there, so it has to be clipped away."""
    doc = page.parent
    direct = {it[0] for it in page.get_images(full=True) if it[9] == 0}
    placed = page.get_image_info(xrefs=True)
    xrefs = [info["xref"] for info in placed]
    complete = not page.get_drawings() and not page.get_xobjects()
    to_pdf = ~pdf_to_view(page, 0)
    for info in placed:
        xref = info["xref"]
        if xref not in direct or xrefs.count(xref) > 1:  # inline, or erasing it here would also do so elsewhere
            complete = False
            continue
        erased = _outside(info, to_pdf, shown)
        if not erased.any():
            continue
        done = erase_bilevel(doc, xref, erased) if is_bilevel(doc, xref) else erase_pixels(doc, xref, erased)
        complete &= done
    return complete
