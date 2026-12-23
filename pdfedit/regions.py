"""What is left of the page once the text is gone: clean paper, figures, or a background image."""
from __future__ import annotations

import zlib

import cv2
import numpy as np

from . import imaging
from .model import Box, Figure


def fill_holes(rgb: np.ndarray, mask: np.ndarray, dpi: float) -> np.ndarray:
    """Paints masked pixels with the surrounding colours (normalized convolution, coarse to fine)."""
    filled = rgb.copy()
    todo = mask.copy()
    h, w = mask.shape
    keep = (~mask).astype(np.float32)
    for sigma, f in ((4, 1), (12, 4), (40, 8)):  # wide blurs lose nothing at low resolution
        sigma *= dpi / 300
        size = (max(1, w // f), max(1, h // f))

        def blurred(m: np.ndarray) -> np.ndarray:
            if f == 1:
                return cv2.GaussianBlur(m, (0, 0), sigma)
            small = cv2.GaussianBlur(cv2.resize(m, size, interpolation=cv2.INTER_AREA), (0, 0), sigma / f)
            return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

        k = blurred(keep)
        ok = todo & (k > 0.05)
        weight = k[ok]
        for c in range(3):  # one at a time: three float pages are a lot of memory
            filled[:, :, c][ok] = np.clip(blurred(rgb[:, :, c] * keep)[ok] / weight, 0, 255)
        todo &= ~ok
        if not todo.any():
            break
    if todo.any():
        filled[todo] = 255
    return filled


def tints(clean: np.ndarray, dpi: float, threshold: int = 14) -> np.ndarray:
    """Wide areas of pale colour with a definite edge (table headers, boxes), unlike shadows on the paper."""
    f = 4
    dev = 255 - clean.min(axis=2)
    small = cv2.resize(dev, (max(1, dev.shape[1] // f), max(1, dev.shape[0] // f)), interpolation=cv2.INTER_AREA)
    k = max(3, int(dpi / 10 / f))
    wide = cv2.morphologyEx((small > threshold).astype(np.uint8), cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(wide, connectivity=8)
    ring = 5
    for i in range(1, n):
        x, y, w, h, _ = stats[i]
        win = np.s_[max(0, y - ring):y + h + ring, max(0, x - ring):x + w + ring]
        comp = (labels[win] == i).astype(np.uint8)
        kernel = np.ones((2 * ring + 1, 2 * ring + 1), np.uint8)
        outside = small[win][(cv2.dilate(comp, kernel) > comp)]
        inside = small[win][(cv2.erode(comp, kernel, borderValue=1) < comp)]
        if len(outside) and np.median(inside) - np.median(outside) < 10:
            wide[labels == i] = 0
    return cv2.resize(wide, (dev.shape[1], dev.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)


def _dotted(specks: np.ndarray, dpi: float) -> np.ndarray:
    """Specks lined up in a row: dotted leaders and fill-in lines."""
    row = cv2.morphologyEx(specks, cv2.MORPH_CLOSE, np.ones((1, int(dpi / 15) | 1), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(row, connectivity=8)
    keep = (stats[:, cv2.CC_STAT_WIDTH] > dpi / 8) & (stats[:, cv2.CC_STAT_HEIGHT] < dpi / 25)
    keep[0] = False
    return keep[labels] & (specks > 0)


def content_mask(clean: np.ndarray, dpi: float, printed: np.ndarray | None = None, threshold: int = 45,
                 faint: int = 22) -> np.ndarray:
    """Pixels that are not plain white paper, without specks, except the dots of `printed` areas."""
    mask = (255 - clean.min(axis=2) > threshold).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    # pencil, pale print and hairlines: weak, but darker than the paper right around them
    gray = imaging.to_gray(clean)
    local = cv2.subtract(imaging.background(gray, dpi), cv2.GaussianBlur(gray, (3, 3), 0))
    mask |= (local > faint).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    min_area = max(12, int((dpi / 300) ** 2 * 40))
    small = np.zeros(n, bool)
    small[1:] = stats[1:, cv2.CC_STAT_AREA] < min_area
    specks = small[labels]
    lost = specks & ~_dotted(specks.astype(np.uint8), dpi)
    if printed is not None:
        lost &= ~printed
    mask[lost] = 0
    return mask.astype(bool)


def paper_is_plain(clean: np.ndarray, content: np.ndarray) -> bool:
    paper = clean[::4, ::4][~content[::4, ::4]]
    if paper.size == 0:
        return False
    lum = paper.mean(axis=1)
    return float(255 - np.median(lum)) < 12 and float(lum.std()) < 10


def figure_boxes(content: np.ndarray, dpi: float) -> list[Box]:
    k = max(3, int(dpi / 12))
    grown = cv2.dilate(content.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(grown, connectivity=8)
    boxes = []
    h, w = content.shape
    pad = max(2, int(dpi / 100))
    for i in range(1, n):
        x, y, bw, bh, _ = stats[i]
        comp = (labels[y:y + bh, x:x + bw] == i) & content[y:y + bh, x:x + bw]
        rows, cols = np.nonzero(comp.any(axis=1))[0], np.nonzero(comp.any(axis=0))[0]
        if not len(rows):
            continue
        boxes.append((max(0, x + cols[0] - pad), max(0, y + rows[0] - pad),
                      min(w, x + cols[-1] + 1 + pad), min(h, y + rows[-1] + 1 + pad)))
    return boxes


def encode(crop: np.ndarray, box: Box, quality: int = 80) -> Figure:
    """JPEG for photographic content, lossless Flate for line art; grey when there is no colour."""
    chroma = crop.max(axis=2).astype(np.int16) - crop.min(axis=2)
    lum = crop.mean(axis=2)
    inked = lum < 235
    tinted = inked.any() and np.median(chroma[inked]) >= 8  # pale but even colour
    gray = np.percentile(chroma, 99) < 24 and not tinted
    midtones = ((lum > 50) & (lum < 215)).sum() / max(1, inked.sum())
    pixels = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY) if gray else crop
    if midtones > 0.4:
        data = cv2.imencode(".jpg", pixels if gray else pixels[:, :, ::-1],
                            [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()
        filt = "DCTDecode"
    else:
        data = zlib.compress(np.ascontiguousarray(pixels).tobytes(), 9)
        filt = "FlateDecode"
    return Figure(box, data, filt, "DeviceGray" if gray else "DeviceRGB", 8, (crop.shape[1], crop.shape[0]))


def extract_figures(clean: np.ndarray, content: np.ndarray, dpi: float) -> list[Figure]:
    figures = []
    halo = cv2.dilate(content.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    for box in figure_boxes(content, dpi):
        x0, y0, x1, y1 = box
        crop = clean[y0:y1, x0:x1].copy()
        crop[~halo[y0:y1, x0:x1]] = 255  # margins become exact white, no tinted rectangles
        figures.append(encode(crop, box))
    return figures


def background_image(clean: np.ndarray, dpi: float, target_dpi: float = 150, quality: int = 60) -> Figure:
    f = min(1.0, target_dpi / dpi)
    small = cv2.resize(clean, (max(1, round(clean.shape[1] * f)), max(1, round(clean.shape[0] * f))),
                       interpolation=cv2.INTER_AREA) if f < 1 else clean
    data = cv2.imencode(".jpg", small[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()
    return Figure((0, 0, clean.shape[1], clean.shape[0]), data, "DCTDecode", "DeviceRGB", 8,
                  (small.shape[1], small.shape[0]))


def stencil(coverage: np.ndarray, color, box: Box) -> Figure:
    """Scanned text as 16 shades from white to its colour: far smaller than 8 bits, just as sharp."""
    level = np.round((1 - coverage) * 15).astype(np.uint8)
    if level.shape[1] % 2:
        level = np.pad(level, ((0, 0), (0, 1)), constant_values=15)
    data = zlib.compress((level[:, ::2] << 4 | level[:, 1::2]).tobytes(), 9)
    space = "DeviceGray"
    if any(color):
        shades = bytes(round(c + (255 - c) * i / 15) for i in range(16) for c in color)
        space = f"[/Indexed /DeviceRGB 15 <{shades.hex()}>]"
    return Figure(box, data, "FlateDecode", space, 4, (coverage.shape[1], coverage.shape[0]))
