"""What is left of the page once the text is gone: clean paper, figures, or a background image."""
from __future__ import annotations

import zlib

import cv2
import numpy as np

from .model import Box, Figure


def fill_holes(rgb: np.ndarray, mask: np.ndarray, dpi: float) -> np.ndarray:
    """Paints masked pixels with the surrounding colours (normalized convolution, coarse to fine)."""
    out = rgb.astype(np.float32)
    keep = (~mask).astype(np.float32)
    filled = out.copy()
    todo = mask.copy()
    for sigma in (dpi / 300 * 4, dpi / 300 * 12, dpi / 300 * 40):
        w = cv2.GaussianBlur(keep, (0, 0), sigma)
        acc = cv2.GaussianBlur(out * keep[..., None], (0, 0), sigma)
        ok = todo & (w > 0.05)
        filled[ok] = acc[ok] / w[ok][:, None]
        todo &= ~ok
        if not todo.any():
            break
    if todo.any():
        filled[todo] = 255
    return np.clip(filled, 0, 255).astype(np.uint8)


def content_mask(clean: np.ndarray, dpi: float, threshold: int = 45) -> np.ndarray:
    """Pixels that are not plain white paper, without specks."""
    dev = 255 - clean.min(axis=2)
    mask = (dev > threshold).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    min_area = max(12, int((dpi / 300) ** 2 * 40))
    small = np.zeros(n, bool)
    small[1:] = stats[1:, cv2.CC_STAT_AREA] < min_area
    mask[small[labels]] = 0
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
    gray = np.percentile(chroma, 99) < 24
    lum = crop.mean(axis=2)
    inked = lum < 235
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
