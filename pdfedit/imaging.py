"""Raster preprocessing: paper/background estimation, binarization, deskew, rules."""
from __future__ import annotations

import cv2
import numpy as np

from .model import RGB, Rule


def to_gray(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def background(gray: np.ndarray, dpi: float) -> np.ndarray:
    """Page brightness with the text removed (grayscale closing at low resolution)."""
    f = 4
    small = cv2.resize(gray, (gray.shape[1] // f, gray.shape[0] // f), interpolation=cv2.INTER_AREA)
    k = max(3, int(dpi / 300 * 41 / f) | 1)  # wider than the thickest body-text stroke
    closed = cv2.morphologyEx(small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    closed = cv2.medianBlur(closed, 5)
    return cv2.resize(closed, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_LINEAR)


def normalize(gray: np.ndarray, bg: np.ndarray) -> np.ndarray:
    """Flattens uneven illumination: paper becomes 255."""
    out = gray.astype(np.float32) * 255.0 / np.maximum(bg.astype(np.float32), 1.0)
    return np.clip(out, 0, 255).astype(np.uint8)


def paper_color(rgb: np.ndarray, gray: np.ndarray) -> RGB:
    rgb, gray = rgb[::4, ::4], gray[::4, ::4]
    bright = gray >= np.percentile(gray, 60)
    return tuple(int(v) for v in np.median(rgb[bright], axis=0))


def white_balance(rgb: np.ndarray, paper: RGB) -> np.ndarray:
    levels = np.arange(256, dtype=np.float32)[:, None] * (255.0 / np.maximum(np.array(paper, np.float32), 1))
    return cv2.LUT(rgb, np.clip(levels, 0, 255).astype(np.uint8)[:, None, :])


def binarize(norm: np.ndarray) -> np.ndarray:
    t, _ = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return (norm <= t) & (norm < 200)


def skew_angle(ink: np.ndarray, max_deg: float = 5.0) -> float:
    """Text-line angle in degrees (positive = counter-clockwise), via projection profiles."""
    f = 4
    small = cv2.resize(ink.astype(np.uint8), (ink.shape[1] // f, ink.shape[0] // f), interpolation=cv2.INTER_AREA)
    ys, xs = np.nonzero(small)
    if len(ys) < 200:
        return 0.0
    if len(ys) > 200_000:
        pick = np.random.default_rng(0).choice(len(ys), 200_000, replace=False)
        ys, xs = ys[pick], xs[pick]
    xs = xs - small.shape[1] / 2

    def score(deg: float) -> float:
        a = np.deg2rad(deg)
        proj = np.round(ys * np.cos(a) + xs * np.sin(a)).astype(np.int64)
        hist = np.bincount(proj - proj.min())
        return float(np.dot(hist, hist))

    best = max(np.arange(-max_deg, max_deg + 1e-9, 0.25), key=score)
    best = max(np.arange(best - 0.25, best + 0.25 + 1e-9, 0.025), key=score)
    return float(best)


def rotate(img: np.ndarray, deg: float, fill, center: tuple[float, float] | None = None) -> np.ndarray:
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D(center or (w / 2, h / 2), deg, 1.0)
    interp = cv2.INTER_NEAREST if img.dtype == bool else cv2.INTER_CUBIC
    src = img.astype(np.uint8) if img.dtype == bool else img
    out = cv2.warpAffine(src, m, (w, h), flags=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=fill)
    return out.astype(bool) if img.dtype == bool else out


def crossing_ink(ink: np.ndarray, rule_mask: np.ndarray, dpi: float) -> np.ndarray:
    """Pixels of the rules where a letter goes through, like the g and p of underlined words."""
    k = max(5, int(dpi * 0.05)) | 1
    rest = (ink & ~rule_mask).astype(np.uint8)
    return cv2.morphologyEx(rest, cv2.MORPH_CLOSE, np.ones((k, 1), np.uint8)).astype(bool) & rule_mask


def find_rules(ink: np.ndarray, norm: np.ndarray, rgb: np.ndarray, dpi: float) -> tuple[list[Rule], np.ndarray]:
    """Long thin straight lines on plain paper. Returns the rules and their pixel mask."""
    min_len = int(dpi * 0.3)
    gap = max(3, int(dpi * 0.02))
    max_thick = max(2, int(dpi * 0.025))
    mask = np.zeros(ink.shape, bool)
    rules: list[Rule] = []
    ink8 = ink.astype(np.uint8)
    midtone = ((norm > 60) & (norm < 200)).astype(np.uint8)
    dark = (norm < 230).astype(np.float32)
    for horizontal in (True, False):
        k = (min_len, 1) if horizontal else (1, min_len)
        lines = cv2.morphologyEx(ink8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, k))
        # faint lines scan broken: join their pieces, which must be longer than any letter's stroke
        piece, bridge = ((n, 1) if horizontal else (1, n) for n in (min_len // 2, gap))
        pieces = cv2.morphologyEx(ink8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, piece))
        joined = cv2.morphologyEx(pieces, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, bridge))
        k = tuple(3 * n if n > 1 else 1 for n in k)  # not the strokes of a big title
        lines |= cv2.morphologyEx(joined, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, k))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(lines, connectivity=8)
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            length, thick = (w, h) if horizontal else (h, w)
            thick = area / max(length, 1)
            if thick > max_thick:
                continue
            pad = int(3 * thick + 3)
            y0, y1 = max(0, y - pad), min(ink.shape[0], y + h + pad)
            x0, x1 = max(0, x - pad), min(ink.shape[1], x + w + pad)
            if midtone[y0:y1, x0:x1].mean() > 0.3:  # inside a photo
                continue
            if horizontal:
                sides = (dark[y0:y, x:x + w], dark[y + h:y1, x:x + w])
            else:
                sides = (dark[y:y + h, x0:x], dark[y:y + h, x + w:x1])
            if any(side.size == 0 or side.mean() > 0.85 for side in sides):  # edge of a filled area
                continue
            comp = labels[y:y + h, x:x + w] == i
            mask[y:y + h, x:x + w] |= comp
            color = tuple(int(v) for v in np.median(rgb[y:y + h, x:x + w][comp & ink[y:y + h, x:x + w]], axis=0))
            if horizontal:
                ys = np.nonzero(comp)[0]
                cy = y + float(ys.mean()) + 0.5
                rules.append(Rule(x, cy, x + w, cy, thick, color))
            else:
                xs = np.nonzero(comp)[1]
                cx = x + float(xs.mean()) + 0.5
                rules.append(Rule(cx, y, cx, y + h, thick, color))
    # grown so the anti-aliased edges go too
    mask = cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    return rules, mask
