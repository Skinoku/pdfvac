"""Raster preprocessing: paper/background estimation, binarization, deskew, rules."""
from __future__ import annotations

import cv2
import numpy as np

from .model import RGB, Rule

MIN_CONTRAST = 40  # grey levels between reversed text and its ground
MIN_FLAT = 0.78  # share of the ground close to its median: photos vary more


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


def _reaching_edge(light: np.ndarray, bright: np.ndarray, inner: np.ndarray, edge: int) -> np.ndarray:
    """The ends, in the band around `inner`, of the strokes that leave it: straight on, not along the box's blurred rim."""
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    rim = inner & ~cv2.erode(inner.astype(np.uint8), cross, borderValue=0).astype(bool)
    grown = (light & rim).astype(np.uint8)
    straight = cv2.getStructuringElement(cv2.MORPH_CROSS, (2 * edge + 1, 2 * edge + 1))
    allowed = cv2.dilate(grown, straight) & bright
    for _ in range(edge):
        grown = cv2.dilate(grown, cross) & allowed
    return grown.astype(bool) & ~inner


def flip_reversed(gray: np.ndarray, norm: np.ndarray, dpi: float) -> np.ndarray:
    """Makes light text on dark filled boxes dark on white in `norm`, in place. Returns the mask of those boxes."""
    flipped = np.zeros(gray.shape, bool)
    smooth = cv2.GaussianBlur(gray, (0, 0), dpi / 300)
    # long runs only: the outlines of tables and forms would tie a box to what is around it
    run = cv2.getStructuringElement(cv2.MORPH_RECT, (int(dpi / 10), 1))
    solid = cv2.morphologyEx((smooth < 190).astype(np.uint8), cv2.MORPH_OPEN, run)
    outlines, _ = cv2.findContours(solid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    edge = max(2, int(dpi / 100))
    for outline in outlines:
        x, y, w, h = cv2.boundingRect(outline)
        if w < dpi / 4 or h < dpi / 15:
            continue
        # the hull, as letters that touch the edge of the box open its outline
        hull = cv2.convexHull(outline)
        if cv2.contourArea(hull) < 0.85 * (w - 1) * (h - 1) or cv2.contourArea(outline) < 0.5 * cv2.contourArea(hull):
            continue
        box = cv2.fillConvexPoly(np.zeros((h, w), np.uint8), hull - (x, y), 1)
        inner = cv2.erode(box, np.ones((2 * edge + 1, 2 * edge + 1), np.uint8), borderValue=0).astype(bool)
        win = np.s_[y:y + h, x:x + w]
        values = smooth[win][inner]
        if not len(values):
            continue
        ground = float(np.median(values))
        light = inner & (smooth[win] > ground + MIN_CONTRAST)
        share = light.sum() / len(values)
        if not 0.002 < share < 0.45 or (values < ground - MIN_CONTRAST).mean() > share / 4:
            continue
        rest = values[values <= ground + MIN_CONTRAST]
        flat = (np.abs(rest - ground) < 15).mean()
        _, _, stats, _ = cv2.connectedComponentsWithStats(light.astype(np.uint8), connectivity=8)
        letters = (stats[1:, cv2.CC_STAT_HEIGHT] > dpi / 40).sum()
        # a photo, or the holes and notches of a big black letter
        if flat < MIN_FLAT or letters < (3 if w > 1.5 * h else 6):
            continue
        ground += min(20.0, 1.5 * float(rest.std()))
        text = np.clip((gray[win] - ground) / (np.percentile(gray[win][light], 75) - ground), 0, 1)
        y0, x0 = max(0, y - edge), max(0, x - edge)
        around = np.s_[y0:y + h + edge, x0:x + w + edge]
        zone = np.zeros(gray[around].shape, np.uint8)
        zone[y - y0:y - y0 + h, x - x0:x - x0 + w] = box
        norm[around][cv2.dilate(zone, np.ones((2 * edge + 1, 2 * edge + 1), np.uint8)) > 0] = 255
        bright = box & (smooth[win] > np.median(values) + MIN_CONTRAST)
        shown = inner | _reaching_edge(light, bright, inner, edge)
        norm[win][shown] = (255 * (1 - text[shown])).astype(np.uint8)
        flipped[win] |= box > 0
    return flipped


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
