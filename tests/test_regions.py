import cv2
import numpy as np

from pdfedit import imaging, regions

DPI = 300


def _paper(h=600, w=900):
    return np.full((h, w, 3), 255, np.uint8)


def test_pale_print_and_hairlines_are_content():
    page = _paper()
    cv2.putText(page, "pale", (100, 200), cv2.FONT_HERSHEY_SIMPLEX, 2, (215, 215, 225), 4)
    cv2.line(page, (100, 400), (800, 400), (200, 200, 200), 2)
    content = regions.content_mask(page, DPI)
    assert content[100:220, 100:300].any()
    assert content[398:403, 100:800].any(axis=0).mean() > 0.95


def test_tinted_box_is_content_but_a_shadow_is_not():
    page = _paper()
    page[100:200, 100:800] = (225, 235, 235)
    assert regions.tints(page, DPI)[120:180, 120:780].all()
    shadow = np.linspace(255, 215, 900).astype(np.uint8)
    shaded = np.repeat(np.repeat(shadow[None, :, None], 600, 0), 3, 2)
    assert not regions.tints(shaded, DPI).any()


def test_pale_tint_keeps_its_colour():
    crop = np.full((100, 100, 3), (220, 232, 232), np.uint8)
    assert regions.encode(crop, (0, 0, 100, 100)).colorspace == "DeviceRGB"


def _rules(page):
    page = cv2.GaussianBlur(page, (3, 3), 0)
    gray = imaging.to_gray(page)
    norm = imaging.normalize(gray, imaging.background(gray, DPI))
    ink = imaging.binarize(norm)
    return ink, *imaging.find_rules(ink, norm, page, DPI)


def test_broken_line_is_one_rule_and_text_is_none():
    page = _paper()
    for x in range(100, 800, 70):
        cv2.line(page, (x, 400), (x + 65, 400), (0, 0, 0), 3)
    cv2.putText(page, "EEE FFF TTT ZZZ", (100, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 0), 4)
    _, rules, mask = _rules(page)
    assert len(rules) == 1 and rules[0].x1 - rules[0].x0 > 650
    assert not mask[:300].any()


def test_descender_survives_its_underline():
    page = _paper()
    cv2.line(page, (100, 300), (800, 300), (0, 0, 0), 4)
    cv2.line(page, (400, 270), (400, 320), (0, 0, 0), 5)
    ink, _, mask = _rules(page)
    crossing = imaging.crossing_ink(ink, mask, DPI)
    assert crossing[300, 400] and not crossing[300, 200]


def test_dotted_leader_and_kept_dots_are_not_specks():
    page = _paper()
    for x in range(100, 400, 12):
        page[300:304, x:x + 4] = 60
    page[100:104, 700:704] = 60
    page[500:504, 700:704] = 60
    kept = np.zeros(page.shape[:2], bool)
    kept[490:510, 690:710] = True
    content = regions.content_mask(page, DPI, kept)
    assert content[301, 100:400].any() and content[501, 701]
    assert not content[90:110].any()
