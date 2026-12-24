import cv2
import numpy as np

from pdfedit import imaging


def _text_lines(h=1200, w=1000):
    img = np.full((h, w), 255, np.uint8)
    for y in range(100, h - 100, 60):
        for x in range(80, w - 120, 70):
            cv2.rectangle(img, (x, y), (x + 50, y + 25), 0, -1)
    return img


def test_skew_angle_recovers_rotation():
    img = _text_lines()
    m = cv2.getRotationMatrix2D((500, 600), 1.5, 1.0)
    rotated = cv2.warpAffine(img, m, (1000, 1200), borderValue=255)
    assert abs(imaging.skew_angle(rotated < 128) - 1.5) < 0.1


def test_rules_found_but_not_photo_edges():
    gray = np.full((600, 900), 255, np.uint8)
    gray[99:102, 100:700] = 0  # a 3 px rule
    yy, xx = np.mgrid[0:200, 0:400]
    gray[300:500, 200:600] = (60 + (xx * 0.4) + 40 * np.sin(yy / 9)).astype(np.uint8)  # photo
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    rules, mask = imaging.find_rules(gray < 128, gray, rgb, 300)
    assert len(rules) == 1
    r = rules[0]
    assert r.y0 == r.y1 and abs(r.y0 - 100.5) < 1.5 and 2 <= r.width <= 4
    assert mask[100, 400] and not mask[400, 400]


def test_paper_color_on_pure_white_page():
    gray = _text_lines()
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    assert imaging.paper_color(rgb, gray) == (255, 255, 255)


def test_two_level_and_blank_pages():
    page = np.full((50, 50), 255, np.uint8)
    assert not imaging.binarize(page).any()
    page[:10] = 0
    assert (imaging.binarize(page) == (page == 0)).all()
