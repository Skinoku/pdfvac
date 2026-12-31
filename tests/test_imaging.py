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


def _flip(gray):
    norm = imaging.normalize(gray, imaging.background(gray, 300))
    return imaging.flip_reversed(gray, norm, 300), norm


def test_light_text_on_a_dark_box_is_flipped():
    gray = np.full((400, 1200), 255, np.uint8)
    gray[100:150, 100:1100] = 130
    cv2.putText(gray, "REVERSED", (120, 141), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 255, 4)
    cv2.putText(gray, "normal", (120, 250), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 0, 4)
    before = imaging.normalize(gray, imaging.background(gray, 300))
    flipped, norm = _flip(gray)
    assert flipped[125, 600] and not flipped[240].any()
    assert norm[125, 900] == 255 and norm[105:145, 120:400].min() < 30
    assert (norm[200:] == before[200:]).all()


def test_letters_touching_the_edge_of_the_box_are_flipped():
    gray = np.full((400, 1200), 255, np.uint8)
    gray[100:150, 100:1100] = 130
    for x in range(200, 900, 40):
        gray[96:140, x:x + 8] = 255
    flipped, norm = _flip(gray)
    assert flipped[125, 600] and norm[125, 204] < 30
    assert norm[101:125, 204].max() < 30
    assert (norm[100:150, 920:1100] == 255).all() and (norm[140:150, 220:900] == 255).all()


def test_ink_just_outside_a_flipped_box_is_kept():
    for ground in (130, 20):
        gray = np.full((400, 1200), 255, np.uint8)
        gray[100:150, 100:1100] = ground
        cv2.putText(gray, "REVERSED", (120, 141), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 255, 4)
        gray[152:154, 700:720] = 0
        blurred = cv2.GaussianBlur(gray, (0, 0), 0.7)
        flipped, norm = _flip(blurred)
        assert flipped[125, 600]
        assert norm[152:154, 702:718].max() < 128
        assert (norm[150:156, 200:690] == 255).all()


def test_big_full_stops_are_flipped_with_their_letters():
    gray = np.full((400, 1200), 255, np.uint8)
    gray[100:250, 100:1100] = 130
    cv2.putText(gray, "REVERSED", (120, 210), cv2.FONT_HERSHEY_SIMPLEX, 3, 255, 12)
    gray[190:212, 800:822] = 255
    norm = _flip(gray)[1]
    assert norm[193:209, 803:819].max() < 30


def test_the_dark_border_of_a_flipped_box_is_dropped():
    gray = np.full((400, 1200), 255, np.uint8)
    gray[100:150, 100:1100] = 60
    gray[103:147, 103:1097] = 140
    gray[103:106, 500:560] = 60
    cv2.putText(gray, "REVERSED", (120, 139), cv2.FONT_HERSHEY_SIMPLEX, 1, 255, 4)
    flipped, norm = _flip(gray)
    assert flipped[125, 600] and (norm[97:153, 400:1090] == 255).all()


def test_smudged_and_blurred_letters_are_flipped():
    gray = np.full((400, 1200), 255, np.uint8)
    gray[100:160, 100:1100] = 130
    cv2.putText(gray, "REVERSED", (420, 148), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 255, 4)
    gray[112:148, 200:230] = 255
    gray[124:128, 206:222] = 60
    for x in (300, 307, 314):
        gray[132:148, x:x + 5] = 255
    gray[132:135, 300:319] = 255
    norm = _flip(cv2.GaussianBlur(gray, (0, 0), 0.8))[1]
    assert norm[114:120, 204:226].max() < 60 and norm[125:127, 208:220].min() == 255
    assert norm[136:146, 302].max() < 100


def _form_panel(ground):
    gray = np.full((500, 1200), 255, np.uint8)
    gray[50:450, 100:1100] = ground
    for y in (80, 170, 260, 350):
        cv2.putText(gray, "Name", (120, y + 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 0, 4)
        gray[y:y + 55, 400:900] = 255
        cv2.putText(gray, "Rossi 1980", (420, y + 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 0, 4)
    return gray


def test_dark_ink_in_a_flipped_box_stays_dark():
    gray = _form_panel(130)
    gray[90:130, 120:300] = 130
    cv2.putText(gray, "REVERSED HEADING", (420, 440), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 255, 4)
    for y in (170, 260, 350):
        gray[y - 5:y + 60, 110:390] = 130
    cv2.putText(gray, "x", (120, 210), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 0, 4)
    flipped, norm = _flip(gray)
    assert flipped[425, 600] and not flipped[100, 600]
    ink = norm < 128
    light = gray[410:445, 415:900] == 255
    assert ink[410:445, 415:900][light].mean() > 0.9
    for area in (np.s_[175:220, 110:200], np.s_[85:130, 405:895]):
        dark = gray[area] == 0
        assert ink[area][dark].mean() > 0.9 and ink[area][~dark].mean() < 0.05


def test_what_is_not_reversed_text_is_not_flipped():
    plain = np.full((400, 1200), 255, np.uint8)
    plain[100:150, 100:1100] = 130
    dark_text = plain.copy()
    cv2.putText(dark_text, "TOTAL", (120, 141), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 0, 4)
    letter = np.full((400, 1200), 255, np.uint8)
    cv2.putText(letter, "B", (100, 350), cv2.FONT_HERSHEY_SIMPLEX, 11, 0, 60)
    photo = np.full((400, 1200), 255, np.uint8)
    yy, xx = np.mgrid[0:300, 0:900]
    photo[50:350, 100:1000] = (110 + 70 * np.sin(xx / 40) * np.cos(yy / 30)).astype(np.uint8)
    panels = [_form_panel(ground) for ground in (90, 130, 170)]
    empty_fields = plain.copy()
    for x in range(200, 1000, 200):
        empty_fields[110:140, x:x + 100] = 255
    for gray in (plain, dark_text, letter, photo, _text_lines(), empty_fields, *panels):
        assert not _flip(gray)[0].any()
