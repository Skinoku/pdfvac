import os
import signal
import subprocess
import sys
import time

import numpy as np
import pytest

from pdfedit import ocr
from pdfedit.ocr import parse_hocr
from pdfedit.model import Line, Paragraph, Word

HOCR = """<?xml version="1.0" encoding="UTF-8"?>
<html xmlns="http://www.w3.org/1999/xhtml"><body>
<div class='ocr_page' title='bbox 0 0 1000 1000'>
 <div class='ocr_carea' title="bbox 10 10 500 120">
  <p class='ocr_par' title="bbox 10 10 500 120">
   <span class='ocr_line' title="bbox 10 10 500 50; baseline 0.01 -8; x_size 30">
    <span class='ocrx_word' title='bbox 10 12 100 50; x_wconf 95'>Hello</span>
    <span class='ocrx_word' title='bbox 120 12 220 42; x_wconf 40'><strong>world</strong></span>
   </span>
   <span class='ocr_line' title="bbox 10 80 300 120; baseline 0 -5">
    <span class='ocrx_word' title='bbox 10 80 300 120; x_wconf 90'> </span>
   </span>
  </p>
  <p class='ocr_par' title="bbox 10 200 500 240">
   <span class='ocr_header' title="bbox 10 200 500 240; baseline 0 -6">
    <span class='ocrx_word' title='bbox 10 200 200 240; x_wconf 88'>Title</span>
   </span>
  </p>
 </div>
</div></body></html>"""


def test_parse_hocr_structure_and_baseline():
    pars = parse_hocr(HOCR)
    assert len(pars) == 2  # the blank-only line is dropped, its paragraph survives
    line = pars[0].lines[0]
    assert [w.text for w in line.words] == ["Hello", "world"]
    assert line.words[1].conf == 40
    assert line.baseline == 42  # offset is relative to the bottom of the line box
    assert line.slope == 0.01
    assert pars[1].lines[0].words[0].text == "Title"
    assert pars[0].lines[0].ocr_par != pars[1].lines[0].ocr_par


def test_many_doubtful_words_are_split_over_several_sheets(monkeypatch):
    heights = []

    def fake(sheet, *args, **kwargs):
        heights.append(sheet.shape[0])
        return []

    monkeypatch.setattr(ocr, "recognize", fake)
    ocr._reread([(0, 0, 50, 200)] * 300, np.zeros((300, 100), np.uint8), "eng", 300)
    assert len(heights) > 1 and max(heights) <= ocr.MAX_SHEET


def test_lone_bar_is_the_letter_i_unless_it_is_a_separator():
    def words(bar_height):
        ws = [Word("|", (0, 0, 4, bar_height), 90), Word("certify", (10, 0, 90, 30), 90)]
        ocr.fix_bars([Paragraph([Line(ws, (0, 0, 90, 30))], (0, 0, 90, 30))])
        return ws[0].text

    assert words(24) == "I" and words(40) == "|"


def _cells(conf):
    lines = [Line([Word("N", (100, y, 120, y + 30), conf)], (100, y, 120, y + 30)) for y in (100, 200)]
    return [Paragraph(lines, (100, 100, 120, 230))]


def test_lone_characters_are_read_again_and_never_lost(monkeypatch):
    gray = np.zeros((300, 300), np.uint8)
    pars = _cells(80)
    first = pars[0].lines[0].words[0].box
    monkeypatch.setattr(ocr, "_reread", lambda *a: [Word("2", first, 96)])
    ocr.refine(pars, gray, "eng", 300)
    assert [w.text for p in pars for ln in p.lines for w in ln.words] == ["2", "N"]
    pars = _cells(95)
    monkeypatch.setattr(ocr, "_reread", lambda *a: 1 / 0)  # confident ones are left alone
    ocr.refine(pars, gray, "eng", 300)


def test_words_read_twice_by_overlapping_crops_are_kept_once(monkeypatch):
    first, second = (100, 100, 105, 130), (110, 100, 115, 130)
    line = Line([Word("?", first, 10), Word("?", second, 10)], (100, 100, 115, 130))
    monkeypatch.setattr(ocr, "_reread", lambda *a: [Word("l", first, 90), Word("j", second, 60),
                                                    Word("1", first, 70), Word("i", second, 90)])
    ocr.refine([Paragraph([line], line.box)], np.zeros((300, 300), np.uint8), "eng", 300)
    assert [w.text for w in line.words] == ["l", "i"]


def test_overlapping_words_of_different_lines_are_both_kept(monkeypatch):
    boxes = [(100, 100, 200, 130), (100, 115, 200, 145)]
    lines = [Line([Word("?", b, 10)], b) for b in boxes]
    monkeypatch.setattr(ocr, "_reread", lambda *a: [Word("upper", boxes[0], 96), Word("lower", boxes[1], 94)])
    ocr.refine([Paragraph(lines, (100, 100, 200, 145))], np.zeros((300, 300), np.uint8), "eng", 300)
    assert [[w.text for w in ln.words] for ln in lines] == [["upper"], ["lower"]]


@pytest.mark.parametrize("top", [0, 2])
def test_a_word_read_again_stays_in_its_column(monkeypatch, top):
    box = (300, 0, 400, 30)
    left = Line([Word("left", (0, top, 250, 30), 95), Word("?", box, 10)], (0, top, 400, 30))
    right = Line([Word("right", (500, 0, 900, 30), 95)], (500, 0, 900, 30))
    monkeypatch.setattr(ocr, "_reread", lambda *a: [Word("word", box, 90)])
    ocr.refine([Paragraph([ln], ln.box) for ln in (left, right)], np.zeros((100, 1000), np.uint8), "eng", 300)
    assert [w.text for w in left.words] == ["left", "word"] and len(right.words) == 1


@pytest.mark.parametrize("bar, text", [
    ((7, 44, 34, 48), "±30"),
    (None, "+30"),
    ((7, 44, 110, 48), "+30"),  # an underline
    ((7, 70, 34, 74), "+30"),  # a minus on the next line
    ((60, 44, 87, 48), "+30"),  # under something else
])
def test_plus_with_a_bar_below_is_plus_minus(bar, text):
    ink = np.zeros((120, 160), bool)
    ink[21:24, 10:32] = ink[12:34, 20:23] = True
    ink[10:43, 50:70] = ink[10:43, 75:95] = True  # the digits
    if bar:
        ink[bar[1]:bar[3], bar[0]:bar[2]] = True
    word = Word("+30", (8, 10, 96, 43), 90)
    ocr.fix_plus_minus([Paragraph([Line([word], word.box)], word.box)], ink)
    assert word.text == text


@pytest.mark.parametrize("read, dots, text", [
    ("13110", [(36, 6), (36, 20)], "13:10"),
    ("1310", [(36, 6), (36, 20)], "13:10"),
    ("13110", [], "13110"),
    ("1310", [(36, 20)], "1310"),  # a decimal point
    ("1310", [(20, -9), (36, 20)], "1310"),
    ("3715", [(36, 6), (36, 20)], "3715"),  # no such time: a digit is wrong too
])
def test_time_whose_colon_was_misread(read, dots, text):
    ink = np.zeros((60, 100), bool)
    for x in (0, 17, 46, 63):
        ink[20:46, 5 + x:19 + x] = True
    for x, y in dots:
        ink[20 + y:26 + y, 5 + x:11 + x] = True
    word = Word(read, (5, 20, 82, 46), 60)
    ocr.fix_times([Paragraph([Line([word], word.box)], word.box)], ink)
    assert word.text == text


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
def test_a_stopped_worker_takes_tesseract_with_it(tmp_path):
    fake = tmp_path / "tesseract"
    fake.write_text('#!/bin/sh\necho $$ > "$PIDFILE"\nexec sleep 60\n')
    fake.chmod(0o755)
    pidfile = tmp_path / "pid"
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "PIDFILE": str(pidfile)}
    worker = subprocess.Popen([sys.executable, "-c", "import numpy as np\nfrom pdfedit import ocr\n"
                               "ocr._run(np.zeros((9, 9), np.uint8), [])"], env=env)
    deadline = time.monotonic() + 20
    while not (pidfile.exists() and pidfile.read_text().strip()) and time.monotonic() < deadline:
        time.sleep(0.02)
    pid = int(pidfile.read_text())
    worker.terminate()
    assert worker.wait(5) == -signal.SIGTERM
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def _page(*words):
    """Words as (text, box, ink spans); each on a line of its own, as re-reading may place them."""
    ink = np.zeros((100, 400), bool)
    lines = []
    for text, box, spans in words:
        for x0, x1 in spans:
            ink[box[1]:box[3], x0:x1] = True
        lines.append(Line([Word(text, box, 90)], box))
    return [Paragraph(lines, (0, 0, 400, 100))], ink


def _left(paragraphs):
    return [w.text for p in paragraphs for ln in p.lines for w in ln.words]


LETTERS = [(x, x + 8) for x in range(10, 100, 10)]


def test_a_piece_of_a_word_is_not_a_word():
    pars, ink = _page(("Preflight", (10, 20, 98, 50), LETTERS), ("refli", (20, 24, 68, 48), []), ("igl", (60, 20, 88, 50), []),
                      ("F", (10, 20, 15, 50), []))
    ocr.drop_repeats(pars, ink)
    assert _left(pars) == ["Preflight"] and len(pars[0].lines) == 1


def test_a_word_under_the_stretched_box_of_another_is_kept():
    # "Pax Note" and "data a", the first word's box reaching over the second
    pars, ink = _page(("Pax", (10, 20, 100, 40), [(10, 18), (20, 28), (30, 38)]), ("Note", (50, 20, 100, 40), [(50, 100)]),
                      ("data", (10, 60, 80, 80), [(10, 18), (20, 28), (30, 38), (40, 48)]), ("a", (60, 60, 68, 80), [(60, 68)]))
    ocr.drop_repeats(pars, ink)
    assert _left(pars) == ["Pax", "Note", "data", "a"]


def test_overlapping_halves_are_joined():
    pars, ink = _page(("Profi", (10, 20, 58, 50), LETTERS), ("roficiency", (20, 20, 118, 50), [(100, 118)]))
    ocr.drop_repeats(pars, ink)
    assert _left(pars) == ["Proficiency"]
    assert pars[0].lines[0].words[0].box == (10, 20, 118, 50) == pars[0].lines[0].box


def test_neighbours_that_merely_touch_are_not_joined():
    pars, ink = _page(("sotto", (10, 20, 60, 50), LETTERS), ("ottobre", (58, 20, 128, 50), [(60, 128)]))
    ocr.drop_repeats(pars, ink)
    assert _left(pars) == ["sotto", "ottobre"]


def test_a_joined_word_stretches_its_line():
    pars, ink = _page(("Profi", (10, 18, 58, 55), LETTERS), ("roficiency", (20, 20, 118, 50), [(100, 118)]))
    ocr.drop_repeats(pars, ink)
    assert pars[0].lines[0].words[0].box == (10, 18, 118, 55) == pars[0].lines[0].box


def test_words_with_a_space_between_them_are_not_joined():
    pars, ink = _page(("sotto", (10, 20, 100, 50), [(10, 58)]), ("ottobre", (70, 20, 140, 50), [(70, 138)]))
    ocr.drop_repeats(pars, ink)
    assert _left(pars) == ["sotto", "ottobre"]
