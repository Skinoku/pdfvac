import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from pdfedit import match
from pdfedit.fonts import FontCatalog
from pdfedit.model import Line, Paragraph, Word

TEXT = "The committee approved the annual budget yesterday"


def _scan_line(face, size_px, text=TEXT):
    font = ImageFont.truetype(face.path, size_px, index=face.index)
    img = Image.new("L", (int(size_px * len(text) * 0.7) + 100, int(size_px * 2)), 255)
    d = ImageDraw.Draw(img)
    words, x, base = [], 40.0, int(size_px * 1.4)
    for t in text.split():
        x0, y0, x1, y1 = d.textbbox((x, base), t, font=font, anchor="ls")
        d.text((x, base), t, font=font, fill=0, anchor="ls")
        words.append(Word(t, (int(x0) - 1, int(y0) - 1, int(x1) + 1, int(y1) + 1), 96))
        x += font.getlength(t + " ")
    a = np.asarray(img)
    return a, words, base


@pytest.mark.parametrize("family", ["Times New Roman", "Arial", "Courier New"])
def test_family_size_and_baseline(family):
    cat = FontCatalog.system()
    if family not in cat.families:
        pytest.skip(f"{family} not installed")
    face = cat.face(family, False, False)
    gray, words, base = _scan_line(face, 46)
    dark = (255 - gray).astype(np.float32) / 255
    ink = gray < 128
    line = Line(words, (0, 0, gray.shape[1], gray.shape[0]))
    samples = {id(w): s for w in words if (s := match.measure(w, dark, ink, line.box))}
    match.assign([Paragraph([line], line.box)], samples, cat, 300)
    assert {w.face.family for w in words} == {family}
    assert not any(w.face.bold or w.face.italic for w in words)
    assert abs(line.size_px - 46) / 46 < 0.02
    assert abs(line.baseline - base) < 1.5


def test_paragraph_without_measurable_ink_still_gets_a_size():
    line = Line([Word("ghost", (100, 100, 180, 130), 50)], (100, 100, 180, 130), baseline=125)
    match.assign([Paragraph([line], line.box)], {}, FontCatalog.system(), 300)
    assert line.size_px > 0 and line.words[0].origin_x == 100


def test_a_slant_needs_evidence(monkeypatch):
    cat = FontCatalog.system()
    if "Arial" not in cat.families or not cat.has_style("Arial", False, True):
        pytest.skip("Arial not installed")
    gray, words, _ = _scan_line(cat.face("Arial", False, False), 46, "02/03/2028")
    dark, line = (255 - gray).astype(np.float32) / 255, Line(words, (0, 0, gray.shape[1], gray.shape[0]))
    sample = match.measure(words[0], dark, gray < 128, line.box)
    real = match.score
    for lead, italic in ((0.02, False), (0.2, True)):
        def score(s, face, size=None, lead=lead):
            dist, px, g = real(s, face, size)
            return (0.3 - lead * face.italic + face.bold, px, g)
        monkeypatch.setattr(match, "score", score)
        match.assign([Paragraph([line], line.box)], {id(words[0]): sample}, cat, 300)
        assert words[0].face.italic == italic


@pytest.mark.parametrize("scanned, tracking", [(1.0, 0), (1.01, 0), (0.9, -1), (1.1, 1)])
def test_words_keep_their_scanned_width(scanned, tracking):
    cat = FontCatalog.system()
    face, texts = cat.face(cat.families[0], False, False), ["budget", "yearly", "report"]
    words, x = [], 0
    for i, text in enumerate(texts):
        width = match.canon(face, text).cov.shape[1] * (scanned if i == 2 else 1)
        words.append(Word(text, (x, 0, x + 1, 40), 95, ink=(x, 0, x + round(width), 40), face=face))
        x += 400
    line = Line(words, (0, 0, x, 40), size_px=match.CANON)
    match.place_line(line)
    assert [w.tracking for w in words[:2]] == [0, 0]
    assert np.sign(words[2].tracking) == tracking
    if scanned == 0.9:
        g = match.canon(face, "report")
        assert g.cov.shape[1] + 5 * words[2].tracking == pytest.approx(words[2].ink[2] - words[2].ink[0])
