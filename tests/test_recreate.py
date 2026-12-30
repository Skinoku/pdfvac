import io
from pathlib import Path

import numpy as np
import pymupdf
import pytest
from fontTools.ttLib import TTFont

from pdfedit import match, recreate
from pdfedit.clearscan import Options, convert
from pdfedit.editor.document import EditableDocument
from pdfedit.editor.typeset import Para, Span
from pdfedit.fonts import FontCatalog, metrics
from pdfedit.match import canon

from .conftest import needs_tesseract
from .synth import BODY, BODY2, _wrap, installed, make_born_digital, scan

DISTINCTIVE = ("Comic Sans MS", "Rockwell", "Garamond", "Georgia", "DejaVu Serif")


@pytest.fixture(scope="module")
def converted(tmp_path_factory):
    """Two scanned pages in a font hidden from the catalog, converted: (font, output, stats)."""
    full = FontCatalog.system()
    family = next((f for f in DISTINCTIVE if f in full.families), None)
    if family is None:
        pytest.skip("no distinctive font installed")
    face = full.face(family, False, False)
    doc = pymupdf.open()
    for text in (BODY + " " + BODY2, BODY2 + " " + BODY):
        page = doc.new_page(width=595, height=842)
        page.insert_font(fontname="F", fontfile=face.path)
        for i, ln in enumerate(_wrap(text, pymupdf.Font(fontfile=face.path), 11, 451)):
            page.insert_text((72, 120 + 15 * i), ln, fontname="F", fontsize=11)
    tmp = tmp_path_factory.mktemp("recreate")
    (tmp / "scan.pdf").write_bytes(scan(doc.tobytes()))
    hidden = FontCatalog({f: {(x.bold, x.italic): x for x in full.faces if x.family == f}
                          for f in full.families if not f.startswith(family)})
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(FontCatalog, "system", classmethod(lambda cls: hidden))
        stats = convert(tmp / "scan.pdf", tmp / "out.pdf", Options(lang="eng", jobs=1))
    return face, tmp / "out.pdf", stats


@needs_tesseract("eng")
def test_missing_font_is_rebuilt_once_for_all_pages(converted):
    face, out, stats = converted
    assert stats == {"converted": 2, "copied": 0, "recreated": 1}
    doc = pymupdf.open(out)
    names = {f[3] for page in doc for f in page.get_fonts()}
    assert len(names) == 1 and names.pop().startswith(recreate.PREFIX)
    assert "The quick brown fox jumps over the lazy dog" in doc[0].get_text()
    made = EditableDocument(out).recreated[0]
    words = ("committee", "budget", "schedule", "jumps", "will")
    got, want = ([canon(f, w).cov.shape[1] for w in words] for f in (made, face))
    scale = sum(got) / sum(want)
    assert got == pytest.approx([w * scale for w in want], rel=0.03)  # letter widths and spacing


@needs_tesseract("eng")
def test_recreated_font_serves_later_edits(converted):
    _, out, _ = converted
    doc = EditableDocument(out)
    block = max(doc.blocks(0), key=lambda b: len(b.text))
    span = block.paras[0].spans[0]
    assert span.face.recreated
    text = "Nuovo: ZXKW 0123456789 àèìòù È € “così”"  # mostly characters the scan doesn't have
    assert all(metrics(span.face).gid(c) for c in text)
    doc.replace_block(block, [Para([Span(text, span.face, span.size, span.color)])])
    edited = next(b for b in doc.blocks(0) if b.text.startswith("Nuovo"))
    assert edited.text == text and edited.paras[0].spans[0].face == span.face
    assert len({f[0] for f in doc.doc[0].get_fonts()}) == 1  # the embedded font is reused, not copied


def test_curve_fit_follows_the_points_and_survives_degenerate_ones():
    t = np.linspace(0, np.pi / 2, 60)
    arc = np.column_stack([np.cos(t), np.sin(t)]) * 300
    off = recreate._fit(arc, False)
    assert 1 <= len(off) <= 4
    assert len(recreate._fit(np.column_stack([t, 2 * t]) * 100, False)) == 0  # straight
    zigzag = np.array([[0, 0], [40, 0], [0, 3], [40, 3], [0, 6]], float)
    assert np.abs(recreate._fit(zigzag, False)).max(initial=0) < 100


@needs_tesseract("eng")
def test_a_font_name_is_not_a_path(converted):
    face = EditableDocument(converted[1]).recreated[0]
    font = TTFont(face.path)
    font["name"].setName("../../escaped", 6, 3, 1, 0x409)
    buf = io.BytesIO()
    font.save(buf)
    made = recreate.load_face(buf.getvalue())
    assert Path(made.path).parent == recreate._session_dir() and made.ps == "../../escaped"


@needs_tesseract("eng")
def test_installed_fonts_can_be_ignored(tmp_path):
    pdf, truth = make_born_digital()
    (tmp_path / "scan.pdf").write_bytes(scan(pdf))
    stats = convert(tmp_path / "scan.pdf", tmp_path / "out.pdf", Options(lang="eng", jobs=1, fonts="recreate"))
    doc = pymupdf.open(tmp_path / "out.pdf")
    fonts = {f[3] for f in doc[0].get_fonts()}
    assert fonts and all(name.startswith(recreate.PREFIX) for name in fonts)  # short texts included
    assert stats["recreated"] == len(fonts)
    words = doc[0].get_text().split()
    assert sum(w in words for w in truth.words) >= 0.95 * len(truth.words)


@needs_tesseract("eng")
def test_words_to_recreate_are_checked_against_the_font_that_fits(tmp_path, monkeypatch):
    pdf, _ = make_born_digital()
    (tmp_path / "scan.pdf").write_bytes(scan(pdf))
    catalog, wrong = FontCatalog.system(), installed("Georgia")
    assign = match.assign

    def misassign(paragraphs, *args):
        ranking = assign(paragraphs, *args)
        for ln in (ln for p in paragraphs for ln in p.lines):
            for w in ln.words:
                w.face = catalog.face(wrong, w.face.bold, w.face.italic)
            match.place_line(ln)
        return ranking

    monkeypatch.setattr(match, "assign", misassign)
    convert(tmp_path / "scan.pdf", tmp_path / "out.pdf", Options(lang="eng", jobs=1, fonts="recreate"))
    trace = pymupdf.open(tmp_path / "out.pdf")[0].get_texttrace()
    letters = {hidden: sum(len(s["chars"]) for s in trace if (s["type"] == 3) == hidden) for hidden in (True, False)}
    assert letters[True] < 0.1 * letters[False]
