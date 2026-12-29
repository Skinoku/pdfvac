import pymupdf
import pytest

from pdfedit import clearscan
from pdfedit.areas import PageAreas
from pdfedit.clearscan import Options, convert
from pdfedit.language import COMMON, main_language
from pdfedit.model import Line, PageLayout, Paragraph, Word

from .conftest import needs_tesseract
from .synth import make_born_digital, scan

ENGLISH = "The committee approved the budget and it will be sent to all of the members"
ITALIAN = "Il consiglio ha approvato il bilancio e la relazione, che non sono da modificare"


@pytest.mark.parametrize("codes, texts, code", [
    ("ita+eng", [ENGLISH], "eng"),
    ("eng+ita", [ITALIAN], "ita"),
    ("ita+eng", [ITALIAN.upper()], "ita"),
    ("ita+eng", [ENGLISH, ITALIAN], ""),
    ("ita+eng", ["Budget 2026", "1.204"], ""),
    ("ita+eng", [], ""),
    ("deu", [ENGLISH], "deu"),
    ("deu+eng", [ENGLISH], ""),  # no list for German: it can't be ruled out
    ("eng+eng", [ITALIAN], "eng"),
])
def test_main_language(codes, texts, code):
    assert main_language(codes, texts) == code


def test_the_lists_share_no_word():
    assert not COMMON["eng"] & COMMON["ita"]


def _lang(path):
    doc = pymupdf.open(path)
    return doc.xref_get_key(doc.pdf_catalog(), "Lang")[1]


@pytest.mark.parametrize("text, tag", [(ENGLISH, "en"), (ITALIAN, "it"), ("2026", "null")])
def test_copied_pages_tell_the_language_too(tmp_path, monkeypatch, text, tag):
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 100), text)
    doc.save(tmp_path / "s.pdf")
    monkeypatch.setattr(clearscan.ocr, "check_tesseract", lambda lang: None)
    convert(tmp_path / "s.pdf", tmp_path / "o.pdf", Options(jobs=1))
    assert _lang(tmp_path / "o.pdf") == tag


def test_text_that_stays_around_the_converted_areas_counts():
    page = pymupdf.open().new_page(width=600, height=400)
    page.insert_text((20, 50), "replaced")
    page.insert_text((20, 350), "kept")
    box = (0, 0, 1, 1)
    layout = PageLayout(600, 400, 72, [Paragraph([Line([Word("converted", box, 90)], box)], box)])
    top = PageAreas(False, ((0, 200, 600, 400),))
    assert clearscan._text(page, layout, None) == "converted"
    layout.original = [(0, 200, 600, 400)]
    assert clearscan._text(page, layout, top) == "converted kept"
    assert clearscan._text(page, None, None).split() == ["replaced", "kept"]


@needs_tesseract("ita", "eng")
def test_an_english_scan_is_not_tagged_as_italian(tmp_path):
    (tmp_path / "s.pdf").write_bytes(scan(make_born_digital()[0]))
    convert(tmp_path / "s.pdf", tmp_path / "o.pdf", Options(jobs=1))
    assert _lang(tmp_path / "o.pdf") == "en"
