import pymupdf
import pytest

from pdfedit.fonts import FontCatalog
from pdfedit.model import Line, PageLayout, Paragraph, Rule, Word
from pdfedit.writer import PdfBuilder


@pytest.fixture(scope="module")
def catalog():
    return FontCatalog.system()


def _layout(catalog):
    fam = catalog.families[0]
    regular, bold = catalog.face(fam, False, False), catalog.face(fam, True, False)
    words = [Word("Prezzo", (0, 0, 0, 0), 99, face=bold), Word("più", (0, 0, 0, 0), 99, face=regular),
             Word("basso", (0, 0, 0, 0), 99, face=regular, color=(200, 0, 0)),
             Word("fino", (0, 0, 0, 0), 99, face=regular, suspect=True)]
    for i, w in enumerate(words):
        w.origin_x = 300 + i * 250
    line = Line(words, (300, 400, 1300, 460), baseline=450, size_px=50, hscale=1.0)
    return PageLayout(width=2480, height=3508, dpi=300, paragraphs=[Paragraph([line], line.box)],
                      rules=[Rule(300, 600, 2000, 600, 4, (0, 0, 0))])


def test_text_is_real_extractable_and_placed(tmp_path, catalog):
    b = PdfBuilder(catalog, "ita")
    b.add_page(_layout(catalog), 595.2, 841.92)
    out = tmp_path / "o.pdf"
    b.save(str(out))
    doc = pymupdf.open(out)
    page = doc[0]
    assert page.get_text().split() == ["Prezzo", "più", "basso", "fino"]
    spans = [s for blk in page.get_text("dict")["blocks"] for ln in blk["lines"] for s in ln["spans"]]
    assert spans[0]["font"].endswith("Bold") or "Bold" in spans[0]["font"]
    assert abs(spans[0]["size"] - 12) < 0.01  # 50 px at 300 dpi
    assert abs(spans[0]["origin"][0] - 72) < 0.5 and abs(spans[0]["origin"][1] - 108) < 0.5
    words = page.get_text("words")
    basso = next(w for w in words if w[4] == "basso")
    assert abs(basso[0] - (300 + 2 * 250) * 0.24) < 1.5  # pen position honoured
    trace = page.get_texttrace()
    assert any(t["type"] == 3 for t in trace)  # the suspect word is invisible
    assert any(t["color"][0] > 0.7 and t["color"][1] < 0.1 for t in trace)
    fonts = page.get_fonts()
    assert all("+" in f[3] and f[2] == "Type0" for f in fonts)  # subset, CID-keyed
    assert doc.pdf_catalog() and "StructTreeRoot" in doc.xref_object(doc.pdf_catalog())
    assert "(it)" in doc.xref_object(doc.pdf_catalog())
    assert len(page.get_drawings()) == 1
