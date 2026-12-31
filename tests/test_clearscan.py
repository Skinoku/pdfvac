import io
import time

import pymupdf
import pytest

from pdfedit import clearscan
from pdfedit.clearscan import Cancelled, Options, convert

from .conftest import needs_families, needs_tesseract
from .synth import evaluate, make_born_digital, make_mixed, scan


def _run(tmp_path, pdf, lang, **scan_args):
    src = tmp_path / "scan.pdf"
    src.write_bytes(scan(pdf, **scan_args))
    out = tmp_path / "out.pdf"
    stats = convert(src, out, Options(lang=lang, jobs=1))
    assert stats == {"converted": 1, "copied": 0, "recreated": 0}
    return src, out


def _assert_no_page_image(out):
    page = pymupdf.open(out)[0]
    for info in page.get_image_info():
        assert pymupdf.Rect(info["bbox"]).get_area() < 0.5 * page.rect.get_area()


@needs_tesseract("eng")
def test_single_column(tmp_path):
    pdf, truth = make_born_digital()
    src, out = _run(tmp_path, pdf, "eng")
    s = evaluate(str(out), truth, pdf)
    assert s.words >= 0.98 and s.family >= 0.98 and s.style >= 0.95 and s.size >= 0.95, s
    assert s.pixel_diff < 3, s
    _assert_no_page_image(out)
    assert out.stat().st_size < src.stat().st_size / 5


@needs_families("Georgia", "Calibri")
@needs_tesseract("ita", "eng")
def test_columns_table_low_resolution(tmp_path):
    pdf, truth = make_mixed()
    src, out = _run(tmp_path, pdf, "ita+eng", dpi=200, angle=-1.2, noise=8, seed=3)
    s = evaluate(str(out), truth, pdf)
    assert s.words >= 0.97 and s.family >= 0.95 and s.style >= 0.95 and s.size >= 0.95, s
    assert s.pixel_diff < 4, s
    _assert_no_page_image(out)
    text = pymupdf.open(out)[0].get_text()
    assert text.index("difficili") < text.index("Each column")  # left column first
    assert len(pymupdf.open(out)[0].get_drawings()) == 6  # table rules + underline as vectors


@needs_tesseract("eng")
@pytest.mark.parametrize("handwriting", ["image", "text"])
def test_reversed_text_keeps_its_colour_and_background(tmp_path, handwriting):
    doc = pymupdf.open(stream=make_born_digital()[0])
    doc[0].draw_rect((72, 600, 523, 616), color=None, fill=(0.5, 0.5, 0.5))
    doc[0].insert_text((78, 612), "Declarations required for the claim", fontname="hebo", fontsize=11, color=(1, 1, 1))
    src, out = tmp_path / "scan.pdf", tmp_path / "out.pdf"
    src.write_bytes(scan(doc.tobytes()))
    convert(src, out, Options(lang="eng", jobs=1, handwriting=handwriting))
    page = pymupdf.open(out)[0]
    spans = [s for b in page.get_text("dict")["blocks"] for ln in b.get("lines", []) for s in ln["spans"]]
    white = [s for s in spans if s["color"] == 0xffffff and s["alpha"]]
    assert "".join(s["text"] for s in white).split() == "Declarations required for the claim".split()
    pix = page.get_pixmap(dpi=72)
    assert all(abs(v - 128) < 25 for v in pix.pixel(450, 608))


def test_sideways_fragments_trigger_orientation_check():
    from pdfedit.clearscan import _looks_unreadable
    from pdfedit.model import Line, Paragraph, Word

    def para(texts, conf):
        words = [Word(t, (0, 0, 1, 1), conf) for t in texts]
        return [Paragraph([Line(words, (0, 0, 1, 1))], (0, 0, 1, 1))]

    # confident fragments, as Tesseract reads a page turned 90 degrees with several languages loaded
    assert _looks_unreadable(para(["=", "2", ">", "JO", "uos19d", "[}", "auL", "o}", "_", "Q"] * 3, 75))
    assert not _looks_unreadable(para("The quick brown fox jumps over the lazy dog".split(), 90))
    assert not _looks_unreadable(para("Voce 2025 2026 Ricavi 1.204 1.388 Costi 980".split(), 90))


def test_page_is_turned_only_when_that_clearly_reads_better(monkeypatch):
    import numpy as np

    from pdfedit import clearscan
    from pdfedit.model import Line, Paragraph, Word

    good = [0, 0, 0, 0]

    def fake(gray, *args):
        turns = next(t for t in range(4) if np.rot90(gray, t)[0, 0] == 0)
        words = [Word("certify", (0, 0, 70, 20), 100)] * good[turns] + [Word("sideways", (0, 0, 20, 80), 100)] * 50
        return [Paragraph([Line(words, (0, 0, 1, 1))], (0, 0, 1, 1))]

    monkeypatch.setattr(clearscan.ocr, "recognize", fake)
    page = np.full((400, 300, 3), 255, np.uint8)
    page[:40, :40] = 0
    monkeypatch.setattr(clearscan.imaging, "background", lambda gray, dpi: np.full_like(gray, 255))
    for good, turns in (([1, 0, 0, 20], 3), ([10, 0, 11, 0], 0), ([0, 2, 0, 0], 0)):
        assert clearscan._turns(page, 300, Options()) == turns


def test_handwriting_mode_decides_what_stays_an_image():
    from pdfedit.clearscan import _is_suspect
    from pdfedit.fonts import FontCatalog
    from pdfedit.model import Word

    face = FontCatalog.system().face(FontCatalog.system().families[0], False, False)
    scrawl = Word("CORGIAT", (0, 0, 1, 1), 12, face=face)  # Tesseract's confidence on handwriting
    assert _is_suspect(scrawl, object(), face, 40, Options(handwriting="image"))
    assert not _is_suspect(scrawl, object(), face, 40, Options(handwriting="text"))
    unmatched = Word("CORGIAT", (0, 0, 1, 1), 12)
    assert _is_suspect(unmatched, object(), None, 40, Options(handwriting="text"))  # no font to draw it with


@needs_tesseract("eng")
def test_cancelling_stops_the_workers_at_once(tmp_path):
    src = tmp_path / "scan.pdf"
    src.write_bytes(scan(make_born_digital()[0]))
    asked = time.monotonic() + 1
    with pytest.raises(Cancelled):
        convert(src, tmp_path / "out.pdf", Options(lang="eng"), cancelled=lambda: time.monotonic() > asked)
    assert time.monotonic() - asked < 3
    assert not (tmp_path / "out.pdf").exists()


def test_workers_are_limited_by_free_memory(monkeypatch):
    monkeypatch.setattr(clearscan.os, "cpu_count", lambda: 8)
    monkeypatch.setattr("builtins.open", lambda *a: io.StringIO(f"MemAvailable: {free * 1024} kB\n"))
    for free, jobs in ((100, 1), (3 * clearscan.PAGE_MEMORY, 3), (10 ** 6, 8)):
        assert clearscan._default_jobs(20) == jobs
    assert clearscan._default_jobs(2) == 2


@pytest.mark.parametrize("step", ["recreate", "save"])
def test_cancelling_after_the_last_page_writes_nothing(tmp_path, monkeypatch, step):
    src, out = tmp_path / "s.pdf", tmp_path / "o.pdf"
    doc = pymupdf.open()
    doc.new_page()
    doc.save(src)
    stop = []
    real = getattr(clearscan.recreate, "recreate") if step == "recreate" else clearscan.PdfBuilder.save

    def late(*args):
        stop.append(True)
        return real(*args)
    monkeypatch.setattr(*((clearscan.recreate, "recreate") if step == "recreate" else (clearscan.PdfBuilder, "save")), late)
    monkeypatch.setattr(clearscan.ocr, "check_tesseract", lambda lang: None)
    monkeypatch.setattr(clearscan, "_parallel", lambda tasks, *a: ((t[1], None, 0, 0, 0) for t in tasks))
    with pytest.raises(Cancelled):
        convert(src, out, Options(), cancelled=lambda: bool(stop))
    assert not out.exists()


def test_a_page_asked_for_twice_is_converted_once(tmp_path, monkeypatch):
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 100), "one")
    doc.save(tmp_path / "s.pdf")
    monkeypatch.setattr(clearscan.ocr, "check_tesseract", lambda lang: None)
    seen, steps = [], []
    monkeypatch.setattr(clearscan, "_work", lambda t: seen.append(t[1]) or (t[1], None, 0, 0, 0))
    convert(tmp_path / "s.pdf", tmp_path / "o.pdf", Options(jobs=1), [0, 0], lambda *step: steps.append(step))
    assert seen == [0] and steps == [(1, 1)]
    assert [p.get_text().strip() for p in pymupdf.open(tmp_path / "o.pdf")] == ["one", "one"]


def test_default_languages():
    assert Options().lang == "ita+eng"


def _cli(*args):
    from pdfedit.__main__ import main
    return main(["clearscan", *(str(a) for a in args)])


def test_unreadable_input_is_reported(tmp_path, capsys):
    (tmp_path / "bad.pdf").write_bytes(b"not a PDF")
    doc = pymupdf.open()
    doc.new_page()
    doc.save(tmp_path / "locked.pdf", encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="x", owner_pw="y")
    for name in ("missing.pdf", "bad.pdf", "locked.pdf"):
        assert _cli(tmp_path / name) == 1
        assert "error: " in capsys.readouterr().err
    with pytest.raises(SystemExit):
        _cli(tmp_path / "bad.pdf", "--jobs", "-1")
    assert "negative" in capsys.readouterr().err


def test_the_output_folder_is_created(tmp_path, monkeypatch):
    pymupdf.open().new_page().parent.save(tmp_path / "a.pdf")
    monkeypatch.setattr(clearscan.ocr, "check_tesseract", lambda lang: None)
    out = tmp_path / "new" / "a.pdf"
    assert _cli(tmp_path / "a.pdf", "-o", out, "-j", "1") == 0
    assert len(pymupdf.open(out)) == 1


def test_a_failed_save_keeps_the_previous_file(tmp_path, monkeypatch):
    out = tmp_path / "o.pdf"
    out.write_bytes(b"previous")
    builder = clearscan.PdfBuilder(clearscan.FontCatalog.system())
    builder.doc.new_page()

    def full(*_):
        raise OSError("disk full")
    monkeypatch.setattr("pathlib.Path.replace", full)
    with pytest.raises(OSError):
        builder.save(str(out))
    assert out.read_bytes() == b"previous" and list(tmp_path.iterdir()) == [out]


@pytest.mark.parametrize("spec", ["0", "3-", "9"])
def test_clearscan_refuses_pages_that_do_not_exist(tmp_path, spec, capsys):
    doc = pymupdf.open()
    doc.new_page()
    doc.save(tmp_path / "a.pdf")
    with pytest.raises(SystemExit):
        _cli(tmp_path / "a.pdf", "--pages", spec)
    assert "from 1 to 1" in capsys.readouterr().err
