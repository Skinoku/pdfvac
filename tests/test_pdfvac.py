import io
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pikepdf
import pymupdf
import pytest
from fontTools.ttLib import TTFont

import pdfvac
from pdfedit.fonts import FontCatalog

SCRIPT = Path(__file__).resolve().parents[1] / "pdfvac.py"


@pytest.mark.parametrize("flags, warned", [
    (["--pdfa", "--gs"], True),
    (["--pdfa"], False),
    (["--gs"], False),
    (["--pdfa", "--gs", "--compress-only"], False),  # both are ignored in this mode
])
def test_warns_when_ghostscript_pass_may_break_pdfa(tmp_path, flags, warned):
    r = subprocess.run([sys.executable, str(SCRIPT), str(tmp_path / "missing.pdf"), *flags],
                       capture_output=True, text=True)
    assert ("PDF/A conformance" in r.stderr) == warned


@pytest.mark.skipif(not shutil.which("gs"), reason="needs Ghostscript")
def test_percent_in_the_name(tmp_path):
    src = tmp_path / "50%discount.pdf"
    doc = pymupdf.open()
    for _ in range(2):
        doc.new_page().insert_text((72, 100), "Text " * 10)
    doc.save(src)
    r = subprocess.run([sys.executable, str(SCRIPT), str(src), "--compress-only"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert {p.name for p in tmp_path.iterdir()} <= {src.name, "50%discount_compressed.pdf"}


def test_a_replaced_file_keeps_its_permissions(tmp_path):
    old, new = tmp_path / "old.pdf", tmp_path / "new.pdf"
    old.write_text("old")
    old.chmod(0o600)
    new.write_text("new")
    new.chmod(0o644)
    pdfvac._publish(new, old)
    assert old.read_text() == "new" and old.stat().st_mode & 0o777 == 0o600 and not new.exists()


@pytest.mark.skipif(not shutil.which("gs"), reason="needs Ghostscript")
def test_failed_ghostscript_pass_keeps_the_file(tmp_path, capsys):
    path = tmp_path / "bad.pdf"
    path.write_text("not a PDF")
    pdfvac.gs_pass(path)
    assert path.read_text() == "not a PDF" and [p.name for p in tmp_path.iterdir()] == ["bad.pdf"]
    assert "skipped" in capsys.readouterr().err


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permissions")
def test_unfinished_output_is_private_and_not_taken_as_input(tmp_path, monkeypatch):
    src, dst = tmp_path / "a.pdf", tmp_path / "a_ocr.pdf"
    src.write_text("source")
    seen = []

    def write(out):
        out.write_text("done")
        seen.append(out.parent.stat().st_mode & 0o777)
        assert list(tmp_path.glob("*.pdf")) == [src]

    errors = SimpleNamespace(ExitCodeException=KeyError)
    monkeypatch.setattr(pdfvac, "ocrmypdf", SimpleNamespace(ocr=lambda _src, out, **_: write(out), exceptions=errors))
    monkeypatch.setattr(pdfvac, "_run_gs", lambda _src, out, _preset: write(out))
    monkeypatch.setattr(sys, "argv", ["pdfvac.py", str(src), "--gs"])
    monkeypatch.setattr(pdfvac, "check_tools", lambda *a: None)
    with pytest.raises(SystemExit) as e:
        pdfvac.main()
    assert e.value.code == 0 and seen == [0o700, 0o700]
    assert dst.read_text() == "done" and sorted(tmp_path.iterdir()) == [src, dst]


def _main(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["pdfvac.py", *(str(a) for a in args)])
    with pytest.raises(SystemExit) as e:
        pdfvac.main()
    return e.value.code


@pytest.fixture
def compressed(monkeypatch):
    """Replaces the compression: records (source, output, options) and writes the output."""
    runs = []

    def fake(src, dst, *options):
        dst.write_bytes(src.read_bytes())
        runs.append((src.name, dst.name, options))
        return True
    monkeypatch.setattr(pdfvac, "compress_only", fake)
    monkeypatch.setattr(pdfvac.shutil, "which", lambda tool: tool)
    return runs


def test_former_option_names_still_work(tmp_path, monkeypatch, compressed):
    (tmp_path / "a.pdf").touch()
    for flags in (["--solo-compressione"], ["--compress-only"], ["--font-aggressivo"], ["--shrink-fonts"]):
        assert _main(monkeypatch, tmp_path / "a.pdf", *flags) == 0
    options = [run[2] for run in compressed]
    assert options[0] == options[1] == ("ebook", False, False) and options[2] == options[3] == ("ebook", True, True)


def test_folder_files_never_overwrite_each_other(tmp_path, monkeypatch, compressed, capsys):
    for name in ("a.PDF", "a.pdf", "b.Pdf", "c_ocr.pdf", "c_compressed.pdf", "c_compresso.pdf", "d.txt"):
        (tmp_path / name).write_text(name)
    if len(list(tmp_path.iterdir())) < 7:
        pytest.skip("case-insensitive file system")
    assert _main(monkeypatch, tmp_path, "--compress-only", "-d", tmp_path / "out") == 1
    assert [run[0] for run in compressed] == ["a.PDF", "b.Pdf"]
    assert (tmp_path / "out" / "a_compressed.pdf").read_text() == "a.PDF"
    assert "Skipping a.pdf" in capsys.readouterr().err


def test_the_folder_of_the_output_is_created(tmp_path, monkeypatch, compressed):
    (tmp_path / "a.pdf").touch()
    assert _main(monkeypatch, tmp_path / "a.pdf", "--compress-only", "-o", tmp_path / "new" / "b.pdf") == 0
    assert (tmp_path / "new" / "b.pdf").exists()


def test_negative_jobs_are_refused(tmp_path, monkeypatch):
    assert _main(monkeypatch, tmp_path, "-j", "-1") == 2


def test_an_option_ocrmypdf_lacks_is_reported(tmp_path, monkeypatch, capsys):
    def ocr(*_, **__):
        raise NotImplementedError("--remove-background is temporarily not implemented")
    errors = SimpleNamespace(ExitCodeException=KeyError)
    monkeypatch.setattr(pdfvac, "ocrmypdf", SimpleNamespace(ocr=ocr, exceptions=errors))
    monkeypatch.setattr(pdfvac, "check_tools", lambda *a: None)
    (tmp_path / "a.pdf").touch()
    assert _main(monkeypatch, tmp_path / "a.pdf", "--remove-background") == 1
    assert "--remove-background" in capsys.readouterr().err
    assert [p.name for p in tmp_path.iterdir()] == ["a.pdf"]


def _font_pdf(*subtypes):
    """A PDF with one font of each kind, each with its own copy of the same file; and that file."""
    face = next((f for f in FontCatalog.system().faces if f.path.lower().endswith(".ttf") and not f.index), None)
    if face is None:
        pytest.skip("no TrueType font")
    data, pdf = Path(face.path).read_bytes(), pikepdf.new()
    pdf.add_blank_page()
    pdf.Root.Fonts = pikepdf.Array([pdf.make_indirect(pikepdf.Dictionary(
        Type=pikepdf.Name.Font, Subtype=pikepdf.Name("/" + subtype), FontDescriptor=pdf.make_indirect(
            pikepdf.Dictionary(Type=pikepdf.Name.FontDescriptor, FontFile2=pdf.make_stream(data)))))
        for subtype in subtypes])
    return pdf, data


def _files(pdf):
    return [f.FontDescriptor.FontFile2.read_bytes() for f in pdf.Root.Fonts]


def test_a_file_shared_with_a_cid_font_is_not_shrunk():
    pdf, data = _font_pdf("TrueType", "CIDFontType2")
    assert pdfvac.dedup_fonts(pdf) == 1 and pdfvac.shrink_fonts(pdf) == 0
    assert _files(pdf) == [data, data]


def test_simple_fonts_are_shrunk():
    pdf, data = _font_pdf("TrueType", "TrueType")
    assert pdfvac.dedup_fonts(pdf) == 1 and pdfvac.shrink_fonts(pdf) == 1
    small, same = _files(pdf)
    assert small == same and len(small) < len(data)
    assert TTFont(io.BytesIO(small)).getBestCmap() == TTFont(io.BytesIO(data)).getBestCmap()


def test_fonts_that_cannot_be_verified_are_only_deduplicated(tmp_path, monkeypatch, capsys):
    pdf, data = _font_pdf("TrueType", "TrueType")
    pdf.save(tmp_path / "a.pdf")
    monkeypatch.setattr(pdfvac.shutil, "which", lambda tool: None)
    pdfvac.font_pass(tmp_path / "a.pdf", aggressive=True)
    with pikepdf.open(tmp_path / "a.pdf") as out:
        assert _files(out) == [data, data]
        assert len({f.FontDescriptor.FontFile2.objgen for f in out.Root.Fonts}) == 1
    assert "can't be verified" in capsys.readouterr().err


@pytest.mark.skipif(not (shutil.which("pdftotext") and shutil.which("pdftoppm")), reason="needs poppler")
def test_verification_notices_changed_pages(tmp_path):
    for name, text, line in (("a", "Text", 0), ("b", "Text", 0), ("text", "Test", 0), ("look", "Text", 1)):
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((72, 100), text)
        if line:
            page.draw_line((72, 300), (300, 300), width=4)
        doc.save(tmp_path / f"{name}.pdf")
    same = [pdfvac.verify_same(tmp_path / "a.pdf", tmp_path / f"{n}.pdf") for n in ("b", "text", "look")]
    assert same == [True, False, False]


@pytest.mark.parametrize("flags, ignored", [
    (["--compress-only", "--clean", "--jobs", "2"], ["--clean", "--jobs"]),
    (["--compress-only", "--preset", "screen"], []),
    (["--preset", "screen"], ["--preset"]),
    (["--redo-ocr", "--clean", "--remove-background"], ["--clean", "--remove-background"]),
    (["--clean"], []),
    (["-o", "x.pdf", "-d", "y"], ["--outdir"]),
])
def test_options_without_effect_are_named(tmp_path, monkeypatch, capsys, flags, ignored):
    monkeypatch.setattr(pdfvac, "check_tools", lambda *a: None)
    monkeypatch.setattr(pdfvac, "ocrmypdf", object())
    monkeypatch.setattr(pdfvac.shutil, "which", lambda tool: tool)
    _main(monkeypatch, tmp_path / "missing.pdf", *flags)
    err = capsys.readouterr().err
    assert err.count("ignoring") == bool(ignored)
    assert all(name in err.partition("ignoring")[2] for name in ignored)


@pytest.mark.parametrize("flags, needed", [
    ([], {"tesseract"}),
    (["--gs"], {"tesseract", "gs"}),
    (["--pdfa"], {"tesseract", "gs"}),
    (["--clean"], {"tesseract", "unpaper"}),
    (["--clean", "--redo-ocr"], {"tesseract"}),
])
def test_only_the_programs_in_use_are_required(tmp_path, monkeypatch, flags, needed):
    monkeypatch.setattr(pdfvac, "ocrmypdf", object())
    for installed, complaint in ((needed, "Invalid path"), (set(), "Missing packages")):
        monkeypatch.setattr(pdfvac.shutil, "which", lambda tool, have=installed: tool in have)
        assert complaint in _main(monkeypatch, tmp_path / "missing.pdf", *flags)


def test_ocrmypdf_16_always_requires_ghostscript(monkeypatch):
    monkeypatch.setattr(pdfvac.shutil, "which", lambda tool: tool != "gs")
    monkeypatch.setattr(pdfvac, "ocrmypdf", SimpleNamespace(__version__="17.0.0"))
    pdfvac.check_tools(False, False)
    monkeypatch.setattr(pdfvac, "ocrmypdf", SimpleNamespace(__version__="16.13.0"))
    with pytest.raises(SystemExit, match="ghostscript"):
        pdfvac.check_tools(False, False)


def test_pages_left_without_ocr_are_reported(tmp_path, capsys):
    pytest.importorskip("ocrmypdf")
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 100), "Text")
    doc.new_page()
    doc.save(tmp_path / "a.pdf")
    pdfvac.warn_skipped(tmp_path / "a.pdf")
    assert "1 of 2 pages" in capsys.readouterr().err
    doc.delete_page(0)
    doc.save(tmp_path / "b.pdf")
    pdfvac.warn_skipped(tmp_path / "b.pdf")
    assert not capsys.readouterr().err
