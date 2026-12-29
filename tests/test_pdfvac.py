import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pymupdf
import pytest

import pdfvac

SCRIPT = Path(__file__).resolve().parents[1] / "pdfvac.py"


@pytest.mark.parametrize("flags, warned", [
    (["--pdfa", "--gs"], True),
    (["--pdfa"], False),
    (["--gs"], False),
    (["--pdfa", "--gs", "--solo-compressione"], False),  # both are ignored in this mode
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
    r = subprocess.run([sys.executable, str(SCRIPT), str(src), "--solo-compressione"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert {p.name for p in tmp_path.iterdir()} <= {src.name, "50%discount_compresso.pdf"}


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

    errors = SimpleNamespace(PriorOcrFoundError=KeyError, ExitCodeException=KeyError)
    monkeypatch.setattr(pdfvac, "ocrmypdf", SimpleNamespace(ocr=lambda _src, out, **_: write(out), exceptions=errors))
    monkeypatch.setattr(pdfvac, "_run_gs", lambda _src, out, _preset: write(out))
    monkeypatch.setattr(sys, "argv", ["pdfvac.py", str(src), "--gs"])
    monkeypatch.setattr(pdfvac, "check_tools", lambda *a: None)
    with pytest.raises(SystemExit) as e:
        pdfvac.main()
    assert e.value.code == 0 and seen == [0o700, 0o700]
    assert dst.read_text() == "done" and sorted(tmp_path.iterdir()) == [src, dst]


@pytest.mark.parametrize("spec", ["0", "3-", "9"])
def test_clearscan_refuses_pages_that_do_not_exist(tmp_path, spec, capsys):
    from pdfedit.__main__ import main
    doc = pymupdf.open()
    doc.new_page()
    doc.save(tmp_path / "a.pdf")
    with pytest.raises(SystemExit):
        main(["clearscan", str(tmp_path / "a.pdf"), "--pages", spec])
    assert "from 1 to 1" in capsys.readouterr().err
