import io
import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("PDFEDIT_LANG", "en")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

import pymupdf  # noqa: E402
from PySide6.QtCore import QProcess, QTimer  # noqa: E402

from pdfedit.editor import pdfvac_tools as tools  # noqa: E402
from pdfedit.editor.document import EditableDocument  # noqa: E402

from .synth import make_mixed  # noqa: E402

needs_gs = pytest.mark.skipif(not shutil.which("gs"), reason="needs Ghostscript")


@pytest.fixture(scope="module", autouse=True)
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture(scope="module")
def pdf():
    return make_mixed()[0]


@pytest.fixture
def capable(monkeypatch):
    monkeypatch.setattr(tools.shutil, "which", lambda tool: f"/usr/bin/{tool}")
    monkeypatch.setattr(tools, "remove_background_supported", lambda: True)


def _run(job, doc=None):
    run = tools.RunDialog(job, doc, "t")
    run.process.finished.connect(run.accept)
    QTimer.singleShot(60000, run.reject)
    run.exec()
    return run


def test_ocr_defaults(capable):
    assert tools.OcrDialog(None).options() == ["--lang=ita+eng"]


def test_ocr_combines_checkboxes_and_radio_buttons(capable):
    d = tools.OcrDialog(None)
    for c in (d.clean, d.remove_background, d.max_compress):
        c.setChecked(True)
    for c in (d.deskew, d.rotate):
        c.setChecked(False)
    d.jobs.setValue(3)
    d.existing.select("force")
    d.format.select("pdfa")
    assert set(d.options()) == {"--lang=ita+eng", "--jobs=3", "--force-ocr", "--no-deskew", "--no-rotate", "--clean",
                                "--remove-background", "--max-compress", "--pdfa"}
    d.format.select("gs")
    assert "--gs" in d.options() and "--pdfa" not in d.options()


def test_redo_ocr_disables_image_cleanup(capable):
    d = tools.OcrDialog(None)
    d.clean.setChecked(True)
    d.existing.select("redo")
    assert not (d.clean.isEnabled() or d.deskew.isEnabled() or d.remove_background.isEnabled())
    assert "--clean" not in d.options()
    d.existing.select("skip")
    assert "--clean" in d.options()


def test_unavailable_options_are_disabled(monkeypatch):
    monkeypatch.setattr(tools.shutil, "which", lambda tool: None)
    monkeypatch.setattr(tools, "remove_background_supported", lambda: False)
    d = tools.OcrDialog(None)
    assert not d.clean.isEnabled() and not d.remove_background.isEnabled()


@pytest.mark.parametrize("fonts, flags", [("keep", []), ("dedup", ["--dedup-font"]), ("shrink", ["--shrink-fonts"])])
def test_optimize_options(fonts, flags):
    d = tools.OptimizeDialog(None)
    d.preset.select("printer")
    d.fonts.select(fonts)
    assert d.options() == ["--compress-only", "--preset=printer", *flags]


def test_folder_source_restricts_output(tmp_path, pdf):
    d = tools.OptimizeDialog(EditableDocument(pdf, name="t.pdf"))
    assert not d.output.buttons_by_value["beside"].isEnabled()  # never saved: there is no "beside"
    d.output.select("file")
    d.source.select("folder")
    assert not d.output.buttons_by_value["file"].isEnabled() and not d.open_result.isEnabled()
    d.output.select("beside")
    d.source_path.setText(str(tmp_path))
    job = d.job()
    assert job.out_dir == tmp_path and not job.open_result


def test_outputs_of_earlier_runs_are_not_expected_again(tmp_path):
    for name in ("a.Pdf", "a_ocr.pdf", "a_ocr_ocr.pdf", "b_compresso.pdf", "b_compresso_ocr.pdf"):
        (tmp_path / name).touch()
    d = tools.OcrDialog(None)
    d.source.select("folder")
    d.source_path.setText(str(tmp_path))
    assert d._existing_targets(d.job()) == [tmp_path / "a_ocr.pdf"]


def _text_pdf(path, *texts):
    doc = pymupdf.open()
    for text in texts:
        doc.new_page().insert_text((72, 100), text)
    doc.save(path)


def test_pages_are_counted_as_ocrmypdf_does(tmp_path):
    pytest.importorskip("ocrmypdf")
    doc = pymupdf.open()
    for x, text in ((72, "text"), (72, " "), (5000, "off the page"), (72, "")):
        doc.new_page().insert_text((x, 100), text)
    doc.save(tmp_path / "a.pdf")
    assert tools._count_text(tmp_path / "a.pdf") == tools._count_text(io.BytesIO(doc.tobytes())) == (3, 4)


def test_leaving_pages_with_text_needs_confirmation(tmp_path, capable, monkeypatch):
    pytest.importorskip("ocrmypdf")
    _text_pdf(tmp_path / "a.pdf", "one", "")
    _text_pdf(tmp_path / "b.pdf", "", "two", "three")
    _text_pdf(tmp_path / "c_ocr.pdf", "skipped by pdfvac")
    (tmp_path / "bad.pdf").write_bytes(b"not a PDF")
    asked, answer = [], QtWidgets.QMessageBox.StandardButton.No
    monkeypatch.setattr(QtWidgets.QMessageBox, "question", lambda *a: asked.append(a[-1]) or answer)
    accepted = QtWidgets.QDialog.DialogCode.Accepted
    d = tools.OcrDialog(None)
    d.source_path.setText(str(tmp_path / "a.pdf"))
    d.accept()
    assert "1 of 2" in asked[-1] and d.result() != accepted
    d.source.select("folder")
    d.source_path.setText(str(tmp_path))
    d.accept()
    assert "3 of 5" in asked[-1] and d.result() != accepted
    answer = QtWidgets.QMessageBox.StandardButton.Yes
    d.accept()
    assert d.result() == accepted and len(asked) == 3
    d = tools.OcrDialog(EditableDocument(tmp_path / "a.pdf"))
    d.accept()
    assert "1 of 2" in asked[-1] and len(asked) == 4
    d.existing.select("force")
    d.accept()
    assert len(asked) == 4


@pytest.mark.parametrize("version, needed", [("16.13.0", True), ("17.0.0", False)])
def test_ocrmypdf_16_always_needs_ghostscript(monkeypatch, version, needed):
    monkeypatch.setattr(tools.importlib.metadata, "version", lambda _: version)
    assert ("gs" in tools.OcrDialog(None).tools()) == needed


def test_missing_programs_are_named_before_starting(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "ocr_needs_ghostscript", lambda: False)
    _text_pdf(tmp_path / "a.pdf", "")
    monkeypatch.setattr(tools.shutil, "which", lambda tool: None)
    warned = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *a: warned.append(a[-1]))
    for dialog, setup, names in ((tools.OcrDialog, None, ["tesseract"]),
                                 (tools.OcrDialog, "pdfa", ["tesseract", "ghostscript"]),
                                 (tools.OptimizeDialog, None, ["ghostscript"])):
        d = dialog(None)
        d.source_path.setText(str(tmp_path / "a.pdf"))
        if setup:
            d.format.select(setup)
        d.accept()
        assert d.result() != QtWidgets.QDialog.DialogCode.Accepted
        assert [n for n in ("tesseract", "ghostscript") if n in warned[-1]] == names


def test_existing_output_needs_confirmation(tmp_path, monkeypatch):
    (tmp_path / "a.pdf").touch()
    (tmp_path / "a_compressed.pdf").touch()
    d = tools.OptimizeDialog(None)
    d.source_path.setText(str(tmp_path / "a.pdf"))
    monkeypatch.setattr(tools.shutil, "which", lambda tool: tool)
    answers = [QtWidgets.QMessageBox.StandardButton.No, QtWidgets.QMessageBox.StandardButton.Yes]
    monkeypatch.setattr(QtWidgets.QMessageBox, "question", lambda *a: answers.pop(0))
    d.accept()
    assert d.result() != QtWidgets.QDialog.DialogCode.Accepted
    d.accept()
    assert d.result() == QtWidgets.QDialog.DialogCode.Accepted


@needs_gs
def test_optimize_open_document_to_file(tmp_path, pdf):
    out = tmp_path / "small.pdf"
    job = tools.Job(None, ["--compress-only"], "_compressed", out, None, False)
    run = _run(job, EditableDocument(pdf, name="t.pdf"))
    assert run.succeeded, run.log.toPlainText()
    assert run.results == [out] and list(tmp_path.iterdir()) == [out]
    assert 0 < out.stat().st_size < len(pdf)


@needs_gs
def test_failure_is_reported(tmp_path):
    (tmp_path / "bad.pdf").write_text("not a pdf")
    run = _run(tools.Job(tmp_path / "bad.pdf", ["--compress-only"], "_compressed", None, tmp_path, True))
    assert not run.succeeded and not run.results
    assert run.log.toPlainText()


@pytest.mark.skipif(not shutil.which("tesseract"), reason="needs Tesseract")
def test_ocr_makes_a_scan_searchable(tmp_path, pdf):
    pytest.importorskip("ocrmypdf")
    page = pymupdf.open(stream=pdf)[0]
    scan = pymupdf.open()
    new = scan.new_page(width=page.rect.width, height=page.rect.height)
    new.insert_image(new.rect, pixmap=page.get_pixmap(dpi=150))
    scan.save(tmp_path / "scan.pdf")
    run = _run(tools.Job(tmp_path / "scan.pdf", ["--lang=eng"], "_ocr", None, tmp_path / "out", False))
    assert run.succeeded, run.log.toPlainText()
    with pymupdf.open(tmp_path / "out" / "scan_ocr.pdf") as result:
        assert len(result[0].get_text().split()) > 20


@pytest.mark.parametrize("ending, content", [("pass", b"new"), ("os.kill(os.getpid(), 9)", b"old")])
def test_an_existing_file_is_only_replaced_by_a_complete_one(tmp_path, monkeypatch, ending, content):
    script = tmp_path / "fake.py"
    script.write_text(f"""
import os, pathlib, sys, types
sys.path.insert(0, {str(Path(tools.SCRIPT).parent)!r})
import pdfvac
def ocr(src, dst, **options):
    pathlib.Path(dst).write_bytes(b"new")
    {ending}
class Never(Exception): pass
errors = types.SimpleNamespace(ExitCodeException=Never)
pdfvac.ocrmypdf = types.SimpleNamespace(ocr=ocr, exceptions=errors)
pdfvac.check_tools = lambda *a: None
pdfvac.main()
""")
    monkeypatch.setattr(tools, "SCRIPT", script)
    (tmp_path / "a.pdf").write_bytes(b"source")
    out = tmp_path / "out.pdf"
    out.write_bytes(b"old")
    out.chmod(0o600)
    run = _run(tools.Job(tmp_path / "a.pdf", [], "_ocr", out, None, False))
    assert run.succeeded == (content == b"new"), run.log.toPlainText()
    assert out.read_bytes() == content and out.stat().st_mode & 0o777 == 0o600


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # an orphan stays a zombie where nothing reaps it, as in a container without an init
    state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout
    return not state.strip().startswith("Z")


@pytest.mark.skipif(not shutil.which("ps"), reason="needs ps")
def test_cancel_leaves_nothing_behind(tmp_path, pdf, monkeypatch):
    script = tmp_path / "slow.py"
    script.write_text("import subprocess, sys, time\n"
                      "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
                      "print('running', child.pid)\ntime.sleep(60)\n")
    monkeypatch.setattr(tools, "SCRIPT", script)
    (tmp_path / "a.pdf").write_bytes(pdf)
    run = tools.RunDialog(tools.Job(tmp_path / "a.pdf", [], "_ocr", None, tmp_path, False), None, "t")
    pids = []

    def cancel():
        if not pids and run.log.toPlainText().startswith("running"):
            pids.extend([run.process.processId(), int(run.log.toPlainText().split()[1])])
            assert all(map(_alive, pids))
            run.reject()

    run.process.readyReadStandardOutput.connect(cancel)
    QTimer.singleShot(20000, run.reject)
    run.exec()
    assert pids and run._cancelled and not run.succeeded
    assert run.process.state() == QProcess.ProcessState.NotRunning
    deadline = time.monotonic() + 5
    while any(map(_alive, pids)) and time.monotonic() < deadline:
        time.sleep(0.02)
    assert not any(map(_alive, pids))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.pdf", "slow.py"]
    assert not os.path.exists(run._tmp.name)


@needs_gs
def test_menu_action_opens_the_result(tmp_path, pdf, monkeypatch):
    from pdfedit.editor.app import MainWindow
    (tmp_path / "a.pdf").write_bytes(pdf)
    win = MainWindow()
    win.open(tmp_path / "a.pdf")
    monkeypatch.setattr(tools.OptimizeDialog, "exec", lambda self: True)
    shown = []

    def finish(run):  # press the button once it offers to open the result
        def poll():
            if run.button.text() == tools.tr("open_the_result"):
                shown.append(run.status.text())
                run.button.click()
        timer = QTimer(run)
        timer.timeout.connect(poll)
        timer.start(20)
        QTimer.singleShot(30000, run.reject)
        return QtWidgets.QDialog.exec(run)
    monkeypatch.setattr(tools.RunDialog, "exec", finish)
    win.a_optimize.trigger()
    assert win.doc.path == tmp_path / "a_compressed.pdf"
    assert "% smaller)" in shown[0]
    win.close()


FAKE = """
import pathlib, sys
source, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[3])
for f in [source] if source.is_file() else sorted(source.glob("*.pdf")):
    data = f.read_bytes()
    if not f.stem.startswith("same"):
        (out / f"{f.stem}_compressed.pdf").write_bytes(data[:len(data) // 4] if f.stem != "grown" else data * 2)
sys.exit(any(source.glob("bad*")) if source.is_dir() else 0)
"""


@pytest.fixture
def fake_run(tmp_path, monkeypatch):
    """Runs a stand-in that shrinks files to a quarter, and returns the finished dialog, still open."""
    script = tmp_path / "fake.py"
    script.write_text(FAKE)
    monkeypatch.setattr(tools, "SCRIPT", script)

    def go(source, open_result=False, review=True):
        run = tools.RunDialog(tools.Job(source, [], "_compressed", None, tmp_path / "out", open_result, review),
                              None, "t")
        run.show()
        deadline = time.monotonic() + 20
        while run.button.text() == tools.tr("cancel") and time.monotonic() < deadline:
            QtWidgets.QApplication.processEvents()
        return run
    return go


def test_the_savings_of_every_file_are_shown(tmp_path, fake_run):
    folder = tmp_path / "in"
    folder.mkdir()
    for name, size in (("a", 2_000_000), ("grown", 200_000), ("same", 1000), ("old_ocr", 1000)):
        (folder / f"{name}.pdf").write_bytes(b"x" * size)
    run = fake_run(folder)
    text = run.status.text()
    assert "a: 2.00 MB → 500 KB (75% smaller)" in text
    assert "grown: 200 KB → 400 KB (100% larger)" in text
    assert "same: no file created" in text
    assert "Total: 2.20 MB → 900 KB (59% smaller)" in text
    (folder / "bad.pdf").write_bytes(b"x" * 1000)
    run = fake_run(folder)
    text = run.status.text()
    assert not run.succeeded and "a: 2.00 MB → 500 KB" in text and "no file created" not in text


def test_the_result_opens_only_when_asked_after_the_summary(tmp_path, fake_run):
    (tmp_path / "a.pdf").write_bytes(b"x" * 8000)
    run = fake_run(tmp_path / "a.pdf", open_result=True)
    assert run.isVisible() and "8 KB → 2 KB (75% smaller)" in run.status.text()
    run.reject()
    assert run.result() == QtWidgets.QDialog.DialogCode.Rejected
    run = fake_run(tmp_path / "a.pdf", open_result=True)
    run.button.click()
    assert run.result() == QtWidgets.QDialog.DialogCode.Accepted
    run = fake_run(tmp_path / "a.pdf", open_result=True, review=False)
    assert not run.isVisible() and run.result() == QtWidgets.QDialog.DialogCode.Accepted
