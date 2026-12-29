"""Dialogs that run pdfvac.py: classic OCR and optimization."""
from __future__ import annotations

import importlib.metadata
import importlib.util
import io
import os
import shutil
import signal
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import pymupdf
from PySide6.QtCore import QProcess, QProcessEnvironment, QSettings, Qt
from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QDialog, QDialogButtonBox, QFileDialog, QGroupBox,
                               QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton,
                               QRadioButton, QSpinBox, QVBoxLayout, QWidget)

from .document import EditableDocument
from .i18n import tr

SCRIPT = Path(__file__).resolve().parents[2] / "pdfvac.py"
OWN_SUFFIXES = ("_ocr", "_compressed", "_compresso")  # pdfvac.py skips these in a folder


def remove_background_supported() -> bool:
    """Several ocrmypdf releases accept the option and then fail with NotImplementedError."""
    spec = importlib.util.find_spec("ocrmypdf")
    if not spec or not spec.origin:
        return True
    try:
        source = Path(spec.origin).with_name("_pipeline.py").read_text(encoding="utf-8")
    except OSError:
        return True
    return "--remove-background is temporarily not implemented" not in source


def ocr_needs_ghostscript() -> bool:
    """ocrmypdf 16 refuses to start without it, whatever the options."""
    try:
        return importlib.metadata.version("ocrmypdf").startswith("16.")
    except importlib.metadata.PackageNotFoundError:
        return False


@dataclass
class Job:
    source: Path | None  # None: the open document
    options: list[str]
    suffix: str
    out_file: Path | None
    out_dir: Path | None
    open_result: bool
    review: bool = False  # stay open to show what was saved, even when the result is to be opened


def _pdfs(folder: Path) -> list[Path]:
    """What pdfvac.py processes in a folder."""
    return [f for f in folder.iterdir() if f.suffix.lower() == ".pdf" and not f.stem.endswith(OWN_SUFFIXES)]


class Choice(QButtonGroup):
    """Radio buttons that each stand for a value."""

    def __init__(self, parent: QWidget, layout: QVBoxLayout, prefix: str, values: list[str]):
        super().__init__(parent)
        self.buttons_by_value = {}
        for v in values:
            b = QRadioButton(tr(f"{prefix}_{v}"))
            self.addButton(b)
            layout.addWidget(b)
            self.buttons_by_value[v] = b
        self.buttons_by_value[values[0]].setChecked(True)

    def value(self) -> str:
        return next(v for v, b in self.buttons_by_value.items() if b.isChecked())

    def select(self, value: str) -> None:
        self.buttons_by_value[value].setChecked(True)

    def enable(self, value: str, on: bool) -> None:
        self.buttons_by_value[value].setEnabled(on)


class ToolDialog(QDialog):
    title = ""
    suffix = ""
    review = False

    def __init__(self, doc: EditableDocument | None, parent: QWidget | None = None):
        super().__init__(parent)
        self.settings = QSettings("pdfvac", "pdfedit")
        self.doc = doc
        self.setWindowTitle(tr(self.title).replace("&", "").rstrip("…"))
        root = QVBoxLayout(self)
        columns = QHBoxLayout()
        root.addLayout(columns)
        left, right = QVBoxLayout(), QVBoxLayout()
        columns.addLayout(left)
        columns.addLayout(right)

        box = self._group(left, "source")
        self.source = Choice(self, box, "source", ["document", "file", "folder"])
        self.source_path = self._path_row(box, self._browse_source)
        if doc:
            self.source.buttons_by_value["document"].setText(tr("source_document_named", name=doc.name))
        else:
            self.source.enable("document", False)
            self.source.select("file")

        self._build_options(left, right)

        box = self._group(right, "output")
        self.output = Choice(self, box, "output", ["beside", "file", "folder"])
        self.output_path = self._path_row(box, self._browse_output)
        self.open_result = QCheckBox(tr("open_result"))
        self.open_result.setChecked(True)
        box.addWidget(self.open_result)
        left.addStretch()
        right.addStretch()

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText(tr("start"))
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText(tr("cancel"))
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

        self.source.buttonToggled.connect(lambda _b, on: on and self._source_changed())
        self.output.buttonToggled.connect(lambda _b, on: on and self._output_changed())
        self._sync()

    def _build_options(self, left: QVBoxLayout, right: QVBoxLayout) -> None:
        raise NotImplementedError

    def options(self) -> list[str]:
        raise NotImplementedError

    # --- widgets -------------------------------------------------------------------------

    def _group(self, root: QVBoxLayout, key: str) -> QVBoxLayout:
        group = QGroupBox(tr(f"group_{key}"))
        root.addWidget(group)
        return QVBoxLayout(group)

    def _check(self, layout: QVBoxLayout, key: str, checked: bool = False) -> QCheckBox:
        c = QCheckBox(tr(f"opt_{key}"))
        c.setChecked(checked)
        layout.addWidget(c)
        return c

    def _path_row(self, layout: QVBoxLayout, browse) -> QLineEdit:
        edit = QLineEdit()
        edit.setMinimumWidth(220)
        button = QPushButton(tr("browse"))
        button.clicked.connect(browse)
        edit.browse_button = button
        row = QHBoxLayout()
        row.addWidget(edit)
        row.addWidget(button)
        layout.addLayout(row)
        return edit

    def _source_changed(self) -> None:
        self.source_path.clear()
        self._sync()

    def _output_changed(self) -> None:
        self.output_path.clear()
        self._sync()

    def _sync(self) -> None:
        source = self.source.value()
        beside = source != "document" or bool(self.doc and self.doc.path)
        self.output.enable("beside", beside)
        self.output.enable("file", source != "folder")
        if not self.output.checkedButton().isEnabled():
            self.output.select("folder")
        self.open_result.setEnabled(source != "folder")
        for edit, on in ((self.source_path, source != "document"), (self.output_path, self.output.value() != "beside")):
            edit.setEnabled(on)
            edit.browse_button.setEnabled(on)

    def _start_dir(self) -> str:
        return self.settings.value("last_dir", str(Path.home()))

    def _browse_source(self) -> None:
        if self.source.value() == "folder":
            path = QFileDialog.getExistingDirectory(self, tr("source_folder"), self._start_dir())
        else:
            path, _ = QFileDialog.getOpenFileName(self, tr("source_file"), self._start_dir(), tr("pdf_filter"))
        if path:
            self.source_path.setText(path)

    def _browse_output(self) -> None:
        if self.output.value() == "folder":
            path = QFileDialog.getExistingDirectory(self, tr("output_folder"), self._start_dir())
        else:
            # accept() asks about overwriting, also for typed paths.
            path, _ = QFileDialog.getSaveFileName(self, tr("output_file"), self._start_dir(), tr("pdf_filter"),
                                                  options=QFileDialog.Option.DontConfirmOverwrite)
        if path:
            self.output_path.setText(path)

    # --- result --------------------------------------------------------------------------

    def _path(self, edit: QLineEdit) -> Path | None:
        text = edit.text().strip()
        return Path(text).expanduser().absolute() if text else None

    def job(self) -> Job:
        source = None if self.source.value() == "document" else self._path(self.source_path)
        output, out_file, out_dir = self.output.value(), None, None
        if output == "file":
            out_file = self._path(self.output_path)
            if out_file and out_file.suffix.lower() != ".pdf":
                out_file = out_file.with_name(out_file.name + ".pdf")
        elif output == "folder":
            out_dir = self._path(self.output_path)
        elif self.source.value() == "document":
            out_dir = self.doc.path.absolute().parent
        elif source:
            out_dir = source if self.source.value() == "folder" else source.parent
        return Job(source, self.options(), self.suffix, out_file, out_dir,
                   self.open_result.isEnabled() and self.open_result.isChecked(), self.review)

    def problem(self, job: Job) -> str | None:
        kind = self.source.value()
        if kind == "file" and not (job.source and job.source.is_file()):
            return tr("source_file_missing")
        if kind == "folder" and not (job.source and job.source.is_dir()):
            return tr("source_folder_missing")
        if not (job.out_file or job.out_dir):
            return tr("output_missing")
        if missing := [name for tool, name in self.tools().items() if not shutil.which(tool)]:
            return tr("tools_missing", names=", ".join(missing))
        return None

    def tools(self) -> dict[str, str]:
        """The programs the chosen options need, and what to call them."""
        raise NotImplementedError

    def _confirmed(self, job: Job) -> bool:
        """Whether to go on, after asking about anything the user may not expect."""
        return True

    def _existing_targets(self, job: Job) -> list[Path]:
        if job.out_file:
            targets = [job.out_file]
        else:
            if job.source is None:
                stems = [Path(self.doc.name).stem]
            elif job.source.is_dir():
                stems = [f.stem for f in _pdfs(job.source)]
            else:
                stems = [job.source.stem]
            targets = [job.out_dir / f"{s}{job.suffix}.pdf" for s in stems]
        return [t for t in targets if t.exists()]

    def accept(self) -> None:
        job = self.job()
        if problem := self.problem(job):
            QMessageBox.warning(self, self.windowTitle(), problem)
            return
        if existing := self._existing_targets(job):
            names = "\n".join(t.name for t in existing[:10]) + ("\n…" if len(existing) > 10 else "")
            if QMessageBox.question(self, self.windowTitle(), tr("overwrite", names=names)) \
                    != QMessageBox.StandardButton.Yes:
                return
        if self._confirmed(job):
            super().accept()


def _count_text(source: Path | io.BytesIO) -> tuple[int, int]:
    """Pages with text, as ocrmypdf sees them when it skips some: blanks and text off the page count too."""
    try:
        from ocrmypdf.pdfinfo import PdfInfo
        pages = [page.has_text for page in PdfInfo(source).pages]
    except Exception:  # noqa: BLE001 - damaged, locked, or no ocrmypdf: the run reports it
        return 0, 0
    return sum(pages), len(pages)


class OcrDialog(ToolDialog):
    title = "classic_ocr"
    suffix = "_ocr"

    def _build_options(self, left: QVBoxLayout, right: QVBoxLayout) -> None:
        box = self._group(left, "existing_text")
        self.existing = Choice(self, box, "existing", ["skip", "redo", "force"])

        box = self._group(left, "recognition")
        row = QHBoxLayout()
        row.addWidget(QLabel(tr("clearscan_langs")))
        self.lang = QLineEdit(self.settings.value("ocr_lang", "ita+eng"))
        self.lang.setMinimumWidth(110)
        row.addWidget(self.lang)
        box.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(QLabel(tr("jobs")))
        self.jobs = QSpinBox()
        self.jobs.setRange(0, 256)
        self.jobs.setSpecialValueText(tr("jobs_auto"))
        row.addWidget(self.jobs)
        row.addStretch()
        box.addLayout(row)

        box = self._group(right, "cleanup")
        self.deskew = self._check(box, "deskew", True)
        self.rotate = self._check(box, "rotate", True)
        self.clean = self._check(box, "clean")
        self.remove_background = self._check(box, "remove_background")
        self._has_unpaper = bool(shutil.which("unpaper"))
        self._can_remove_background = remove_background_supported()
        if not self._has_unpaper:
            self.clean.setText(f"{self.clean.text()} — {tr('needs_unpaper')}")
        if not self._can_remove_background:
            self.remove_background.setText(f"{self.remove_background.text()} — {tr('needs_other_ocrmypdf')}")

        box = self._group(right, "compression")
        self.max_compress = self._check(box, "max_compress")
        # The Ghostscript pass strips PDF/A conformance, so the two exclude each other.
        self.format = Choice(self, box, "format", ["pdf", "gs", "pdfa"])

        self.existing.buttonToggled.connect(lambda *_: self._sync_cleanup())
        self._sync_cleanup()

    def _sync_cleanup(self) -> None:
        # ocrmypdf cannot alter the page image when it only replaces the text layer.
        alters = self.existing.value() != "redo"
        self.deskew.setEnabled(alters)
        self.clean.setEnabled(alters and self._has_unpaper)
        self.remove_background.setEnabled(alters and self._can_remove_background)

    def options(self) -> list[str]:
        def on(check: QCheckBox) -> bool:
            return check.isEnabled() and check.isChecked()

        out = [f"--lang={self.lang.text().strip()}"]
        if self.jobs.value():
            out.append(f"--jobs={self.jobs.value()}")
        flags = {
            "--redo-ocr": self.existing.value() == "redo",
            "--force-ocr": self.existing.value() == "force",
            "--no-deskew": not on(self.deskew),
            "--no-rotate": not on(self.rotate),
            "--clean": on(self.clean),
            "--remove-background": on(self.remove_background),
            "--max-compress": on(self.max_compress),
            "--gs": self.format.value() == "gs",
            "--pdfa": self.format.value() == "pdfa",
        }
        return out + [flag for flag, wanted in flags.items() if wanted]

    def tools(self) -> dict[str, str]:
        ghostscript = {"gs": "ghostscript"} if self.format.value() != "pdf" or ocr_needs_ghostscript() else {}
        return {"tesseract": "tesseract"} | ghostscript

    def _confirmed(self, job: Job) -> bool:
        if self.existing.value() != "skip":
            return True
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            have, total = self._pages_with_text(job)
        finally:
            QApplication.restoreOverrideCursor()
        return not have or QMessageBox.question(self, self.windowTitle(), tr("text_skipped", count=have, total=total)) \
            == QMessageBox.StandardButton.Yes

    def _pages_with_text(self, job: Job) -> tuple[int, int]:
        if job.source is None:
            return _count_text(io.BytesIO(self.doc.doc.tobytes()))
        counts = [_count_text(path) for path in (_pdfs(job.source) if job.source.is_dir() else [job.source])]
        return sum(have for have, _ in counts), sum(total for _, total in counts)

    def problem(self, job: Job) -> str | None:
        return super().problem(job) or (None if self.lang.text().strip() else tr("lang_missing"))

    def accept(self) -> None:
        super().accept()
        if self.result() == QDialog.DialogCode.Accepted:
            self.settings.setValue("ocr_lang", self.lang.text().strip())


class OptimizeDialog(ToolDialog):
    title = "optimize"
    suffix = "_compressed"
    review = True

    def _build_options(self, left: QVBoxLayout, right: QVBoxLayout) -> None:
        box = self._group(left, "preset")
        self.preset = Choice(self, box, "preset", ["screen", "ebook", "printer", "prepress"])
        self.preset.select("ebook")
        box = self._group(right, "fonts")
        self.fonts = Choice(self, box, "fonts", ["keep", "dedup", "shrink"])

    def tools(self) -> dict[str, str]:
        return {"gs": "ghostscript"}

    def options(self) -> list[str]:
        fonts = {"keep": [], "dedup": ["--dedup-font"], "shrink": ["--shrink-fonts"]}
        return ["--compress-only", f"--preset={self.preset.value()}", *fonts[self.fonts.value()]]


def _size(n: int) -> str:
    return f"{n / 1e6:.2f} MB" if n >= 1e6 else f"{n / 1e3:.0f} KB"


def _change(before: int, after: int) -> str:
    percent = f"{abs(1 - after / before) * 100:.0f}"
    return tr("size_larger" if after > before else "size_smaller", before=_size(before), after=_size(after),
              percent=percent)


class RunDialog(QDialog):
    """Runs pdfvac.py on a job; the output reaches its destination only once the run has ended."""

    def __init__(self, job: Job, doc: EditableDocument | None, title: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.job = job
        self.results: list[Path] = []
        self._sizes: dict[str, tuple[int, int]] = {}  # of each result's source and of the result
        self.succeeded = False
        self._cancelled = False
        self.setWindowTitle(title)
        self.resize(640, 360)
        root = QVBoxLayout(self)
        self.status = QLabel(tr("tool_running"))
        self.status.setWordWrap(True)
        self.bar = QProgressBar()
        self.bar.setRange(0, 0)
        self.log = QPlainTextEdit(readOnly=True)
        self.button = QPushButton(tr("cancel"))
        self.button.clicked.connect(self.reject)
        for w in (self.status, self.bar, self.log):
            root.addWidget(w)
        root.addWidget(self.button, alignment=Qt.AlignmentFlag.AlignRight)

        self._tmp = tempfile.TemporaryDirectory(prefix="pdfedit-", ignore_cleanup_errors=True)
        tmp = Path(self._tmp.name)
        self._out = tmp / "out"
        for name in ("in", "out", "work"):
            (tmp / name).mkdir()
        source = job.source or self._document_source(doc, tmp / "in")
        files = sorted(_pdfs(source)) if source.is_dir() else [source]
        # now: the result may replace its own source
        self._before = {f.stem: f.stat().st_size for f in reversed(files) if f.is_file()}

        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONUNBUFFERED", "1")
        env.insert("PYTHONIOENCODING", "utf-8")
        env.insert("TMPDIR", str(tmp / "work"))
        self.process = QProcess(self)
        self.process.setProcessEnvironment(env)
        self.process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        # Own session: cancelling must also reach tesseract and Ghostscript.
        params = QProcess.UnixProcessParameters()
        params.flags = QProcess.UnixProcessFlag.CreateNewSession
        self.process.setUnixProcessParameters(params)
        self.process.readyReadStandardOutput.connect(self._read)
        self.process.finished.connect(self._finished)
        self.process.errorOccurred.connect(self._error)
        self._buffer = b""
        self.process.start(sys.executable, [str(SCRIPT), str(source), "-d", str(self._out), *job.options])

    @staticmethod
    def _document_source(doc: EditableDocument, folder: Path) -> Path:
        if doc.path and doc.path.is_file() and not doc.modified:
            return doc.path.absolute()
        src = folder / f"{Path(doc.name).stem}.pdf"
        # as saving would write it, so that the sizes compare
        with pymupdf.open("pdf", doc.doc.tobytes()) as copy:
            src.write_bytes(copy.tobytes(garbage=3, deflate=True, use_objstms=1))
        return src

    def _read(self) -> None:
        self._buffer += self.process.readAllStandardOutput().data()
        *lines, self._buffer = self._buffer.split(b"\n")
        self._log(lines)

    def _log(self, lines: list[bytes]) -> None:
        for raw in lines:
            line = raw.decode("utf-8", "replace").rstrip()
            if line and "━" not in line:  # ocrmypdf's progress bars
                self.log.appendPlainText(line)

    def _error(self, error: QProcess.ProcessError) -> None:
        if error == QProcess.ProcessError.FailedToStart:
            self._end(tr("tool_failed"))
            self.log.appendPlainText(self.process.errorString())

    def _finished(self, code: int, status: QProcess.ExitStatus) -> None:
        self._read()
        self._log([self._buffer])
        if self._cancelled:
            self._tmp.cleanup()
            super().reject()
            return
        try:
            self._deliver()
        except OSError as e:
            self._end(tr("save_failed", error=e))
            return
        if code or status != QProcess.ExitStatus.NormalExit:
            self._end(tr("tool_partial", count=len(self.results)) + "\n\n" + self._summary() if self.results
                      else tr("tool_failed"))
            return
        self.succeeded = True
        if not self.results:
            self._end(tr("tool_no_gain"))
        else:
            unchanged = [n for n in self._before if n not in self._sizes]
            names = "\n".join(str(r) for r in self.results[:10]) + ("\n…" if len(self.results) > 10 else "")
            self._end(tr("tool_done", names=names) + "\n\n" + self._summary(unchanged))
            if self.job.open_result and self.job.review:
                self.button.setText(tr("open_the_result"))
                self.button.clicked.disconnect()
                self.button.clicked.connect(self.accept)
            elif self.job.open_result:
                self.accept()

    def _summary(self, unchanged: list[str] = ()) -> str:
        """How much each file has changed, and all of them together."""
        lines = [_change(*sizes) if len(self._before) == 1 else f"{name}: {_change(*sizes)}"
                 for name, sizes in self._sizes.items()]
        lines += [f"{name}: {tr('not_smaller')}" for name in unchanged]
        if len(lines) > 10:
            lines[10:] = ["…"]
        if len(self._sizes) > 1:
            lines.append(tr("size_total", change=_change(*map(sum, zip(*self._sizes.values())))))
        return "\n".join(lines)

    def _deliver(self) -> None:
        for f in sorted(self._out.glob(f"*{self.job.suffix}.pdf")):
            target = self.job.out_file or self.job.out_dir / f.name
            target.parent.mkdir(parents=True, exist_ok=True)
            fd, partial = tempfile.mkstemp(prefix=".pdfedit-", suffix=".pdf", dir=target.parent)
            os.close(fd)
            try:
                shutil.copyfile(f, partial)
                shutil.copymode(target if target.exists() else f, partial)
                os.replace(partial, target)
            except BaseException:
                Path(partial).unlink(missing_ok=True)
                raise
            self.results.append(target)
            name = f.stem.removesuffix(self.job.suffix)
            if before := self._before.get(name):
                self._sizes[name] = before, target.stat().st_size

    def _end(self, message: str) -> None:
        self._tmp.cleanup()
        self.bar.hide()
        self.status.setText(message)
        self.button.setText(tr("close"))

    def reject(self) -> None:
        if self.process.state() == QProcess.ProcessState.NotRunning:
            super().reject()
            return
        self._cancelled = True
        self.button.setEnabled(False)
        if pid := self.process.processId():
            try:
                os.killpg(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
