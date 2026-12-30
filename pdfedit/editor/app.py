"""Main window of the PDF editor."""
from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

from PySide6.QtCore import QObject, QSettings, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QAction, QActionGroup, QColor, QFont, QIcon, QKeySequence, QTextCharFormat
from PySide6.QtWidgets import (QApplication, QColorDialog, QDoubleSpinBox, QFileDialog, QFontComboBox, QLabel,
                               QMainWindow, QMessageBox, QProgressDialog, QToolBar)

from ..areas import PageAreas, visible_box
from .areas import ClearScanDialog
from .document import ALL_PAGES, EditableDocument
from .i18n import tr
from .organizer import Organizer
from .pdfvac_tools import OcrDialog, OptimizeDialog, RunDialog, ToolDialog
from .retouch import SIZES
from .view import S, PageView

ICON = Path(__file__).resolve().parents[2] / "pdfvac-logo" / "svg" / "pdfvac-icon.svg"
OPENABLE = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}


class _ClearScanJob(QObject):
    progress = Signal(int, int)
    finished = Signal(object, object)  # stats, error

    def __init__(self, src: Path, dst: Path, lang: str, handwriting: str, fonts: str,
                 areas: list[PageAreas] | None = None, rest: str = "keep"):
        super().__init__()
        self.src, self.dst, self.lang, self.handwriting = src, dst, lang, handwriting
        self.fonts, self.areas, self.rest = fonts, areas, rest
        self.cancelled = False

    def run(self) -> None:
        from ..clearscan import Cancelled, Options, convert
        try:
            opts = Options(lang=self.lang, handwriting=self.handwriting, fonts=self.fonts)
            stats = convert(self.src, self.dst, opts,
                            progress=self.progress.emit, areas=self.areas, rest=self.rest,
                            cancelled=lambda: self.cancelled)
            self.finished.emit(stats, None)
        except Cancelled:
            self.finished.emit(None, None)
        except Exception as e:  # noqa: BLE001 - reported in the UI
            self.finished.emit(None, e)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.settings = QSettings("pdfvac", "pdfedit")
        self.doc: EditableDocument | None = None
        self.view = PageView(self)
        self.setCentralWidget(self.view)
        self.setAcceptDrops(True)
        self.page_label = QLabel()
        self.zoom_label = QLabel()
        self.statusBar().addPermanentWidget(self.page_label)
        self.statusBar().addPermanentWidget(self.zoom_label)
        self._build_actions()
        self._build_toolbars()
        self.view.pageChanged.connect(lambda p, n: self.page_label.setText(tr("page_status", page=p + 1, count=n)))
        self.view.zoomChanged.connect(lambda z: self.zoom_label.setText(f"{z * 100:.0f}%"))
        self.view.editingChanged.connect(self._editing_changed)
        self.view.formatChanged.connect(self._show_format)
        self.view.documentChanged.connect(self._update_state)
        self.view.selectionChanged.connect(self._update_state)
        self.view.failed.connect(lambda msg: QMessageBox.warning(self, tr("error_title"), tr("edit_failed", error=msg)))
        self._editing_changed(False)
        self._update_state()
        self.resize(1100, 900)
        self._job = None

    # --- setup ---------------------------------------------------------------------------

    def _action(self, key, slot, shortcut=None, icon=None, checkable=False) -> QAction:
        a = QAction(QIcon.fromTheme(icon) if icon else QIcon(), tr(key), self)
        if shortcut:
            a.setShortcut(shortcut)
        a.setCheckable(checkable)
        a.triggered.connect(slot)
        return a

    def _build_actions(self) -> None:
        K = QKeySequence.StandardKey
        self.a_open = self._action("open", self.open_dialog, K.Open, "document-open")
        self.a_save = self._action("save", self.save, K.Save, "document-save")
        self.a_save_as = self._action("save_as", self.save_as, K.SaveAs, "document-save-as")
        self.a_quit = self._action("quit", self.close, K.Quit, "application-exit")
        self.a_undo = self._action("undo", self.undo, K.Undo, "edit-undo")
        self.a_redo = self._action("redo", self.redo, K.Redo, "edit-redo")
        self.a_zoom_in = self._action("zoom_in", lambda: self.view.set_zoom(self.view.zoom * 1.2), K.ZoomIn, "zoom-in")
        self.a_zoom_out = self._action("zoom_out", lambda: self.view.set_zoom(self.view.zoom / 1.2), K.ZoomOut,
                                       "zoom-out")
        self.a_fit = self._action("fit_width", self.view.fit_width, "Ctrl+0", "zoom-fit-width")
        self.a_clearscan = self._action("clearscan", self.clearscan, "Ctrl+Shift+R", "scanner")
        self.a_ocr = self._action("classic_ocr", lambda: self.run_tool(OcrDialog))
        self.a_optimize = self._action("optimize", lambda: self.run_tool(OptimizeDialog))
        self.a_organize = self._action("organize", self.organize, "Ctrl+Shift+O")
        self.a_tool_edit = self._action("tool_edit", lambda: self.view.tool_requested("edit"), "E",
                                        "edit-select-text", True)
        self.a_tool_text = self._action("tool_add_text", lambda: self.view.tool_requested("add_text"), "T",
                                        "insert-text", True)
        self.a_tool_select = self._action("tool_select", lambda: self.view.tool_requested("select"), "S",
                                          "select-rectangular", True)
        self.a_tool_erase = self._action("tool_erase", lambda: self.view.tool_requested("erase"), "R",
                                         "draw-eraser", True)
        self.a_cut = self._action("cut", lambda: (self.view.retouch or self.view).cut(), K.Cut, "edit-cut")
        self.a_copy = self._action("copy", lambda: (self.view.retouch or self.view).copy(), K.Copy, "edit-copy")
        self.a_paste = self._action("paste", lambda: (self.view.retouch or self.view).paste(), K.Paste, "edit-paste")
        self.a_delete = self._action("delete", lambda: (self.view.retouch or self.view).delete(), None, "edit-delete")
        self.a_add_image = self._action("add_image", self.add_image, "I", "insert-image")
        tools = QActionGroup(self)
        self.tool_actions = {"edit": self.a_tool_edit, "add_text": self.a_tool_text, "select": self.a_tool_select,
                             "erase": self.a_tool_erase}
        for a in self.tool_actions.values():
            tools.addAction(a)
        self.a_tool_edit.setChecked(True)
        self.view.toolChanged.connect(self._tool_changed)

        m = self.menuBar().addMenu(tr("menu_file"))
        m.addActions([self.a_open, self.a_save, self.a_save_as])
        m.addSeparator()
        m.addAction(self.a_quit)
        m = self.menuBar().addMenu(tr("menu_edit"))
        m.addActions([self.a_undo, self.a_redo])
        m.addSeparator()
        m.addActions([self.a_cut, self.a_copy, self.a_paste, self.a_delete])
        m.addSeparator()
        m.addActions([*self.tool_actions.values(), self.a_add_image])
        m = self.menuBar().addMenu(tr("menu_view"))
        m.addActions([self.a_zoom_in, self.a_zoom_out, self.a_fit])
        m = self.menuBar().addMenu(tr("menu_tools"))
        m.addAction(self.a_clearscan)
        m.addSeparator()
        m.addActions([self.a_ocr, self.a_optimize])
        m.addSeparator()
        m.addAction(self.a_organize)

    def _tool_changed(self, tool: str) -> None:
        self.tool_actions[tool].setChecked(True)
        retouch = self.view.retouch
        self.retouch_bar.setVisible(retouch is not None)
        if retouch:
            retouch.changed.connect(self._retouch_changed, Qt.ConnectionType.UniqueConnection)
            self.a_eraser_size.setVisible(tool == "erase")
            self.retouch_label.setText(tr(f"retouch_hint_{tool}"))
            self._retouch_changed()
        self._update_state()

    def _retouch_changed(self) -> None:
        self.eraser_size.blockSignals(True)
        self.eraser_size.setValue(self.view.retouch.size)
        self.eraser_size.blockSignals(False)
        self._update_state()

    def _set_eraser_size(self, size: float) -> None:
        if self.view.retouch:
            self.view.retouch.set_size(size)

    def _build_toolbars(self) -> None:
        main = QToolBar("main", self)
        main.setObjectName("main")
        main.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonFollowStyle)
        main.addActions([self.a_open, self.a_save, self.a_undo, self.a_redo])
        main.addSeparator()
        main.addActions([*self.tool_actions.values(), self.a_add_image])
        main.addSeparator()
        main.addActions([self.a_zoom_out, self.a_zoom_in, self.a_fit])
        main.addSeparator()
        main.addAction(self.a_clearscan)
        self.addToolBar(main)
        for action in (self.a_undo, self.a_redo, *self.tool_actions.values(), self.a_add_image, self.a_zoom_out,
                       self.a_zoom_in, self.a_fit):
            main.widgetForAction(action).setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)

        fmt = QToolBar("format", self)
        fmt.setObjectName("format")
        self.font_box = QFontComboBox()
        self.font_box.setFontFilters(QFontComboBox.FontFilter.ScalableFonts)
        self.font_box.currentFontChanged.connect(self._set_family)
        self.size_box = QDoubleSpinBox()
        self.size_box.setRange(1, 400)
        self._shown_size = self.size_box.value()
        self.size_box.setDecimals(1)
        self.size_box.setSingleStep(0.5)
        self.size_box.setSuffix(" pt")
        self.size_box.setToolTip(tr("font_size"))
        self.size_box.editingFinished.connect(self._set_size)
        fmt.addWidget(self.font_box)
        fmt.addWidget(self.size_box)
        self.a_bold = self._action("bold", self._set_bold, QKeySequence.StandardKey.Bold, "format-text-bold", True)
        self.a_italic = self._action("italic", self._set_italic, QKeySequence.StandardKey.Italic,
                                     "format-text-italic", True)
        self.a_color = self._action("color", self._set_color, None, "format-text-color")
        fmt.addActions([self.a_bold, self.a_italic, self.a_color])
        fmt.addSeparator()
        self.align_actions = {}
        group = QActionGroup(self)
        for key, icon in (("left", "format-justify-left"), ("center", "format-justify-center"),
                          ("right", "format-justify-right"), ("justify", "format-justify-fill")):
            a = self._action(f"align_{key}", lambda _=False, k=key: self.view.set_alignment(k), None, icon, True)
            group.addAction(a)
            fmt.addAction(a)
            self.align_actions[key] = a
        self.addToolBarBreak()
        self.addToolBar(fmt)
        self.format_bar = fmt

        bar = QToolBar("areas", self)
        bar.setObjectName("areas")
        bar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.areas_label = QLabel()
        bar.addWidget(self.areas_label)
        self.a_areas_start = self._action("start", self._start_areas, None, "media-playback-start")
        self.a_areas_cancel = self._action("cancel", self._end_areas, None, "dialog-cancel")
        bar.addActions([self.a_areas_start, self.a_areas_cancel])
        self.addToolBarBreak()
        self.addToolBar(bar)
        bar.toggleViewAction().setVisible(False)
        bar.hide()
        self.areas_bar = bar

        bar = QToolBar("retouch", self)
        bar.setObjectName("retouch")
        bar.addActions([self.a_cut, self.a_copy, self.a_paste, self.a_delete])
        self.eraser_size = QDoubleSpinBox()
        self.eraser_size.setRange(*SIZES)
        self.eraser_size.setDecimals(0)
        self.eraser_size.setPrefix(tr("eraser_size") + " ")
        self.eraser_size.setSuffix(" pt")
        self.eraser_size.valueChanged.connect(self._set_eraser_size)
        self.a_eraser_size = bar.addWidget(self.eraser_size)
        self.retouch_label = QLabel()
        bar.addWidget(self.retouch_label)
        self.addToolBarBreak()
        self.addToolBar(bar)
        bar.toggleViewAction().setVisible(False)
        bar.hide()
        self.retouch_bar = bar

    # --- formatting ----------------------------------------------------------------------

    def _editing_changed(self, editing: bool) -> None:
        self.format_bar.setEnabled(editing)
        self._update_state()

    def _show_format(self, fmt: QTextCharFormat, align: str) -> None:
        f = fmt.font()
        for w in (self.font_box, self.size_box):
            w.blockSignals(True)
        self.font_box.setCurrentFont(QFont(f.family()))
        self.size_box.setValue((f.pixelSize() if f.pixelSize() > 0 else 11 * S) / S)
        for w in (self.font_box, self.size_box):
            w.blockSignals(False)
        self._shown_size = self.size_box.value()
        self.a_bold.setChecked(f.bold())
        self.a_italic.setChecked(f.italic())
        self.align_actions[align].setChecked(True)

    def _merge(self, **props) -> None:
        fmt = QTextCharFormat()
        if "family" in props:
            fmt.setFontFamilies([props["family"]])
        if "size" in props:
            f = QFont()
            f.setPixelSize(max(1, round(props["size"] * S)))
            fmt.setProperty(QTextCharFormat.Property.FontPixelSize, f.pixelSize())
        if "bold" in props:
            fmt.setFontWeight(QFont.Weight.Bold if props["bold"] else QFont.Weight.Normal)
        if "italic" in props:
            fmt.setFontItalic(props["italic"])
        if "color" in props:
            fmt.setForeground(props["color"])
        self.view.merge_format(fmt)

    def _set_family(self, font: QFont) -> None:
        if self.doc and font.family() in self.doc.catalog.families:
            self._merge(family=font.family())

    def _set_size(self) -> None:
        # also called when the box just loses focus; what it shows is rounded, and may stand for several sizes
        if self.size_box.value() == self._shown_size:
            return
        self._merge(size=self.size_box.value())

    def _set_bold(self, on: bool) -> None:
        self._merge(bold=on)

    def _set_italic(self, on: bool) -> None:
        self._merge(italic=on)

    def _set_color(self) -> None:
        c = QColorDialog.getColor(QColor(0, 0, 0), self, tr("color"))
        if c.isValid():
            self._merge(color=c)

    # --- document ------------------------------------------------------------------------

    def _update_state(self) -> None:
        has = self.doc is not None
        areas = self.view.areas
        for a in (self.a_zoom_in, self.a_zoom_out, self.a_fit):
            a.setEnabled(has)
        for a in (self.a_save, self.a_save_as, self.a_clearscan, *self.tool_actions.values(),
                  self.a_add_image, self.a_organize):
            a.setEnabled(has and not areas)
        for a in (self.a_open, self.a_ocr, self.a_optimize):
            a.setEnabled(not areas)
        history = areas.selection if areas else self.doc
        self.a_undo.setEnabled(has and (history.can_undo() or bool(self.view.editor)))
        self.a_redo.setEnabled(has and (history.can_redo() or bool(self.view.editor)))
        retouch = self.view.retouch
        for a in (self.a_cut, self.a_copy, self.a_delete):
            a.setEnabled(bool(retouch.selection if retouch else self.view.selected_box()))
        # while a box is being edited, Ctrl+V belongs to its text
        self.a_paste.setEnabled(bool(has and not areas and not self.view.editor
                                     and (self.doc.clipboard if retouch else self.doc.copied_box)))
        title = tr("app_title")
        if has:
            title = f"{'• ' if self.doc.modified else ''}{self.doc.name} — {title}"
        self.setWindowTitle(title)

    def open_dialog(self) -> None:
        start = self.settings.value("last_dir", str(Path.home()))
        path, _ = QFileDialog.getOpenFileName(self, tr("open"), start, tr("open_filter"))
        if path:
            self.open(Path(path))

    def open(self, path: Path) -> None:
        if not self._confirm_discard():
            return
        try:
            if path.suffix.lower() != ".pdf":
                import pymupdf
                with pymupdf.open(path) as img:
                    doc = EditableDocument(img.convert_to_pdf(), name=path.stem + ".pdf")
            else:
                doc = EditableDocument(path)
        except Exception as e:  # noqa: BLE001
            QMessageBox.critical(self, tr("error_title"), tr("open_failed", error=e))
            return
        self.settings.setValue("last_dir", str(path.parent))
        self._set_doc(doc)

    def _dropped_file(self, event) -> Path | None:
        # some platforms deliver drops even while a modal dialog is open
        if self._job or not self.a_open.isEnabled() or QApplication.activeModalWidget():
            return None
        urls = event.mimeData().urls()
        if len(urls) != 1 or not urls[0].isLocalFile():
            return None
        path = Path(urls[0].toLocalFile())
        return path if path.suffix.lower() in OPENABLE and path.is_file() else None

    def dragEnterEvent(self, event) -> None:
        if self._dropped_file(event):
            event.setDropAction(Qt.DropAction.CopyAction)
            event.accept()

    def dropEvent(self, event) -> None:
        path = self._dropped_file(event)
        if not path:
            return
        # never a move: the file manager would delete the original
        event.setDropAction(Qt.DropAction.CopyAction)
        event.accept()
        self.activateWindow()
        # deferred: a prompt shown from here would block the file manager until answered
        QTimer.singleShot(0, self, lambda: self.open(path))

    def _set_doc(self, doc: EditableDocument) -> None:
        self.doc = doc
        self.view.set_document(doc)
        self._update_state()
        if doc.page_count and not any(doc.blocks(p) for p in range(min(3, doc.page_count))):
            self.statusBar().showMessage(tr("image_only_hint"), 15000)

    def save(self) -> bool:
        if not self.doc:
            return False
        if self.doc.path is None:
            return self.save_as()
        return self._save_to(self.doc.path)

    def save_as(self) -> bool:
        if not self.doc:
            return False
        start = str(self.doc.path or Path(self.settings.value("last_dir", str(Path.home()))) / self.doc.name)
        path, _ = QFileDialog.getSaveFileName(self, tr("save_as"), start, tr("pdf_filter"))
        if not path:
            return False
        if not path.lower().endswith(".pdf"):
            path += ".pdf"
            # the dialog only asked about the name as it was typed
            if Path(path).exists() and QMessageBox.question(
                    self, tr("save_as").replace("&", ""), tr("overwrite_text", name=Path(path).name)
            ) != QMessageBox.StandardButton.Yes:
                return False
        return self._save_to(Path(path))

    def _save_to(self, path: Path) -> bool:
        if not self.view.commit_edit():
            return False
        try:
            self.doc.save(path)
        except Exception as e:  # noqa: BLE001
            QMessageBox.critical(self, tr("error_title"), tr("save_failed", error=e))
            return False
        self.statusBar().showMessage(tr("saved", path=path), 5000)
        self._update_state()
        return True

    def undo(self) -> None:
        if self.view.areas:
            self.view.areas.undo()
            return
        if self.view.undo_text():
            return
        if not self.view.commit_edit():  # its block may not exist any more after the step
            self.view.editor.put_back()  # the only way out of a move that can't be done
            return
        if self.doc:
            self._changed(self.doc.undo())

    def redo(self) -> None:
        if self.view.areas:
            self.view.areas.redo()
            return
        if self.view.redo_text():
            return
        if self.view.commit_edit() and self.doc:
            self._changed(self.doc.redo())

    def _changed(self, pno: int | None) -> None:
        if pno == ALL_PAGES:
            self.view.set_document(self.doc)
            self._update_state()
        elif pno is not None:
            self.view.refresh(pno)

    def _confirm_discard(self) -> bool:
        if not self.view.commit_edit():
            return False
        if not self.doc or not self.doc.modified:
            return True
        ans = QMessageBox.question(self, tr("unsaved_title"), tr("unsaved_text", name=self.doc.name),
                                   QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard
                                   | QMessageBox.StandardButton.Cancel)
        if ans == QMessageBox.StandardButton.Save:
            return self.save()
        return ans == QMessageBox.StandardButton.Discard

    def closeEvent(self, event) -> None:
        if self._confirm_discard():
            if self._job:
                self._cancel_clearscan()
                self._thread.quit()
                self._thread.wait()
            event.accept()
        else:
            event.ignore()

    # --- images --------------------------------------------------------------------------

    def add_image(self) -> None:
        if not self.doc or self._job:
            return
        start = self.settings.value("last_image_dir") or self.settings.value("last_dir", str(Path.home()))
        path, _ = QFileDialog.getOpenFileName(self, tr("add_image"), start, tr("image_filter"))
        if path:
            self.settings.setValue("last_image_dir", str(Path(path).parent))
            self.view.add_image(path)

    # --- pages ---------------------------------------------------------------------------

    def organize(self) -> None:
        if not self.doc or self._job:
            return
        if not self.view.commit_edit():
            return
        dialog = Organizer(self.doc.doc, self.doc.name, self, self.doc.path)
        if not dialog.exec():
            return
        try:
            self.doc.arrange(dialog.arrangement.pages, dialog.arrangement.sources)
        except Exception as e:  # noqa: BLE001 - the document is as before
            QMessageBox.critical(self, tr("error_title"), tr("edit_failed", error=e))
        self._changed(ALL_PAGES)

    # --- pdfvac --------------------------------------------------------------------------

    def run_tool(self, dialog_class: type[ToolDialog]) -> None:
        if self._job:
            return
        if not self.view.commit_edit():
            return
        dialog = dialog_class(self.doc, self)
        if not dialog.exec():
            return
        job = dialog.job()
        run = RunDialog(job, self.doc, dialog.windowTitle(), self)
        if run.exec() and run.results and job.open_result:
            self.open(run.results[0])

    # --- ClearScan -----------------------------------------------------------------------

    def clearscan(self) -> None:
        if not self.doc or self._job or not self.view.commit_edit():
            return
        dialog = ClearScanDialog(self)
        if not dialog.exec() or not self._confirm_history_loss():
            return
        self._lang, self._rest = dialog.lang.text().strip(), dialog.rest.value()
        self._handwriting, self._fonts = dialog.handwriting.value(), dialog.fonts.value()
        scope = dialog.scope.value()
        if scope == "whole":
            self._run_clearscan()
            return
        areas = self.view.begin_areas(base=scope == "except")
        areas.changed.connect(self._update_state)
        self.areas_label.setText(tr(f"areas_hint_{scope}"))
        self.areas_bar.show()
        self._update_state()

    def _confirm_history_loss(self) -> bool:
        """ClearScan replaces the document, so what was done before can't be undone any more."""
        if not (self.doc.modified or self.doc.can_undo() or self.doc.can_redo()):
            return True
        return QMessageBox.question(self, tr("clearscan").replace("&", "").rstrip("…"), tr("history_lost")) \
            == QMessageBox.StandardButton.Yes

    def _end_areas(self) -> None:
        self.view.end_areas()
        self.areas_bar.hide()
        self._update_state()

    def _start_areas(self) -> None:
        pages = self.view.areas.selection.pages
        states = [a.states(visible_box(self.doc.doc[pno])) for pno, a in enumerate(pages)]
        if not any(True in s for s in states):
            QMessageBox.information(self, tr("clearscan"), tr("areas_none"))
            return
        self._end_areas()
        self._run_clearscan(pages if any(False in s for s in states) else None)

    def _run_clearscan(self, areas: list[PageAreas] | None = None) -> None:
        if not self.view.commit_edit():
            return
        tmpdir = Path(tempfile.mkdtemp(prefix="pdfedit-"))
        src, dst = tmpdir / "source.pdf", tmpdir / "editable.pdf"
        src.write_bytes(self.doc.doc.tobytes(garbage=1))
        self._progress = QProgressDialog(tr("clearscan_running"), tr("cancel"), 0, self.doc.page_count, self)
        self._progress.setWindowModality(Qt.WindowModality.WindowModal)
        self._progress.setMinimumDuration(0)
        self._progress.setAutoReset(False)  # the document is still to be written after the last page
        self._job = _ClearScanJob(src, dst, self._lang, self._handwriting, self._fonts, areas, self._rest)
        self._thread = QThread(self)
        self._job.moveToThread(self._thread)
        self._thread.started.connect(self._job.run)
        self._progress.canceled.connect(self._cancel_clearscan)
        # a method of this window, not a lambda: that would run in the job's thread and deadlock the UI
        self._job.progress.connect(self._clearscan_progress)
        self._job.finished.connect(self._clearscan_done)
        self._progress.setValue(0)
        self._thread.start()

    def _clearscan_progress(self, done: int, total: int) -> None:
        if self._job and not self._job.cancelled:
            self._progress.setValue(done)

    def _cancel_clearscan(self) -> None:
        if self._job:
            self._job.cancelled = True

    def _clearscan_done(self, stats, error) -> None:
        self._thread.quit()
        self._thread.wait()
        job, self._job = self._job, None
        self._progress.close()
        data = job.dst.read_bytes() if stats and not job.cancelled else None
        shutil.rmtree(job.src.parent, ignore_errors=True)
        if job.cancelled:
            return
        if error:
            QMessageBox.critical(self, tr("error_title"), str(error))
            return
        name = Path(self.doc.name).stem.removesuffix("_editable") + "_editable.pdf"
        doc = EditableDocument(data, name=name)
        doc.modified = True
        self._set_doc(doc)
        self.statusBar().showMessage(tr("clearscan_areas_done" if job.areas else "clearscan_done", **stats), 10000)


def main(argv: list[str] | None = None) -> int:
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("pdfedit")
    app.setOrganizationName("pdfvac")
    app.setDesktopFileName("pdfedit")
    app.setWindowIcon(QIcon(str(ICON)))
    win = MainWindow()
    win.show()
    if argv:
        win.open(Path(argv[0]))
    return app.exec()
