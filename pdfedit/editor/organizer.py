"""Organize Pages: reorder, rotate, add, delete, and exchange pages with other files.

Modelled on PDF Arranger (https://github.com/pdfarranger/pdfarranger, GPL-3.0), rewritten for Qt.
"""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import pymupdf
from PySide6.QtCore import QEvent, QLine, QPoint, QRect, QSettings, QSize, Qt, QTimer
from PySide6.QtGui import (QAction, QColor, QCursor, QIcon, QImage, QKeySequence, QPainter, QPen, QPixmap,
                           QTransform)
from PySide6.QtWidgets import (QAbstractItemView, QDialog, QDialogButtonBox, QFileDialog, QInputDialog, QListView,
                               QListWidget, QListWidgetItem, QMenu, QMessageBox, QToolBar, QToolButton, QVBoxLayout,
                               QWidget)

from ..arrange import BLANK, Arrangement, PageRef, export, open_source, parse_pages
from .i18n import tr

THUMB = 170  # px, longest side
CACHED = 600  # thumbnails kept in memory
SCROLL_MARGIN = 40  # px from the top and bottom borders where a drag scrolls the list


class PageList(QListWidget):
    """Pages are dragged with plain mouse events: a QDrag gets no wheel events on Wayland. Files arrive as drops."""

    # on the class: Qt calls event() during setup
    _moving = False
    _cancelled = False  # by Esc, with the button still down

    def __init__(self, organizer: Organizer):
        super().__init__(organizer)
        self.organizer = organizer
        self.setViewMode(QListView.ViewMode.IconMode)
        self.setMovement(QListView.Movement.Static)  # rows are moved by the organizer, never placed freely
        self.setResizeMode(QListView.ResizeMode.Adjust)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setIconSize(QSize(THUMB, THUMB))
        self.setGridSize(QSize(THUMB + 24, THUMB + 36))
        self.setUniformItemSizes(True)
        self.setDragEnabled(True)
        self.setAcceptDrops(True)
        self.viewport().setAcceptDrops(True)  # Movement.Static turned it off
        self.setDropIndicatorShown(False)
        self._drag_pos: QPoint | None = None
        self._scroll_timer = QTimer(self, interval=20)
        self._scroll_timer.timeout.connect(self._drag_scroll)

    def drop_row(self, pos) -> int:
        """The row before which something dropped here goes."""
        best = self.count()
        for i in range(self.count()):
            r = self.visualItemRect(self.item(i))
            if pos.y() < r.top() or (pos.y() <= r.bottom() and pos.x() < r.center().x()):
                best = i
                break
        return best

    def drop_bar(self, pos) -> QLine:
        """Where the bar marking drop_row(pos) is drawn."""
        row = self.drop_row(pos)
        # at the end of a line the bar stays there, by the pointer, rather than at the start of the next
        after = row > 0 and (row == self.count() or pos.y() < self.visualItemRect(self.item(row)).top())
        r = self.visualItemRect(self.item(row - 1 if after else row))
        gap = (self.gridSize().width() - r.width()) // 2
        x = min(r.right() + gap, self.viewport().width() - 2) if after else max(r.left() - gap, 2)
        return QLine(x, r.top(), x, r.bottom())

    def _accepts(self, event) -> bool:
        return event.mimeData().hasUrls()

    def dragEnterEvent(self, event):
        event.setAccepted(self._accepts(event))

    def dragMoveEvent(self, event):
        event.setAccepted(self._accepts(event))
        if event.isAccepted():
            self._drag_to(event.position().toPoint())

    def dragLeaveEvent(self, event):
        self._end_drag()

    def dragging(self) -> bool:
        """Until the button is released, even if the drag was cancelled."""
        return self._moving or self._cancelled

    def startDrag(self, actions):
        self._moving = True
        self.viewport().setMouseTracking(True)  # to notice a release that went elsewhere
        self.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
        self._drag_to(self.viewport().mapFromGlobal(QCursor.pos()))

    def mouseMoveEvent(self, event):
        if self._cancelled:
            if event.buttons() & Qt.MouseButton.LeftButton:
                return
            self._end_drag()
        if not self._moving:
            super().mouseMoveEvent(event)
        if self._moving:
            if event.buttons() & Qt.MouseButton.LeftButton:
                self._drag_to(event.position().toPoint())
            else:
                self._end_drag()

    def mousePressEvent(self, event):
        if self._cancelled and event.button() == Qt.MouseButton.LeftButton:
            self._end_drag()  # the release went elsewhere
        if not self.dragging():
            super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        if self._cancelled and event.button() == Qt.MouseButton.LeftButton:
            self._end_drag()
            super().mouseReleaseEvent(event)
        elif not self.dragging():
            super().mouseReleaseEvent(event)
        elif event.button() == Qt.MouseButton.LeftButton:
            row = self.drop_row(event.position().toPoint())
            self._end_drag()
            self.organizer.move(row)

    def wheelEvent(self, event):
        super().wheelEvent(event)
        self.viewport().update()  # the bar follows the pages under the pointer

    def event(self, event):
        if self.dragging() and event.type() == QEvent.Type.ShortcutOverride:
            event.accept()  # no shortcut may change the pages in the middle of a drag
            return True
        return super().event(event)

    def keyPressEvent(self, event):
        if not self.dragging():
            super().keyPressEvent(event)
        elif event.key() == Qt.Key.Key_Escape:
            self._end_drag()
            self._cancelled = True
            self.viewport().setMouseTracking(True)

    def _drag_to(self, pos: QPoint) -> None:
        self._drag_pos = pos
        self._scroll_timer.start()
        self.viewport().update()

    def _end_drag(self) -> None:
        self._moving = self._cancelled = False
        self.viewport().unsetCursor()
        self.viewport().setMouseTracking(False)
        self._scroll_timer.stop()
        self._drag_pos = None
        self.viewport().update()

    def _drag_scroll(self) -> None:
        y, bottom = self._drag_pos.y(), self.viewport().height() - SCROLL_MARGIN
        depth = min(y - SCROLL_MARGIN, 0) + max(y - bottom, 0)
        depth = max(-SCROLL_MARGIN, min(depth, SCROLL_MARGIN))
        if depth:
            bar = self.verticalScrollBar()
            bar.setValue(bar.value() + round(depth / 3))
            self.viewport().update()

    def dropEvent(self, event):
        row = self.drop_row(event.position().toPoint())
        self._end_drag()
        for url in reversed(event.mimeData().urls()):
            if url.isLocalFile():
                self.organizer.insert_file(Path(url.toLocalFile()), row)
        # a copy: the source may delete the files after a move
        event.setDropAction(Qt.DropAction.CopyAction)
        event.accept()

    def paintEvent(self, event):
        super().paintEvent(event)
        if self._drag_pos is None or not self.count():
            return
        painter = QPainter(self.viewport())
        if self._moving:
            self._draw_moving(painter)
        painter.setPen(QPen(QColor(40, 110, 230), 3))
        painter.drawLine(self.drop_bar(self._drag_pos))

    def _draw_moving(self, painter: QPainter) -> None:
        rows, item = self.organizer.rows(), self.currentItem()
        if not rows:
            return
        if item is None or not item.isSelected():
            item = self.item(rows[0])
        page = QRect(self._drag_pos + QPoint(12, 12), QSize(THUMB, THUMB) / 2)
        painter.setOpacity(0.7)
        item.icon().paint(painter, page, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        painter.setOpacity(1)
        if len(rows) > 1:
            badge = QRect(page.topLeft() - QPoint(8, 8), QSize(26, 20))
            painter.fillRect(badge, QColor(40, 110, 230))
            painter.setPen(Qt.GlobalColor.white)
            painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, str(len(rows)))


class Organizer(QDialog):
    def __init__(self, doc: pymupdf.Document, name: str, parent: QWidget | None = None, path: Path | None = None):
        super().__init__(parent)
        self.settings = QSettings("pdfvac", "pdfedit")
        self.arrangement = Arrangement(doc)
        self.stem = Path(name).stem
        self.path = path
        self.clipboard: list[PageRef] = []
        self._thumbs: OrderedDict[tuple, QPixmap] = OrderedDict()
        self.setWindowTitle(tr("organize").replace("&", "").rstrip("…"))
        self.resize(1000, 720)
        root = QVBoxLayout(self)
        self.list = PageList(self)
        self._build_actions(root)
        root.addWidget(self.list)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.ok = buttons.button(QDialogButtonBox.StandardButton.Ok)
        self.ok.setText(tr("apply"))
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText(tr("cancel"))
        for b in buttons.buttons():
            b.setAutoDefault(False)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)
        self.list.itemSelectionChanged.connect(self._sync)
        self.list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.list.customContextMenuRequested.connect(self._context_menu)
        self._timer = QTimer(self)
        self._timer.setInterval(0)
        self._timer.timeout.connect(self._draw_next)
        self.list.verticalScrollBar().valueChanged.connect(lambda _: self._timer.start())
        self._show([])

    def _build_actions(self, root: QVBoxLayout) -> None:
        K = QKeySequence.StandardKey

        def action(key, slot, shortcut=None, icon=None) -> QAction:
            a = QAction(QIcon.fromTheme(icon) if icon else QIcon(), tr(key), self)
            if shortcut:
                a.setShortcut(shortcut)
            a.triggered.connect(lambda _=False: slot())
            self.addAction(a)
            return a

        ar = self.arrangement
        self.a_undo = action("undo", lambda: self._history(ar.undo), K.Undo, "edit-undo")
        self.a_redo = action("redo", lambda: self._history(ar.redo), K.Redo, "edit-redo")
        self.a_insert = action("insert_pages", self.insert_dialog, "Ctrl+I", "document-import")
        self.a_blank = action("insert_blank", lambda: self._show(ar.insert_blank(self._after())), None, "document-new")
        self.a_left = action("rotate_left", lambda: self._change(ar.rotate, -90), "Ctrl+Left", "object-rotate-left")
        self.a_right = action("rotate_right", lambda: self._change(ar.rotate, 90), "Ctrl+Right", "object-rotate-right")
        self.a_delete = action("delete", lambda: self._change(ar.delete), K.Delete, "edit-delete")
        self.a_duplicate = action("duplicate", lambda: self._change(ar.duplicate), "Ctrl+D")
        self.a_reverse = action("reverse_pages", lambda: self._change(ar.reverse))
        self.a_cut = action("cut", self._cut, K.Cut, "edit-cut")
        self.a_copy = action("copy", self._copy, K.Copy, "edit-copy")
        self.a_paste = action("paste_after", lambda: self._show(ar.insert(self.clipboard, self._after())), K.Paste,
                              "edit-paste")
        self.a_paste_before = action("paste_before", lambda: self._show(ar.insert(self.clipboard, self._before())),
                                     "Ctrl+Shift+V")
        self.a_export = action("export_pages", self.export_dialog, "Ctrl+E", "document-export")
        self.a_export_each = action("export_each", self.export_each_dialog)
        self.a_all = action("select_all", self.list.selectAll, K.SelectAll)
        self.a_odd = action("select_odd", lambda: self._select(range(0, self.list.count(), 2)))
        self.a_even = action("select_even", lambda: self._select(range(1, self.list.count(), 2)))
        self.a_invert = action("select_invert",
                               lambda: self._select(set(range(self.list.count())) - set(self.rows())))

        bar = QToolBar(self)
        bar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonFollowStyle)
        bar.addActions([self.a_undo, self.a_redo])
        bar.addSeparator()
        bar.addActions([self.a_insert, self.a_blank, self.a_delete])
        bar.addSeparator()
        bar.addActions([self.a_left, self.a_right])
        bar.addSeparator()
        bar.addAction(self.a_export)
        more = QToolButton(self)
        more.setText(tr("more"))
        more.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        more.setMenu(self.menu())
        bar.addWidget(more)
        root.addWidget(bar)

    def menu(self) -> QMenu:
        menu = QMenu(self)
        for group in ([self.a_cut, self.a_copy, self.a_paste, self.a_paste_before],
                      [self.a_left, self.a_right, self.a_duplicate, self.a_reverse, self.a_delete],
                      [self.a_insert, self.a_blank], [self.a_export, self.a_export_each],
                      [self.a_all, self.a_odd, self.a_even, self.a_invert]):
            menu.addActions(group)
            menu.addSeparator()
        return menu

    def _context_menu(self, pos) -> None:
        if not self.list.dragging():
            self.menu().exec(self.list.mapToGlobal(pos))

    # --- selection -----------------------------------------------------------------------

    def rows(self) -> list[int]:
        return sorted(self.list.row(i) for i in self.list.selectedItems())

    def _select(self, rows) -> None:
        self.list.clearSelection()
        for r in rows:
            self.list.item(r).setSelected(True)

    def _after(self) -> int:
        rows = self.rows()
        return rows[-1] + 1 if rows else self.list.count()

    def _before(self) -> int:
        rows = self.rows()
        return rows[0] if rows else 0

    def _sync(self) -> None:
        rows, ar = self.rows(), self.arrangement
        for a in (self.a_left, self.a_right, self.a_delete, self.a_duplicate, self.a_cut, self.a_copy, self.a_export,
                  self.a_export_each):
            a.setEnabled(bool(rows))
        self.a_reverse.setEnabled(len(rows) > 1)
        for a in (self.a_paste, self.a_paste_before):
            a.setEnabled(bool(self.clipboard))
        self.a_undo.setEnabled(ar.can_undo())
        self.a_redo.setEnabled(ar.can_redo())
        self.ok.setEnabled(ar.changed and bool(ar.pages))

    # --- pages ---------------------------------------------------------------------------

    def _change(self, operation, *args) -> None:
        if rows := self.rows():
            self._show(operation(rows, *args))

    def _history(self, step) -> None:
        step()
        self._show([])

    def move(self, before: int) -> None:
        self._change(self.arrangement.move, before)

    def _copy(self) -> None:
        self.clipboard = [self.arrangement.pages[r] for r in self.rows()] or self.clipboard
        self._sync()

    def _cut(self) -> None:
        self._copy()
        self._change(self.arrangement.delete)

    def _show(self, selected: list[int]) -> None:
        """Brings the list in line with the arrangement."""
        pages = self.arrangement.pages
        self.list.blockSignals(True)
        while self.list.count() > len(pages):
            self.list.takeItem(self.list.count() - 1)
        while self.list.count() < len(pages):
            self.list.addItem(QListWidgetItem(str(self.list.count() + 1)))
        for i, ref in enumerate(pages):
            item = self.list.item(i)
            if item.data(Qt.ItemDataRole.UserRole) != ref:
                item.setData(Qt.ItemDataRole.UserRole, ref)
                item.setIcon(self._icon(ref) or QIcon(self._placeholder()))
        self._select(selected)
        self.list.blockSignals(False)
        if selected:
            self.list.scrollToItem(self.list.item(selected[0]))
        self._sync()
        self._timer.start()

    @staticmethod
    def _placeholder() -> QPixmap:
        pix = QPixmap(THUMB, THUMB)
        pix.fill(Qt.GlobalColor.transparent)
        return pix

    def _icon(self, ref: PageRef) -> QIcon | None:
        key = (ref.source, ref.page, ref.size)
        pix = self._thumbs.get(key)
        if pix is None:
            return None
        self._thumbs.move_to_end(key)
        return QIcon(pix.transformed(QTransform().rotate(ref.turn)) if ref.turn else pix)

    def _draw_next(self) -> None:
        """Renders one visible thumbnail per turn of the event loop, so the window stays responsive."""
        view = self.list.viewport().rect().adjusted(0, -THUMB, 0, THUMB)
        for i in range(self.list.count()):
            item = self.list.item(i)
            ref = item.data(Qt.ItemDataRole.UserRole)
            if (ref.source, ref.page, ref.size) in self._thumbs or not view.intersects(self.list.visualItemRect(item)):
                continue
            self._thumbs[ref.source, ref.page, ref.size] = self._render(ref)
            while len(self._thumbs) > CACHED:
                evicted, _ = self._thumbs.popitem(last=False)
                self._update_icons(evicted)  # they would keep its pixels in memory
            self._update_icons((ref.source, ref.page, ref.size))
            return
        self._timer.stop()

    def _update_icons(self, key: tuple) -> None:
        for i in range(self.list.count()):
            item = self.list.item(i)
            ref = item.data(Qt.ItemDataRole.UserRole)
            if (ref.source, ref.page, ref.size) == key:
                item.setIcon(self._icon(ref) or QIcon(self._placeholder()))

    def _render(self, ref: PageRef) -> QPixmap:
        ratio = self.devicePixelRatioF()
        w, h = ref.size if ref.source == BLANK else self.arrangement.sources[ref.source][ref.page].rect[2:]
        zoom = THUMB * ratio / max(w, h, 1)
        if ref.source == BLANK:
            pix = QPixmap(max(1, round(w * zoom)), max(1, round(h * zoom)))
            pix.fill(Qt.GlobalColor.white)
        else:
            p = self.arrangement.sources[ref.source][ref.page].get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
            pix = QPixmap.fromImage(QImage(p.samples, p.width, p.height, p.stride, QImage.Format.Format_RGB888))
        painter = QPainter(pix)
        painter.setPen(QColor(150, 150, 150))
        painter.drawRect(0, 0, pix.width() - 1, pix.height() - 1)
        painter.end()
        pix.setDevicePixelRatio(ratio)
        return pix

    # --- other files ---------------------------------------------------------------------

    def _dir(self) -> str:
        return self.settings.value("last_dir", str(Path.home()))

    def _remember(self, folder: Path) -> None:
        self.settings.setValue("last_dir", str(folder))

    def insert_dialog(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, tr("insert_pages"), self._dir(), tr("open_filter"))
        if paths:
            self._remember(Path(paths[0]).parent)
        at = self._after()
        for path in paths:
            at += self.insert_file(Path(path), at)

    def insert_file(self, path: Path, at: int) -> int:
        """Returns the number of pages inserted."""
        try:
            doc = open_source(path)
        except Exception as e:  # noqa: BLE001 - reported to the user
            QMessageBox.critical(self, tr("error_title"), tr("open_failed", error=f"{path.name}: {e}"))
            return 0
        pages = list(range(len(doc)))
        if len(doc) > 1:
            pages = self._ask_pages(path.name, len(doc))
            if not pages:
                return 0
        self._show(self.arrangement.insert_document(doc, pages, at))
        return len(pages)

    def _ask_pages(self, name: str, count: int) -> list[int]:
        spec = f"1-{count}"
        while True:
            spec, ok = QInputDialog.getText(self, tr("insert_pages").replace("&", "").rstrip("…"),
                                            tr("insert_range", name=name, count=count), text=spec)
            if not ok:
                return []
            try:
                return parse_pages(spec, count)
            except ValueError:
                QMessageBox.warning(self, tr("error_title"), tr("bad_range", count=count))

    def export_dialog(self) -> None:
        # Qt's own overwrite question has no way to say "add to it"
        path, _ = QFileDialog.getSaveFileName(self, tr("export_pages"), str(Path(self._dir()) / f"{self.stem}_pages.pdf"),
                                              tr("pdf_filter"), options=QFileDialog.Option.DontConfirmOverwrite)
        if not path:
            return
        path = Path(path if path.lower().endswith(".pdf") else path + ".pdf")
        if self._is_open([path]):
            return
        append = False
        if path.exists():
            box = QMessageBox(QMessageBox.Icon.Question, self.windowTitle(), tr("export_exists", name=path.name),
                              QMessageBox.StandardButton.Cancel, self)
            add = box.addButton(tr("export_append"), QMessageBox.ButtonRole.AcceptRole)
            replace = box.addButton(tr("export_replace"), QMessageBox.ButtonRole.DestructiveRole)
            box.exec()
            if box.clickedButton() not in (add, replace):
                return
            append = box.clickedButton() is add
        self._export([(self.rows(), path)], append)

    def export_each_dialog(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, tr("export_each"), self._dir())
        if not folder:
            return
        digits = len(str(self.list.count()))
        jobs = [([r], Path(folder) / f"{self.stem}_{r + 1:0{digits}d}.pdf") for r in self.rows()]
        if self._is_open([p for _, p in jobs]):
            return
        existing = [p.name for _, p in jobs if p.exists()]
        names = "\n".join(existing[:10]) + ("\n…" if len(existing) > 10 else "")
        if existing and QMessageBox.question(self, self.windowTitle(), tr("overwrite", names=names)) \
                != QMessageBox.StandardButton.Yes:
            return
        self._export(jobs)

    def _is_open(self, paths: list[Path]) -> bool:
        """Refuses the file open in the editor: the next save there would overwrite the export."""
        if not self.path or self.path.resolve() not in (p.resolve() for p in paths):
            return False
        QMessageBox.warning(self, self.windowTitle(), tr("export_open_file", name=self.path.name))
        return True

    def _export(self, jobs: list[tuple[list[int], Path]], append: bool = False) -> None:
        try:
            for rows, path in jobs:
                export(self.arrangement, [self.arrangement.pages[r] for r in rows], path, append)
        except Exception as e:  # noqa: BLE001 - reported to the user
            QMessageBox.critical(self, tr("error_title"), tr("save_failed", error=e))
            return
        self._remember(jobs[-1][1].parent)
        QMessageBox.information(self, self.windowTitle(), tr("exported", path=jobs[-1][1] if len(jobs) == 1
                                                             else jobs[-1][1].parent))

    def reject(self) -> None:
        if self.arrangement.changed and QMessageBox.question(self, self.windowTitle(), tr("discard_changes")) \
                != QMessageBox.StandardButton.Yes:
            return
        super().reject()
