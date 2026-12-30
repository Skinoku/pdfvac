"""Choosing what ClearScan processes: its dialog and the masks drawn over the pages."""
from __future__ import annotations

from PySide6.QtCore import QObject, QPointF, QRectF, QSettings, Qt, Signal
from PySide6.QtGui import QColor, QPainterPath, QPen
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QGraphicsItem, QGroupBox, QLabel, QLineEdit, QMenu,
                               QVBoxLayout, QWidget)

from ..areas import AreaSelection, Rect, convert, pdf_to_view
from .i18n import tr
from .pdfvac_tools import Choice

INCLUDED, EXCLUDED = QColor(30, 160, 70), QColor(215, 40, 40)
MIN_SIDE = 3.0  # pt; anything smaller is a click, not a mask


class ClearScanDialog(QDialog):
    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.settings = QSettings("pdfvac", "pdfedit")
        self.setWindowTitle(tr("clearscan"))
        root = QVBoxLayout(self)
        root.addWidget(QLabel(tr("clearscan_langs")))
        self.lang = QLineEdit(self.settings.value("ocr_lang", "ita+eng"))
        root.addWidget(self.lang)
        self.handwriting = self._remembered(root, "handwriting", ["image", "text"], "group_handwriting")
        self.fonts = self._remembered(root, "fonts", ["match", "recreate"], "group_font_source")
        group = QGroupBox(tr("group_scope"))
        root.addWidget(group)
        self.scope = Choice(self, QVBoxLayout(group), "scope", ["whole", "except", "only"])
        self.rest_group = QGroupBox(tr("group_rest"))
        root.addWidget(self.rest_group)
        self.rest = Choice(self, QVBoxLayout(self.rest_group), "rest", ["keep", "ocr"])
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.ok = buttons.button(QDialogButtonBox.StandardButton.Ok)
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText(tr("cancel"))
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)
        self.scope.buttonToggled.connect(lambda *_: self._sync())
        self.lang.textChanged.connect(lambda *_: self._sync())
        self._sync()

    def _remembered(self, root: QVBoxLayout, name: str, values: list[str], title: str) -> Choice:
        group = QGroupBox(tr(title))
        root.addWidget(group)
        choice = Choice(self, QVBoxLayout(group), name, values)
        stored = self.settings.value(name)
        if stored in choice.buttons_by_value:
            choice.select(stored)
        return choice

    def _sync(self) -> None:
        whole = self.scope.value() == "whole"
        self.rest_group.setEnabled(not whole)
        self.ok.setText(tr("start" if whole else "choose_areas"))
        self.ok.setEnabled(bool(self.lang.text().strip()))

    def accept(self) -> None:
        self.settings.setValue("ocr_lang", self.lang.text().strip())
        self.settings.setValue("handwriting", self.handwriting.value())
        self.settings.setValue("fonts", self.fonts.value())
        super().accept()


class AreaMode(QObject):
    """Selection mode: an overlay on every page, all editing one AreaSelection."""
    changed = Signal()

    def __init__(self, view, base: bool):
        super().__init__(view)
        self.view = view
        self.selection = AreaSelection(len(view.pages), base)
        self.selected: tuple[int, int] | None = None  # page, mask
        self.overlays = [AreaOverlay(self, page) for page in view.pages]

    def close(self) -> None:
        for overlay in self.overlays:
            self.view.scene().removeItem(overlay)
        self.overlays = []

    def select(self, pno: int | None, index: int = 0) -> None:
        self.selected = None if pno is None else (pno, index)
        self._refresh()

    def _refresh(self) -> None:
        for overlay in self.overlays:
            overlay.update()
        self.changed.emit()

    def delete(self, pno: int, index: int) -> None:
        self.selection.remove(pno, index)
        self.select(None)

    def invert(self, pno: int) -> None:
        self.selection.invert(pno)
        self._refresh()

    def undo(self) -> None:
        self._history(self.selection.undo)

    def redo(self) -> None:
        self._history(self.selection.redo)

    def _history(self, step) -> None:
        self.cancel_drag()
        step()
        self.select(None)

    def cancel_drag(self) -> bool:
        return any([overlay.cancel() for overlay in self.overlays])

    def key(self, key: int) -> bool:
        if key == Qt.Key.Key_Escape:
            self.cancel_drag()
            return True
        if key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            if self.selected and not self.cancel_drag():
                self.delete(*self.selected)
            return True
        return False


class AreaOverlay(QGraphicsItem):
    """The masks of one page, in the coordinates of the page as displayed."""
    HANDLE = 8.0
    CURSORS = {(0, 0): Qt.CursorShape.SizeFDiagCursor, (1, 1): Qt.CursorShape.SizeFDiagCursor,
               (0, 1): Qt.CursorShape.SizeBDiagCursor, (1, 0): Qt.CursorShape.SizeBDiagCursor,
               (0, .5): Qt.CursorShape.SizeHorCursor, (1, .5): Qt.CursorShape.SizeHorCursor,
               (.5, 0): Qt.CursorShape.SizeVerCursor, (.5, 1): Qt.CursorShape.SizeVerCursor}

    def __init__(self, mode: AreaMode, page):
        super().__init__(page)
        self.mode, self.pno, self.rect = mode, page.pno, QRectF(page._rect)
        self.to_view = pdf_to_view(mode.view.doc.doc[page.pno])
        self.setZValue(20)
        self.setAcceptHoverEvents(True)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self._drag: tuple[object, QPointF, QRectF] | None = None  # "draw", "move" or a handle; start; original
        self._live: QRectF | None = None

    @property
    def areas(self):
        return self.mode.selection.pages[self.pno]

    @property
    def selected(self) -> int | None:
        s = self.mode.selected
        return s[1] if s and s[0] == self.pno else None

    def _to_scene(self, mask: Rect) -> QRectF:
        x0, y0, x1, y1 = convert(mask, self.to_view)
        return QRectF(x0, y0, x1 - x0, y1 - y0)

    def _to_pdf(self, r: QRectF) -> Rect:
        return convert((r.left(), r.top(), r.right(), r.bottom()), ~self.to_view)

    def rects(self) -> list[QRectF]:
        """The masks as shown, including the one being changed."""
        out = [self._to_scene(m) for m in self.areas.masks]
        if self._drag and self._live is not None:
            if self._drag[0] == "draw":
                out.append(self._live)
            else:
                out[self.selected] = self._live
        return out

    # --- drawing -------------------------------------------------------------------------

    def boundingRect(self) -> QRectF:
        return self.rect

    def fills(self) -> list[tuple[QPainterPath, bool]]:
        """What to tint, with the state each part has."""
        rects = self.rects()
        masks = QPainterPath()
        masks.setFillRule(Qt.FillRule.WindingFill)  # overlapping masks are one area, not darker
        for r in rects:
            masks.addRect(r)
        state = self.areas.base
        if rects:
            x, y = rects[0].center().toTuple()
            state = type(self.areas)(self.areas.base, tuple(self._tuple(r) for r in rects)).included(x, y)
        out = [(masks, state)] if rects else []
        if self.mode.selection.inverted(self.pno):
            page = QPainterPath()
            page.addRect(self.rect)
            out.append((page.subtracted(masks), self.areas.base))
        return out

    @staticmethod
    def _tuple(r: QRectF) -> Rect:
        return r.left(), r.top(), r.right(), r.bottom()

    def paint(self, painter, option, widget=None):
        for path, state in self.fills():
            color = QColor(INCLUDED if state else EXCLUDED)
            color.setAlpha(70)
            painter.fillPath(path, color)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for r in self.rects():
            painter.setPen(QPen(EXCLUDED if self.areas.base else INCLUDED, 0))
            painter.drawRect(r)
        if self.selected is not None and self.selected < len(self.areas.masks):
            painter.setPen(QPen(Qt.GlobalColor.white, 0))
            painter.setBrush(EXCLUDED if self.areas.base else INCLUDED)
            for h in self._handles(self.rects()[self.selected]).values():
                painter.drawRect(h)

    def _handles(self, r: QRectF) -> dict[tuple[float, float], QRectF]:
        h = self.HANDLE / max(0.1, self.mode.view.zoom)
        return {(fx, fy): QRectF(r.left() + fx * r.width() - h / 2, r.top() + fy * r.height() - h / 2, h, h)
                for fx, fy in self.CURSORS}

    # --- mouse ---------------------------------------------------------------------------

    def _handle_at(self, pos: QPointF) -> tuple[float, float] | None:
        if self.selected is None:
            return None
        handles = self._handles(self._to_scene(self.areas.masks[self.selected]))
        return next((k for k, r in handles.items() if r.contains(pos)), None)

    def _mask_at(self, pos: QPointF) -> int | None:
        return next((i for i in reversed(range(len(self.areas.masks)))
                     if self._to_scene(self.areas.masks[i]).contains(pos)), None)

    def _clamp(self, p: QPointF) -> QPointF:
        return QPointF(min(max(p.x(), 0.0), self.rect.right()), min(max(p.y(), 0.0), self.rect.bottom()))

    def hoverMoveEvent(self, event):
        handle = self._handle_at(event.pos())
        self.setCursor(self.CURSORS[handle] if handle else Qt.CursorShape.SizeAllCursor
                       if self._mask_at(event.pos()) is not None else Qt.CursorShape.CrossCursor)

    def mousePressEvent(self, event):
        event.accept()
        if event.button() != Qt.MouseButton.LeftButton:
            return
        pos = self._clamp(event.pos())
        if (handle := self._handle_at(event.pos())) is not None:
            self._drag = (handle, pos, self._to_scene(self.areas.masks[self.selected]))
        elif (index := self._mask_at(pos)) is not None:
            self.mode.select(self.pno, index)
            self._drag = ("move", pos, self._to_scene(self.areas.masks[index]))
        else:
            self.mode.select(None)
            self._drag = ("draw", pos, QRectF(pos, pos))

    def mouseMoveEvent(self, event):
        if not self._drag:
            return
        kind, start, orig = self._drag
        if kind == "draw":
            self._live = QRectF(start, self._clamp(event.pos())).normalized()
        elif kind == "move":
            d = event.pos() - start
            self._live = orig.translated(min(max(d.x(), -orig.left()), self.rect.right() - orig.right()),
                                         min(max(d.y(), -orig.top()), self.rect.bottom() - orig.bottom()))
        else:
            pos, r = self._clamp(event.pos()), QRectF(orig)
            if kind[0] == 0:
                r.setLeft(min(pos.x(), r.right() - MIN_SIDE))
            elif kind[0] == 1:
                r.setRight(max(pos.x(), r.left() + MIN_SIDE))
            if kind[1] == 0:
                r.setTop(min(pos.y(), r.bottom() - MIN_SIDE))
            elif kind[1] == 1:
                r.setBottom(max(pos.y(), r.top() + MIN_SIDE))
            self._live = r
        self.update()

    def mouseReleaseEvent(self, event):
        drag, live = self._drag, self._live
        self._drag = self._live = None
        if drag and live is not None:
            if drag[0] != "draw":
                self.mode.selection.change(self.pno, self.selected, self._to_pdf(live))
                self.mode.select(self.pno, self.selected)
            elif min(live.width(), live.height()) >= MIN_SIDE:
                self.mode.selection.add(self.pno, self._to_pdf(live))
                self.mode.select(self.pno, len(self.areas.masks) - 1)
        self.update()

    def cancel(self) -> bool:
        active = self._drag is not None
        self._drag = self._live = None
        self.update()
        return active

    def menu(self, pos: QPointF) -> QMenu:
        menu = QMenu()
        index = self._mask_at(pos)
        if index is not None:
            self.mode.select(self.pno, index)
            menu.addAction(tr("delete"), lambda: self.mode.delete(self.pno, index))
        else:
            menu.addAction(tr("invert_page"), lambda: self.mode.invert(self.pno))
        return menu

    def contextMenuEvent(self, event):
        self.cancel()
        self.menu(event.pos()).exec(event.screenPos())
