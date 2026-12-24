"""The retouching tools: select, move, cut, copy, paste and erase any part of a page, as in an image editor."""
from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import QObject, QPointF, QRectF, QSettings, Qt, Signal
from PySide6.QtGui import QColor, QCursor, QPainter, QPainterPath, QPainterPathStroker, QPen, QPixmap, QTransform
from PySide6.QtWidgets import QGraphicsItem

import pymupdf

from ..retouch import Fragment, Region

TOOLS = ("select", "erase")
ACCENT = QColor(40, 110, 230)
CLICK = 4  # screen pixels; a shorter drag is a click
SIZES = (1.0, 100.0)  # pt, of the eraser
FINE = 10.0  # curves are cut into chords at this scale


def _shift(dx: float, dy: float) -> pymupdf.Matrix:
    return pymupdf.Matrix(1, 0, 0, 1, dx, dy)


def _path(region: Region) -> QPainterPath:
    path = QPainterPath()
    for ring in region.rings:
        path.moveTo(*ring[0])
        for p in ring[1:]:
            path.lineTo(*p)
        path.closeSubpath()
    return path


def _stroke(points: list[QPointF], size: float) -> QPainterPath:
    path = QPainterPath(points[0])
    if all(p == points[0] for p in points):
        dot = QPainterPath()
        dot.addEllipse(points[0], size / 2, size / 2)
        return dot
    for p in points[1:]:
        path.lineTo(p)
    pen = QPainterPathStroker()
    pen.setWidth(size)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    return pen.createStroke(path)


def _region(path: QPainterPath) -> Region:
    polygons = path.simplified().toSubpathPolygons(QTransform.fromScale(FINE, FINE))
    return Region([[(p.x() / FINE, p.y() / FINE) for p in polygon] for polygon in polygons])


@dataclass
class _Floating:
    """What was just moved or pasted: until something else happens, it moves without taking along
    what it was put on. It is the document's last undo step."""
    source: Region | None  # where it was; None when pasted
    fragment: Fragment | None  # what was pasted
    dx: float
    dy: float


class RetouchMode(QObject):
    changed = Signal()

    def __init__(self, view, tool: str):
        super().__init__(view)
        self.view, self.tool = view, tool
        self.settings = QSettings("pdfvac", "pdfedit")
        self.size = min(max(float(self.settings.value("eraser_size", 8.0)), SIZES[0]), SIZES[1])
        self.selection: tuple[int, Region] | None = None
        self._floating: _Floating | None = None
        self.overlays = [RetouchOverlay(self, page) for page in view.pages]

    def close(self) -> None:
        for overlay in self.overlays:
            self.view.scene().removeItem(overlay)
        self.overlays = []

    def set_tool(self, tool: str) -> None:
        self.tool = tool
        self.cancel_drag()
        self.select(None)

    def set_size(self, size: float) -> None:
        self.size = min(max(size, SIZES[0]), SIZES[1])
        self.settings.setValue("eraser_size", self.size)
        self._refresh()

    def select(self, pno: int | None, region: Region | None = None, floating: _Floating | None = None) -> None:
        self.selection = None if pno is None or region is None else (pno, region)
        self._floating = floating
        self._refresh()

    def _refresh(self) -> None:
        for overlay in self.overlays:
            overlay.update()
        self.changed.emit()

    def cancel_drag(self) -> bool:
        return any([overlay.cancel() for overlay in self.overlays])

    # --- operations ----------------------------------------------------------------------

    def _change(self, change, pno: int) -> bool:
        """Runs a document change that returns False when there was nothing to do."""
        result = []
        if not self.view._try(lambda: result.append(change())) or result[0] is False:
            return False
        self.view.refresh(pno)
        return True

    def erase(self, pno: int, region: Region) -> None:
        self._change(lambda: self.view.doc.erase_region(pno, region), pno)

    def select_mark(self, pno: int, pos: QPointF) -> None:
        self.select(pno, self.view.doc.mark_at(pno, pos.x(), pos.y()))

    def move(self, dx: float, dy: float) -> None:
        if not self.selection:
            return
        doc, (pno, region), floating = self.view.doc, self.selection, self._floating
        if floating is None:
            new = _Floating(region, None, dx, dy)
        else:
            new = _Floating(floating.source, floating.fragment, floating.dx + dx, floating.dy + dy)
            doc.undo()

        def put():
            if new.source is None:
                doc.place_fragment(pno, new.fragment, new.dx, new.dy)
                return True
            return doc.move_region(pno, new.source, new.dx, new.dy)

        if self._change(put, pno):
            self.select(pno, region * _shift(dx, dy), new)
        elif floating:
            doc.redo()

    def copy(self) -> None:
        if not self.selection:
            return
        doc, (pno, region), floating = self.view.doc, self.selection, self._floating
        if floating and floating.fragment:
            doc.clipboard = floating.fragment
        else:
            modified = doc.modified
            if floating:
                doc.undo()
            found: list[Fragment | None] = []
            self.view._try(lambda: found.append(doc.lift_region(pno, floating.source if floating else region)))
            if floating:
                doc.redo()
                doc.modified = modified
            if found and found[0]:
                doc.clipboard = found[0]
        self.changed.emit()

    def delete(self, keep: bool = False) -> None:
        """keep: on the clipboard, as cutting does."""
        if not self.selection:
            return
        doc, (pno, region), floating = self.view.doc, self.selection, self._floating
        if floating:
            doc.undo()
            if floating.source is None:
                if keep:
                    doc.clipboard = floating.fragment
                self.view.refresh(pno)
                return
            region = floating.source

        def remove() -> bool:
            fragment = doc.cut_region(pno, region)
            if fragment and keep:
                doc.clipboard = fragment
            return fragment is not None or not keep and doc.erase_region(pno, region)

        if not self._change(remove, pno) and floating:
            doc.redo()

    def cut(self) -> None:
        self.delete(keep=True)

    def paste(self) -> None:
        """Under the pointer or, when that is not on a page, in the middle of the view."""
        view, fragment = self.view, self.view.doc.clipboard
        if not fragment:
            return
        port = view.viewport()
        at = port.mapFromGlobal(QCursor.pos())
        spots = [view.mapToScene(p) for p in ([at] if port.underMouse() else []) + [port.rect().center()]]
        page, spot = next(((page, s) for s in spots for page in view.pages if page.sceneBoundingRect().contains(s)),
                          (view.pages[view.current_page()], spots[-1]))
        pos, box = page.mapFromScene(spot), fragment.region.box
        dx = min(max(pos.x(), 0.0), page._rect.right()) - (box.x0 + box.x1) / 2
        dy = min(max(pos.y(), 0.0), page._rect.bottom()) - (box.y0 + box.y1) / 2
        if self._change(lambda: view.doc.place_fragment(page.pno, fragment, dx, dy), page.pno):
            self.select(page.pno, fragment.region * _shift(dx, dy), _Floating(None, fragment, dx, dy))

    def key(self, event) -> bool:
        key = event.key()
        steps = {Qt.Key.Key_Left: (-1, 0), Qt.Key.Key_Right: (1, 0), Qt.Key.Key_Up: (0, -1), Qt.Key.Key_Down: (0, 1)}
        if key == Qt.Key.Key_Escape:
            if not self.cancel_drag():
                self.select(None)
        elif key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            if not self.cancel_drag():
                self.delete()
        elif key in steps and self.selection:
            if not self.cancel_drag():
                k = 10 if event.modifiers() & Qt.KeyboardModifier.ShiftModifier else 1
                self.move(steps[key][0] * k, steps[key][1] * k)
        elif event.text() in ("[", "]") and self.tool == "erase":
            self.set_size(self.size + (1 if event.text() == "]" else -1))
        else:
            return False
        return True


class RetouchOverlay(QGraphicsItem):
    """Takes the mouse over one page, in the coordinates of the page as displayed."""

    def __init__(self, mode: RetouchMode, page):
        super().__init__(page)
        self.mode, self.page, self.pno, self.rect = mode, page, page.pno, QRectF(page._rect)
        self.setZValue(20)
        self.setAcceptHoverEvents(True)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self._drag: str | None = None  # "band", "move" or "erase"
        self._points: list[QPointF] = []
        self._pixels: QPixmap | None = None
        self._pointer: QPointF | None = None

    @property
    def region(self) -> Region | None:
        s = self.mode.selection
        return s[1] if s and s[0] == self.pno else None

    def _band(self) -> QRectF:
        return QRectF(self._points[0], self._points[-1]).normalized() & self.rect

    def _offset(self) -> QPointF:
        return self._points[-1] - self._points[0] if self._drag == "move" else QPointF()

    def _grabbed(self, pos: QPointF) -> bool:
        if self.region is None:
            return False
        path = _path(self.region)
        rim = QPainterPathStroker()
        rim.setWidth(2 * CLICK / max(0.1, self.mode.view.zoom))
        return path.contains(pos) or rim.createStroke(path).contains(pos)

    # --- drawing -------------------------------------------------------------------------

    def boundingRect(self) -> QRectF:
        # what is dragged off the page, and the eraser at its edge, are still seen
        m = max(self.rect.width(), self.rect.height())
        return self.rect.adjusted(-m, -m, m, m)

    def shape(self) -> QPainterPath:
        path = QPainterPath()
        path.addRect(self.rect)
        return path

    def paint(self, painter: QPainter, option, widget=None) -> None:
        if self.region is not None:
            path, box = _path(self.region), self.region.box
            if self._drag == "move":
                painter.fillPath(path, Qt.GlobalColor.white)
                painter.translate(self._offset())
                if self._pixels:
                    painter.save()
                    painter.setClipPath(path, Qt.ClipOperation.IntersectClip)
                    painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Multiply)
                    painter.drawPixmap(QRectF(box.x0, box.y0, box.width, box.height), self._pixels,
                                       QRectF(self._pixels.rect()))
                    painter.restore()
            self._outline(painter, path)
            painter.translate(-self._offset())
        if self._drag == "band":
            path = QPainterPath()
            path.addRect(self._band())
            self._outline(painter, path)
        elif self._drag == "erase":
            path = _stroke(self._points, self.mode.size)
            path.setFillRule(Qt.FillRule.WindingFill)
            painter.fillPath(path, QColor(255, 255, 255, 215))
        if self.mode.tool == "erase" and self._pointer is not None:
            painter.setPen(QPen(ACCENT, 0))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(self._pointer, self.mode.size / 2, self.mode.size / 2)

    @staticmethod
    def _outline(painter: QPainter, path: QPainterPath) -> None:
        tint = QColor(ACCENT)
        tint.setAlpha(30)
        painter.fillPath(path, tint)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(ACCENT, 0, Qt.PenStyle.DashLine))
        painter.drawPath(path)

    # --- mouse ---------------------------------------------------------------------------

    def hoverMoveEvent(self, event):
        self._pointer = event.pos()
        movable = self.mode.tool == "select" and self._grabbed(event.pos())
        self.setCursor(Qt.CursorShape.SizeAllCursor if movable else Qt.CursorShape.CrossCursor)
        self.update()

    def hoverLeaveEvent(self, event):
        self._pointer = None
        self.update()

    def mousePressEvent(self, event):
        event.accept()
        if event.button() != Qt.MouseButton.LeftButton:
            return
        self._points = [event.pos()]
        if self.mode.tool == "erase":
            self._drag = "erase"
        elif self._grabbed(event.pos()):
            self._drag = "move"
            box = self.region.box
            self._pixels = self.page.crop(QRectF(box.x0, box.y0, box.width, box.height))
        else:
            self._drag = "band"
            self.mode.select(None)
        self.update()

    def mouseMoveEvent(self, event):
        if self._drag:
            self._points.append(event.pos())
            self._pointer = event.pos()
            self.update()

    def mouseReleaseEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton or not self._drag:
            return
        drag, points, band = self._drag, self._points, self._band()
        self.cancel()
        moved = points[-1] - points[0]
        click = moved.manhattanLength() * self.mode.view.zoom < CLICK
        if drag == "erase":
            self.mode.erase(self.pno, _region(_stroke(points, self.mode.size)))
        elif click:
            self.mode.select_mark(self.pno, points[0])
        elif drag == "move":
            self.mode.move(moved.x(), moved.y())
        elif band.width() > 0 and band.height() > 0:
            self.mode.select(self.pno, Region.rect(band.left(), band.top(), band.right(), band.bottom()))

    def cancel(self) -> bool:
        active = self._drag is not None
        self._drag, self._points, self._pixels = None, [], None
        self.update()
        return active
