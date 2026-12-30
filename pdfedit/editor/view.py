"""Page view: rendered pages with editable text blocks and images on top."""
from __future__ import annotations

import contextlib
import re
from dataclasses import replace

import pymupdf
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (QBrush, QColor, QCursor, QFont, QFontDatabase, QGuiApplication, QIcon, QImage, QKeySequence,
                           QPainter, QPainterPath, QPen, QPixmap, QTextBlockFormat, QTextCharFormat, QTextCursor, QTextDocument, QTextFormat,
                           QTransform)
from PySide6.QtWidgets import (QGraphicsItem, QGraphicsRectItem, QGraphicsScene, QGraphicsTextItem,
                               QGraphicsView, QMenu, QStyle, QStyleOptionGraphicsItem)

from .areas import AreaMode
from .document import CopiedBox, EditableDocument, ImageRef, TextBlock, upright_transform
from .i18n import tr
from .retouch import TOOLS, RetouchMode
from .typeset import BREAK, Frame, Para, Span, break_text, flatten

S = 20.0  # the editor lays text out at 1/S pt, so fractional sizes and wrapping stay exact
PAGE_GAP = 16.0
MAX_PIXELS = 50_000_000  # of rendered pages kept in memory, 4 bytes each
HOVER = QColor(40, 110, 230)
ALIGN = {"left": Qt.AlignmentFlag.AlignLeft, "center": Qt.AlignmentFlag.AlignHCenter,
         "right": Qt.AlignmentFlag.AlignRight, "justify": Qt.AlignmentFlag.AlignJustify}
ORIGINAL_BREAK = QTextFormat.Property.UserProperty  # on BREAK characters that came from the PDF


def _qcolor(rgb) -> QColor:
    return QColor(*rgb)


def char_format(span: Span) -> QTextCharFormat:
    f = QFont(span.face.family)
    f.setPixelSize(max(1, round(span.size * S)))
    f.setBold(span.face.bold)
    f.setItalic(span.face.italic)
    if span.stretch != 1:
        f.setStretch(round(span.stretch * 100))
    if span.word_spacing:
        f.setWordSpacing(span.word_spacing * S)
    f.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
    f.setKerning(True)
    fmt = QTextCharFormat()
    fmt.setFont(f)
    fmt.setForeground(_qcolor(span.color))
    return fmt


def build_document(paras: list[Para], frame: Frame) -> QTextDocument:
    doc = QTextDocument()
    doc.setDocumentMargin(0)
    doc.setUseDesignMetrics(True)
    doc.setTextWidth(frame.width * S)
    cur = QTextCursor(doc)
    for i, para in enumerate(paras):
        size = max((s.size for s in para.spans), default=11.0)
        bf = QTextBlockFormat()
        bf.setAlignment(ALIGN.get(para.align, Qt.AlignmentFlag.AlignLeft))
        bf.setLineHeight(frame.leading * size * S, QTextBlockFormat.LineHeightTypes.FixedHeight.value)
        bf.setTextIndent(para.indent * S)
        if i:
            bf.setTopMargin(para.gap * S)
            cur.insertBlock(bf)
        else:
            cur.setBlockFormat(bf)
        for span in para.spans:
            if span.text:
                fmt = char_format(span)
                brk = QTextCharFormat(fmt)
                brk.setProperty(ORIGINAL_BREAK, True)
                for part in re.split(f"({BREAK})", span.text):
                    if part:
                        cur.insertText(part, brk if part == BREAK else fmt)
            else:  # empty paragraph: the style typing will use
                cur.setBlockCharFormat(char_format(span))
                cur.setCharFormat(char_format(span))
    doc.setModified(False)
    doc.clearUndoRedoStacks()
    return doc


def _marks(block) -> list[int]:
    out = []
    it = block.begin()
    while not it.atEnd():
        frag = it.fragment()
        if frag.charFormat().hasProperty(ORIGINAL_BREAK):
            out += [frag.position() + i for i, ch in enumerate(frag.text()) if ch == BREAK]
        it += 1
    return out


def has_breaks(doc: QTextDocument, first: int, last: int) -> bool:
    return any(_marks(doc.findBlockByNumber(n)) for n in range(first, min(last, doc.blockCount() - 1) + 1))


def release_breaks(doc: QTextDocument, first: int, last: int) -> None:
    """Lets paragraphs first..last reflow: their lines' PDF breaks and fitted word spacing go."""
    cur = QTextCursor(doc)
    started = False
    for n in range(first, min(last, doc.blockCount() - 1) + 1):
        block = doc.findBlockByNumber(n)
        marks = _marks(block)
        if not marks:
            continue
        if not started:
            cur.beginEditBlock()
            started = True
        text, start = block.text(), block.position()
        for pos in reversed(marks):
            i = pos - start
            cur.setPosition(pos)
            cur.setPosition(pos + 1, QTextCursor.MoveMode.KeepAnchor)
            fmt = cur.charFormat()
            fmt.clearProperty(ORIGINAL_BREAK)
            cur.insertText(break_text(text[i - 1:i], text[i + 1:i + 2]), fmt)
        block = doc.findBlockByNumber(n)
        cur.setPosition(block.position())
        cur.setPosition(block.position() + block.length() - 1, QTextCursor.MoveMode.KeepAnchor)
        plain = QTextCharFormat()
        plain.setFontWordSpacing(0)
        cur.mergeCharFormat(plain)
    if started:
        cur.endEditBlock()


def first_baseline_offset(doc: QTextDocument) -> float:
    """Distance from the document top to the first baseline, in pt."""
    doc.size()  # forces layout
    block = doc.firstBlock()
    layout = block.layout()
    if layout is None or layout.lineCount() == 0:
        return 0.0
    line = layout.lineAt(0)
    return (layout.position().y() + line.y() + line.ascent()) / S


def read_document(doc: QTextDocument, catalog, fallback) -> list[Para]:
    paras = []
    block = doc.begin()
    while block.isValid():
        al = block.blockFormat().alignment()
        align = next((k for k, v in ALIGN.items() if al & v == v and v != Qt.AlignmentFlag.AlignLeft), "left")
        spans = []
        it = block.begin()
        while not it.atEnd():
            frag = it.fragment()
            if frag.isValid():
                fmt = frag.charFormat()
                f = fmt.font()
                family = f.family() if f.family() in catalog.families else fallback.family
                face = catalog.face(family, f.bold(), f.italic())
                size = round((f.pixelSize() if f.pixelSize() > 0 else f.pointSizeF() * S) / S, 2)
                c = fmt.foreground().color()
                stretch = f.stretch() / 100 if f.stretch() > 0 else 1.0
                spans.append(Span(frag.text(), face, size, (c.red(), c.green(), c.blue()), stretch,
                                  f.wordSpacing() / S))
            it += 1
        fmt = block.blockFormat()
        paras.append(Para(spans, align, fmt.textIndent() / S, fmt.topMargin() / S))
        block = block.next()
    return paras


class PageItem(QGraphicsItem):
    def __init__(self, view: PageView, pno: int):
        super().__init__()
        self.view, self.pno = view, pno
        page = view.doc.doc[pno]
        self._rect = QRectF(0, 0, page.rect.width, page.rect.height)
        m = upright_transform(page)
        # children live in unrotated page space, as the backend reports text and images
        self.layer = QGraphicsRectItem(self)
        self.layer.setPen(Qt.PenStyle.NoPen)
        self.layer.setTransform(QTransform(m.a, m.b, m.c, m.d, m.e, m.f))
        self._pix: QPixmap | None = None
        self._pix_zoom = 0.0
        self.hidden: TextBlock | None = None
        self._overlays_built = False

    def boundingRect(self) -> QRectF:
        return self._rect.adjusted(-2, -2, 4, 4)

    def invalidate(self, hidden: TextBlock | None = None) -> None:
        self.hidden = hidden
        self._pix = None
        self.update()

    def rebuild_overlays(self) -> None:
        for child in self.overlays():
            self.view.scene().removeItem(child)
        self._overlays_built = False
        self.update()

    def overlays(self) -> list[BlockOverlay | ImageOverlay]:
        return [c for parent in (self.layer, self) for c in parent.childItems()
                if isinstance(c, (BlockOverlay, ImageOverlay))]

    def space(self, frame: Frame) -> QGraphicsItem:
        """The item whose coordinates the frame is in."""
        return self if frame.upright else self.layer

    def pixels(self) -> int:
        return self._pix.width() * self._pix.height() if self._pix else 0

    def drop_pixels(self) -> None:
        self._pix = None

    def _build_overlays(self) -> None:
        if self._overlays_built or not self.scene() or self.view.retouch:
            return
        self._overlays_built = True
        for img in self.view.doc.images(self.pno):
            ImageOverlay(self, img)
        for block in self.view.doc.blocks(self.pno):
            BlockOverlay(self, block)

    def paint(self, painter: QPainter, option: QStyleOptionGraphicsItem, widget=None) -> None:
        painter.fillRect(self._rect.adjusted(1, 1, 3, 3), QColor(0, 0, 0, 40))
        painter.fillRect(self._rect, Qt.GlobalColor.white)
        lod = option.levelOfDetailFromTransform(painter.worldTransform())
        zoom = min(8.0, lod * painter.device().devicePixelRatioF())
        if self._pix is None or abs(self._pix_zoom / zoom - 1) > 0.15:
            pix = self.view.doc.render(self.pno, zoom, self.hidden)
            img = QImage(pix.samples, pix.width, pix.height, pix.stride, QImage.Format.Format_RGB888).copy()
            self._pix, self._pix_zoom = QPixmap.fromImage(img), zoom
            self.view.rendered(self)
        painter.drawPixmap(self._rect, self._pix, QRectF(self._pix.rect()))
        if not self._overlays_built and not self.view.retouch:
            QTimer.singleShot(0, self._build_overlays)

    def crop(self, rect: QRectF) -> QPixmap | None:
        """The rendered pixels under a page-space rectangle."""
        if self._pix is None:
            return None
        k = self._pix_zoom
        return self._pix.copy(round(rect.x() * k), round(rect.y() * k), round(rect.width() * k), round(rect.height() * k))


def _rect(r: pymupdf.Rect) -> QRectF:
    return QRectF(r.x0, r.y0, r.width, r.height)


class BlockOverlay(QGraphicsRectItem):
    def __init__(self, page: PageItem, block: TextBlock):
        super().__init__(_rect(block.rect).adjusted(-1.5, -1.5, 1.5, 1.5), page.space(block.frame))
        self.page, self.block = page, block
        self.setPen(Qt.PenStyle.NoPen)
        self.setAcceptHoverEvents(True)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsFocusable)
        self.setCursor(Qt.CursorShape.IBeamCursor)
        self.setZValue(1)

    def _outline(self, hovered: bool) -> None:
        if self.isSelected():
            self.setPen(QPen(HOVER, 0))
        else:
            self.setPen(QPen(HOVER, 0, Qt.PenStyle.DashLine) if hovered else Qt.PenStyle.NoPen)

    def itemChange(self, change, value):
        if change == QGraphicsItem.GraphicsItemChange.ItemSelectedHasChanged:
            self._outline(False)
        return super().itemChange(change, value)

    def paint(self, painter, option, widget=None):
        option.state &= ~QStyle.StateFlag.State_Selected  # the outline is ours
        super().paint(painter, option, widget)

    def hoverEnterEvent(self, event):
        self._outline(True)

    def hoverLeaveEvent(self, event):
        self._outline(False)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            self.page.view.delete()
        elif event.key() == Qt.Key.Key_Escape:
            self.setSelected(False)
        else:
            super().keyPressEvent(event)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.page.view.tool == "edit":
            self.page.view.begin_edit(self.page, self.block, event.pos())
            event.accept()
        else:
            event.ignore()


class ImageOverlay(QGraphicsRectItem):
    HANDLE = 7.0
    PAGE_SIZED = 0.8  # share of the page an image covers to need selecting before it can be dragged

    def __init__(self, page: PageItem, img: ImageRef):
        super().__init__(_rect(img.rect), page.layer)
        self.page, self.img = page, img
        self.setPen(Qt.PenStyle.NoPen)
        self.setAcceptHoverEvents(True)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsFocusable)
        page_rect = page.layer.mapRectFromParent(page._rect)
        shown = self.rect() & page_rect
        self.page_sized = shown.width() * shown.height() >= self.PAGE_SIZED * page_rect.width() * page_rect.height()
        self._update_cursor(QPointF())
        self._drag: tuple[str, QPointF, QRectF] | None = None
        self._pixels: QPixmap | None = None
        self._hole: QGraphicsRectItem | None = None

    def itemChange(self, change, value):
        if change == QGraphicsItem.GraphicsItemChange.ItemSelectedHasChanged:
            # above the text blocks, which would take its clicks; a page-sized one would take all of theirs
            self.setZValue(2 if value and not self.page_sized else 0)
        return super().itemChange(change, value)

    def _handle(self) -> QRectF:
        r = self.rect()
        h = self.HANDLE / max(0.1, self.page.view.zoom)
        return QRectF(r.right() - h, r.bottom() - h, h, h)

    def _update_cursor(self, pos: QPointF) -> None:
        if self.isSelected() and self._handle().contains(pos):
            self.setCursor(Qt.CursorShape.SizeFDiagCursor)
        elif self.page_sized and not self.isSelected():
            self.setCursor(Qt.CursorShape.ArrowCursor)
        else:
            self.setCursor(Qt.CursorShape.SizeAllCursor)

    def hoverMoveEvent(self, event):
        self._update_cursor(event.pos())

    def hoverEnterEvent(self, event):
        self.update()

    def hoverLeaveEvent(self, event):
        self.update()

    def paint(self, painter, option, widget=None):
        if self._drag and self._pixels:
            painter.drawPixmap(self.rect(), self._pixels, QRectF(self._pixels.rect()))
        if self.isSelected() or option.state & QStyle.StateFlag.State_MouseOver:
            pen = QPen(HOVER, 0)
            if not self.isSelected():
                pen.setStyle(Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(self.rect())
            if self.isSelected():
                painter.fillRect(self._handle(), HOVER)

    def mousePressEvent(self, event):
        view = self.page.view
        if view.tool != "edit" or event.button() != Qt.MouseButton.LeftButton:
            event.ignore()
            return
        draggable = self.isSelected() or not self.page_sized
        if not view.commit_edit():
            return
        self.scene().clearSelection()
        self.setSelected(True)
        self.setFocus()
        self._update_cursor(event.pos())
        event.accept()
        if not draggable:
            return
        mode = "resize" if self._handle().contains(event.pos()) else "move"
        self._drag = (mode, event.pos(), QRectF(self.rect()))
        self._pixels = self.page.crop(self.rect())
        self._hole = QGraphicsRectItem(self.rect(), self.page.layer)
        self._hole.setBrush(QBrush(Qt.GlobalColor.white))
        self._hole.setPen(Qt.PenStyle.NoPen)
        self._hole.setZValue(self.zValue() - 0.5)

    def mouseMoveEvent(self, event):
        if not self._drag:
            return
        mode, start, orig = self._drag
        d = event.pos() - start
        if mode == "move":
            self.setRect(orig.translated(d))
        else:
            w = max(4.0, orig.width() + d.x())
            h = max(4.0, orig.height() + d.y())
            if not event.modifiers() & Qt.KeyboardModifier.ShiftModifier:  # keep proportions
                k = max(w / orig.width(), h / orig.height())
                w, h = orig.width() * k, orig.height() * k
            self.setRect(QRectF(orig.topLeft(), orig.topLeft() + QPointF(w, h)))

    def mouseReleaseEvent(self, event):
        if not self._drag:
            return
        _, _, orig = self._drag
        self._drag = None
        if self._hole:
            self.scene().removeItem(self._hole)
            self._hole = None
        r = self.rect()
        if (r.topLeft() - orig.topLeft()).manhattanLength() > 0.2 or abs(r.width() - orig.width()) > 0.2 \
                or abs(r.height() - orig.height()) > 0.2:
            view, page = self.page.view, self.page
            index = view.doc.images(page.pno).index(self.img)
            view.apply(lambda: view.doc.move_image(
                self.img, pymupdf.Rect(r.left(), r.top(), r.right(), r.bottom())), page.pno)
            view.select_image(page, index)
        else:
            self.update()

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            self.page.view.apply(lambda: self.page.view.doc.delete_image(self.img), self.page.pno)
        else:
            super().keyPressEvent(event)


class TextItem(QGraphicsTextItem):
    def __init__(self, frame: TextFrame):
        super().__init__(frame)
        self.frame = frame
        self.setScale(1 / S)
        self.setTextInteractionFlags(Qt.TextInteractionFlag.TextEditorInteraction)
        self.setCursor(Qt.CursorShape.IBeamCursor)

    def paint(self, painter, option, widget=None):
        option.state &= ~(QStyle.StateFlag.State_HasFocus | QStyle.StateFlag.State_Selected)  # the frame is ours
        super().paint(painter, option, widget)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            self.frame.view.commit_edit()
            return
        if event.matches(QKeySequence.StandardKey.Copy) and not self.textCursor().hasSelection():
            self.frame.view.copy()
            return
        if event.matches(QKeySequence.StandardKey.Undo) or event.matches(QKeySequence.StandardKey.Redo):
            with self.frame.history():
                super().keyPressEvent(event)
        else:
            with self.frame.one_step():
                super().keyPressEvent(event)
                if event.matches(QKeySequence.StandardKey.InsertParagraphSeparator):
                    self._close_gap()
        self.frame.view._emit_format()

    def _close_gap(self) -> None:
        """Qt gives a new paragraph the space above the one it was split from."""
        cur = self.textCursor()
        if cur.blockFormat().topMargin():
            bf = QTextBlockFormat()
            bf.setTopMargin(0)
            cur.joinPreviousEditBlock()
            cur.mergeBlockFormat(bf)
            cur.endEditBlock()

    def mouseReleaseEvent(self, event):
        super().mouseReleaseEvent(event)
        self.frame.view._emit_format()


class TextFrame(QGraphicsRectItem):
    """The block being edited: a movable border, a width handle and the text inside."""
    PAD = 3.0
    HANDLE = 6.0

    def __init__(self, view: PageView, page: PageItem, block: TextBlock | None, paras: list[Para], frame: Frame):
        super().__init__(page.space(frame))
        self.view, self.page, self.block, self.frame, self.paras0 = view, page, block, frame, paras
        self.setZValue(10)
        pen = QPen(HOVER, 0)
        self.setPen(pen)
        self.setAcceptHoverEvents(True)
        self.text = TextItem(self)
        self.text.setDocument(build_document(paras, frame))
        self.text.document().setTextWidth(frame.width * S)
        self.offset = first_baseline_offset(self.text.document())
        self.origin = QPointF(frame.x0, frame.first_baseline - self.offset)
        self.width = frame.width
        self.setPos(self.origin)
        self.moved = False
        self._drag: tuple[str, QPointF, QPointF, float] | None = None
        self._pending: list[tuple[int, int]] = []
        self._quiet = False
        self.text.document().contentsChanged.connect(self._fit)
        self.text.document().contentsChange.connect(self._changed_at)
        self._fit()

    def _changed_at(self, pos: int, removed: int, added: int) -> None:
        if self._quiet:
            return
        doc = self.text.document()
        end = doc.findBlock(pos + added)
        last = end.blockNumber() if end.isValid() else doc.blockCount() - 1
        self._pending.append((doc.findBlock(pos).blockNumber(), last))
        # one_step() releases right after the edit; this catches the other ways in (paste, input methods)
        QTimer.singleShot(0, self.release_pending)

    def release_pending(self, everything: bool = False) -> None:
        doc = self.text.document()
        ranges, self._pending = self._pending, []
        if everything:
            ranges = [(0, doc.blockCount() - 1)]
        with self.history():
            for first, last in ranges:
                release_breaks(doc, first, min(last, doc.blockCount() - 1))

    @contextlib.contextmanager
    def one_step(self):
        """An edit and the reflow it causes, undone together."""
        doc = self.text.document()
        cur = self.text.textCursor()
        first = doc.findBlock(cur.selectionStart()).blockNumber()
        last = doc.findBlock(cur.selectionEnd()).blockNumber()
        if not has_breaks(doc, first, last):
            yield  # nothing left to release: Qt merges consecutive typing into one undo step
            return
        steps = doc.availableUndoSteps()
        cur.beginEditBlock()  # contentsChange waits for the end of the block, so look for changes here
        try:
            yield
            if doc.availableUndoSteps() != steps:
                now = doc.findBlock(self.text.textCursor().position()).blockNumber()
                with self.history():
                    release_breaks(doc, min(first, now), max(last, now))
        finally:
            cur.endEditBlock()

    @contextlib.contextmanager
    def history(self):
        """Changes that must not release line breaks: undo/redo, and the release itself."""
        quiet, self._quiet = self._quiet, True
        try:
            yield
        finally:
            self._quiet = quiet

    def _fit(self) -> None:
        h = max(self.text.document().size().height() / S, 4.0)
        self.setRect(QRectF(-self.PAD, -self.PAD, self.width + 2 * self.PAD, h + 2 * self.PAD))

    def _width_handle(self) -> QRectF:
        r = self.rect()
        h = self.HANDLE / max(0.1, self.view.zoom)
        return QRectF(r.right() - min(h / 2, self.PAD), r.center().y() - h, h, 2 * h)  # clear of the text, which is on top

    def boundingRect(self) -> QRectF:
        return self.rect().adjusted(-2, -2, 2, 2).united(self._width_handle())

    def shape(self) -> QPainterPath:
        # only the border and the handle belong to the frame: clicks inside go to the text
        path = QPainterPath()
        path.addRect(self.rect().adjusted(-2, -2, 2, 2))
        inner = QPainterPath()
        inner.addRect(self.rect().adjusted(self.PAD - 0.5, self.PAD - 0.5, -self.PAD + 0.5, -self.PAD + 0.5))
        handle = QPainterPath()
        handle.addRect(self._width_handle())
        return path.subtracted(inner).united(handle)  # addRect would punch a hole where the two overlap

    def paint(self, painter, option, widget=None):
        super().paint(painter, option, widget)
        painter.fillRect(self._width_handle(), HOVER)

    def hoverMoveEvent(self, event):
        on_handle = self._width_handle().contains(event.pos())
        self.setCursor(Qt.CursorShape.SizeHorCursor if on_handle else Qt.CursorShape.SizeAllCursor)

    def mousePressEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton:
            event.ignore()
            return
        mode = "width" if self._width_handle().contains(event.pos()) else "move"
        self._drag = (mode, event.scenePos(), QPointF(self.pos()), self.width)
        event.accept()

    def mouseMoveEvent(self, event):
        if not self._drag:
            return
        mode, start, pos, width = self._drag
        d = self.mapFromScene(event.scenePos()) - self.mapFromScene(start)
        if mode == "move":
            self.setPos(pos + (self.parentItem().mapFromScene(event.scenePos())
                               - self.parentItem().mapFromScene(start)))
        else:
            self.width = max(10.0, width + d.x())
            self.release_pending(everything=True)
            self.text.document().setTextWidth(self.width * S)
            self._fit()
        self.moved = True

    def mouseReleaseEvent(self, event):
        self._drag = None

    def put_back(self) -> None:
        """Undoes moving and resizing."""
        self.setPos(self.origin)
        self.width = self.frame.width
        self.text.document().setTextWidth(self.width * S)
        self._fit()
        self.moved = False

    def result(self) -> tuple[list[Para], Frame]:
        if self._pending:
            self.release_pending()
        fallback = next((s.face for p in self.paras0 for s in p.spans), None) or self.view._default_style(self.page.pno)[0]
        paras = read_document(self.text.document(), self.view.doc.catalog, fallback)
        f = self.frame
        frame = Frame(x0=self.pos().x(), width=self.width,
                      first_baseline=self.pos().y() + first_baseline_offset(self.text.document()),
                      leading=f.leading, upright=f.upright)
        return paras, frame

    @property
    def changed(self) -> bool:
        return self.moved or self.text.document().isUndoAvailable()  # Qt stays "modified" after undoing it all


class PageView(QGraphicsView):
    pageChanged = Signal(int, int)
    zoomChanged = Signal(float)
    editingChanged = Signal(bool)
    formatChanged = Signal(QTextCharFormat, str)
    documentChanged = Signal()
    toolChanged = Signal(str)
    selectionChanged = Signal()
    failed = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.setBackgroundBrush(QColor(0x52, 0x56, 0x5c))
        self.setRenderHints(QPainter.RenderHint.SmoothPixmapTransform | QPainter.RenderHint.Antialiasing
                            | QPainter.RenderHint.TextAntialiasing)
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.SmartViewportUpdate)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.doc: EditableDocument | None = None
        self.pages: list[PageItem] = []
        self._rendered: list[PageItem] = []  # least recently drawn first
        self.zoom = 1.0
        self.tool = "edit"
        self.editor: TextFrame | None = None
        self.areas: AreaMode | None = None
        self.retouch: RetouchMode | None = None
        self.verticalScrollBar().valueChanged.connect(self._report_page)
        self.scene().selectionChanged.connect(self.selectionChanged)

    # --- document ------------------------------------------------------------------------

    def set_document(self, doc: EditableDocument) -> None:
        self.editor = None
        self.end_areas()
        if self.retouch:
            self.tool_requested("edit")
        self.scene().clear()
        self.doc = doc
        for face in doc.recreated:
            QFontDatabase.addApplicationFont(face.path)
        self.pages, self._rendered = [], []
        y = PAGE_GAP
        width = max(doc.page_rect(i).width for i in range(doc.page_count))
        for pno in range(doc.page_count):
            item = PageItem(self, pno)
            item.setPos((width - item._rect.width()) / 2, y)
            self.scene().addItem(item)
            self.pages.append(item)
            y += item._rect.height() + PAGE_GAP
        self.scene().setSceneRect(QRectF(-PAGE_GAP, 0, width + 2 * PAGE_GAP, y))
        self.fit_width()
        self.verticalScrollBar().setValue(0)
        self._report_page()

    def rendered(self, page: PageItem) -> None:
        """Keeps the pixels of the last pages drawn, up to a limit, and of those on screen."""
        self._rendered = [p for p in self._rendered if p is not page and p.pixels()] + [page]
        shown = self.mapToScene(self.viewport().rect()).boundingRect()
        total = sum(p.pixels() for p in self._rendered)
        for p in self._rendered[:-1]:
            if total <= MAX_PIXELS:
                break
            if not p.sceneBoundingRect().intersects(shown):
                total -= p.pixels()
                p.drop_pixels()

    def refresh(self, pno: int | None = None) -> None:
        targets = self.pages if pno is None else [self.pages[pno]]
        for p in targets:
            p.invalidate()
            p.rebuild_overlays()
        if self.retouch:
            self.retouch.select(None)
        self.documentChanged.emit()

    def apply(self, change, pno: int) -> None:
        """Runs a backend change and refreshes the page, reporting failures instead of crashing."""
        self._try(change)
        self.refresh(pno)

    def _try(self, change) -> bool:
        try:
            change()
        except Exception as e:  # noqa: BLE001 - shown to the user, document state is restored
            self.failed.emit(str(e))
            return False
        return True

    # --- zoom ----------------------------------------------------------------------------

    def set_zoom(self, zoom: float) -> None:
        zoom = min(8.0, max(0.1, zoom))
        if self.editor:
            self.editor.prepareGeometryChange()  # its handle keeps the same size on screen
        self.setTransform(QTransform.fromScale(zoom, zoom))
        self.zoom = zoom
        self.zoomChanged.emit(zoom)

    def fit_width(self) -> None:
        if self.pages:
            avail = self.viewport().width() - 2 * PAGE_GAP
            self.set_zoom(avail / self.scene().sceneRect().width() if avail > 0 else 1.0)

    def wheelEvent(self, event):
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.set_zoom(self.zoom * (1.15 if event.angleDelta().y() > 0 else 1 / 1.15))
        else:
            super().wheelEvent(event)

    def _report_page(self) -> None:
        if self.pages:
            self.pageChanged.emit(self.current_page(), len(self.pages))

    def current_page(self) -> int:
        center = self.mapToScene(self.viewport().rect().center())
        return min(range(len(self.pages)), key=lambda i: abs(self.pages[i].sceneBoundingRect().center().y()
                                                              - center.y()))

    # --- images --------------------------------------------------------------------------

    def add_image(self, path: str) -> None:
        if not self.commit_edit():
            return
        self.tool_requested("edit")
        page = self.pages[self.current_page()]
        c = page.layer.mapFromScene(self.mapToScene(self.viewport().rect().center()))
        before = len(self.doc.images(page.pno))
        self.apply(lambda: self.doc.add_image(page.pno, path, pymupdf.Point(c.x(), c.y())), page.pno)
        if len(self.doc.images(page.pno)) > before:
            self.select_image(page, -1)

    def select_image(self, page: PageItem, index: int) -> None:
        page._build_overlays()
        img = self.doc.images(page.pno)[index]
        self.scene().clearSelection()
        overlay = next(c for c in page.layer.childItems() if isinstance(c, ImageOverlay) and c.img is img)
        overlay.setSelected(True)
        overlay.setFocus()
        self.setFocus()

    # --- text editing --------------------------------------------------------------------

    def begin_edit(self, page: PageItem, block: TextBlock, pos: QPointF) -> None:
        if not self.commit_edit():
            return
        block = next((b for b in self.doc.blocks(page.pno) if b.rect == block.rect), block)
        page.invalidate(hidden=block)
        for child in page.overlays():
            if isinstance(child, BlockOverlay) and child.block.rect == block.rect:
                child.hide()
        self._open_editor(page, block, block.paras, block.frame, pos)

    def begin_new_text(self, page: PageItem, pos: QPointF) -> None:
        """pos: on the page as displayed."""
        if not self.commit_edit():
            return
        face, size, color = self._default_style(page.pno)
        right = self.doc.page_rect(page.pno).width - 36
        frame = Frame(x0=pos.x(), width=max(60.0, min(240.0, right - pos.x())), first_baseline=pos.y() + size,
                      upright=bool(self.doc.doc[page.pno].rotation))
        self._open_editor(page, None, [Para([Span("", face, size, color)])], frame, None)

    def _default_style(self, pno: int):
        spans = [s for b in self.doc.blocks(pno) for p in b.paras for s in p.spans]
        if spans:
            s = max(spans, key=lambda s: len(s.text))
            return s.face, s.size, s.color
        cat = self.doc.catalog
        fam = "Arial" if "Arial" in cat.families else cat.families[0]
        return cat.face(fam, False, False), 11.0, (0, 0, 0)

    def _open_editor(self, page, block, paras, frame, pos) -> None:
        self.scene().clearSelection()
        self.editor = TextFrame(self, page, block, paras, frame)
        item = self.editor.text
        item.setFocus()
        cur = item.textCursor()
        if pos is not None:
            local = item.mapFromItem(self.editor.parentItem(), pos)
            hit = item.document().documentLayout().hitTest(local, Qt.HitTestAccuracy.FuzzyHit)
            cur.setPosition(max(0, hit))
        else:
            cur.movePosition(QTextCursor.MoveOperation.End)
        item.setTextCursor(cur)
        self._emit_format()
        self.editingChanged.emit(True)

    def _emit_format(self) -> None:
        if not self.editor:
            return
        cur = self.editor.text.textCursor()
        al = cur.blockFormat().alignment()
        align = next((k for k, v in ALIGN.items() if al & v == v and v != Qt.AlignmentFlag.AlignLeft), "left")
        self.formatChanged.emit(cur.charFormat(), align)

    def merge_format(self, fmt: QTextCharFormat) -> None:
        if not self.editor:
            return
        item = self.editor.text
        cur = item.textCursor()
        with self.editor.one_step():
            if not cur.hasSelection():
                word = QTextCursor(cur)
                word.select(QTextCursor.SelectionType.WordUnderCursor)
                word.mergeCharFormat(fmt)
            cur.mergeCharFormat(fmt)  # also the style of what is typed next
        item.setTextCursor(cur)
        item.setFocus()
        self._emit_format()

    def set_alignment(self, align: str) -> None:
        if not self.editor:
            return
        bf = QTextBlockFormat()  # only the alignment: each paragraph keeps its own indent
        bf.setAlignment(ALIGN[align])
        self.editor.text.textCursor().mergeBlockFormat(bf)
        self.editor.text.setFocus()

    def commit_edit(self) -> bool:
        """Closes the text box, if any. False when its text can't be written: then it stays open."""
        ed = self.editor
        if ed is None:
            return True
        page, changed = ed.page, ed.changed

        def write() -> None:
            paras, frame = ed.result()
            if ed.block is None:
                self.doc.add_text(page.pno, paras, frame)
            else:
                self.doc.replace_block(ed.block, paras, frame)

        if changed and not self._try(write):
            return False
        self._close_editor()
        if changed:
            self.refresh(page.pno)
        return True

    def _close_editor(self) -> None:
        """Without applying its changes."""
        ed, self.editor = self.editor, None
        self.scene().removeItem(ed)
        self.editingChanged.emit(False)
        ed.page.invalidate()
        for child in ed.page.overlays():
            child.show()

    def undo_text(self) -> bool:
        if self.editor and self.editor.text.document().isUndoAvailable():
            with self.editor.history():
                self.editor.text.document().undo()
            return True
        return False

    def redo_text(self) -> bool:
        if self.editor and self.editor.text.document().isRedoAvailable():
            with self.editor.history():
                self.editor.text.document().redo()
            return True
        return False

    # --- whole text boxes ----------------------------------------------------------------

    def selected_box(self) -> BlockOverlay | None:
        return next((i for i in self.scene().selectedItems() if isinstance(i, BlockOverlay)), None)

    def _select_box(self, overlay: BlockOverlay) -> None:
        self.scene().clearSelection()
        overlay.setSelected(True)
        overlay.setFocus()
        self.setFocus()

    def copy(self) -> None:
        """The box being edited, as it is now, or the selected one."""
        ed, box = self.editor, self.selected_box()
        if ed:
            page, (paras, frame) = ed.page, ed.result()
            size = ed.text.document().size()
            rect = pymupdf.Rect(0, 0, ed.width, size.height() / S) + (ed.x(), ed.y(), ed.x(), ed.y())
        elif box:
            page, paras, frame, rect = box.page, box.block.paras, box.block.frame, box.block.rect
        else:
            return
        if not any(p.text.strip() for p in paras):
            return
        frame = replace(frame, upright=frame.upright or not self.doc.doc[page.pno].rotation)
        self.doc.copied_box = CopiedBox(paras, frame, rect)
        QGuiApplication.clipboard().setText("\n".join(flatten(p.text) for p in paras))
        self.selectionChanged.emit()

    def delete(self) -> None:
        ed, box = self.editor, self.selected_box()
        if ed:
            if ed.block and not self._try(lambda: self.doc.replace_block(ed.block, [])):
                return
            self._close_editor()
            if ed.block:
                self.refresh(ed.page.pno)
        elif box:
            self.apply(lambda: self.doc.replace_block(box.block, []), box.page.pno)

    def cut(self) -> None:
        self.copy()
        self.delete()

    def paste_spot(self) -> tuple[PageItem, QPointF]:
        """Under the pointer or, when that is not on a page, in the middle of the view."""
        port = self.viewport()
        at = port.mapFromGlobal(QCursor.pos())
        spots = [self.mapToScene(p) for p in ([at] if port.underMouse() else []) + [port.rect().center()]]
        page, spot = next(((page, s) for s in spots for page in self.pages if page.sceneBoundingRect().contains(s)),
                          (self.pages[self.current_page()], spots[-1]))
        return page, page.mapFromScene(spot)

    def paste(self, page: PageItem | None = None, pos: QPointF | None = None) -> None:
        """pos: of the box's top left corner, on the page as displayed."""
        copied = self.doc.copied_box
        if not copied or not self.commit_edit():
            return
        if page is None:
            page, pos = self.paste_spot()
        space, r = page.space(copied.frame), copied.rect
        at, area = space.mapFromItem(page, pos), space.mapRectFromItem(page, page._rect)
        x = max(area.left(), min(at.x(), area.right() - r.width))
        y = max(area.top(), min(at.y(), area.bottom() - r.height))
        frame = replace(copied.frame, x0=copied.frame.x0 + x - r.x0,
                        first_baseline=copied.frame.first_baseline + y - r.y0)
        if not self._try(lambda: self.doc.add_text(page.pno, copied.paras, frame)):
            return
        self.refresh(page.pno)
        page._build_overlays()
        corner = QPointF(x, y)
        boxes = [o for o in page.overlays() if isinstance(o, BlockOverlay) and o.parentItem() is space]
        if not boxes:  # an unrotated page lists its boxes in the other space, which is the same
            boxes = [o for o in page.overlays() if isinstance(o, BlockOverlay)]
        if boxes:
            self._select_box(min(reversed(boxes), key=lambda o: (
                QPointF(o.block.rect.x0, o.block.rect.y0) - corner).manhattanLength()))

    def _menu(self, *entries) -> QMenu:
        menu = QMenu(self)
        for key, slot, enabled in entries:
            menu.addAction(QIcon.fromTheme(f"edit-{key}"), tr(key), slot).setEnabled(enabled)
        return menu

    def menu_at(self, scene_pos: QPointF) -> QMenu | None:
        box_entries = [("cut", self.cut, True), ("copy", self.copy, True), ("delete", self.delete, True)]
        if self.editor:
            return self._menu(*box_entries, ("paste", self._paste_text, bool(QGuiApplication.clipboard().text())))
        page = next((p for p in self.pages if p.contains(p.mapFromScene(scene_pos))), None)
        if page is None:
            return None
        page._build_overlays()
        box = next((i for i in self.scene().items(scene_pos) if isinstance(i, BlockOverlay)), None)
        if box:
            self._select_box(box)
            return self._menu(*box_entries)
        pos = page.mapFromScene(scene_pos)
        return self._menu(("paste", lambda: self.paste(page, pos), bool(self.doc.copied_box)))

    def _paste_text(self) -> None:
        with self.editor.one_step():
            self.editor.text.textCursor().insertText(QGuiApplication.clipboard().text())

    def contextMenuEvent(self, event):
        if self.areas or self.retouch or self.editor and self.editor.text.textCursor().hasSelection():
            super().contextMenuEvent(event)  # selected text has Qt's own menu
            return
        menu = self.menu_at(self.mapToScene(event.pos())) if self.doc else None
        if menu:
            menu.exec(event.globalPos())
            menu.deleteLater()

    # --- ClearScan areas -----------------------------------------------------------------

    def begin_areas(self, base: bool) -> AreaMode:
        self.commit_edit()
        self.tool_requested("edit")
        self.end_areas()
        self.scene().clearSelection()
        self.areas = AreaMode(self, base)
        self.setFocus()
        return self.areas

    def end_areas(self) -> None:
        if self.areas:
            self.areas.close()
            self.areas = None

    def keyPressEvent(self, event):
        if self.areas and self.areas.key(event.key()):
            return
        if self.retouch and self.retouch.key(event):
            return
        super().keyPressEvent(event)

    # --- drag and drop -------------------------------------------------------------------

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.ignore()  # files go to the main window, not into the text being edited
        else:
            super().dragEnterEvent(event)

    # --- mouse ---------------------------------------------------------------------------

    def mousePressEvent(self, event):
        if self.editor and not self.editor.sceneBoundingRect().contains(self.mapToScene(event.position().toPoint())):
            if not self.commit_edit():
                return
        if self.tool == "add_text" and event.button() == Qt.MouseButton.LeftButton:
            sp = self.mapToScene(event.position().toPoint())
            for page in self.pages:
                if page.sceneBoundingRect().contains(sp):
                    self.begin_new_text(page, page.mapFromScene(sp))
                    self.tool_requested("edit")
                    return
        super().mousePressEvent(event)

    def tool_requested(self, tool: str) -> None:
        if tool in TOOLS and not self.commit_edit():
            tool = "edit"
        self.tool = tool
        if tool in TOOLS:
            self.scene().clearSelection()
            if self.retouch:
                self.retouch.set_tool(tool)
            else:
                self.retouch = RetouchMode(self, tool)
            self.setFocus()
        elif self.retouch:
            self.retouch.close()
            self.retouch = None
            self.viewport().update()  # builds the overlays of the pages that changed
        self.toolChanged.emit(tool)
        self.viewport().setCursor(QCursor(Qt.CursorShape.CrossCursor if tool == "add_text"
                                          else Qt.CursorShape.ArrowCursor))
