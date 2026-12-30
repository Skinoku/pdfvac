import os

import pymupdf
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("PDFEDIT_LANG", "en")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from PySide6.QtCore import QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QContextMenuEvent, QGuiApplication, QTextCursor  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402

from pdfedit.editor.app import MainWindow  # noqa: E402
from pdfedit.editor.document import EditableDocument  # noqa: E402
from pdfedit.editor.view import BlockOverlay, PageView  # noqa: E402

CTRL = Qt.KeyboardModifier.ControlModifier


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def win(app):
    doc = pymupdf.open()
    for rotation in (0, 90):
        page = doc.new_page(width=300, height=400)
        page.insert_text((50, 60), "First box", fontsize=11)
        page.insert_text((50, 200), "Second box", fontsize=11)
        page.set_rotation(rotation)
    w = MainWindow()
    w.resize(900, 900)
    w.show()
    w._set_doc(EditableDocument(doc.tobytes(), name="t.pdf"))
    for _ in range(3):
        app.processEvents()
    w.activateWindow()
    yield w
    w.view.commit_edit()  # no "save changes?" prompt
    w.doc.modified = False
    w.close()


def _box(win, start, pno=0) -> BlockOverlay:
    page = win.view.pages[pno]
    page._build_overlays()
    return next(o for o in page.overlays() if isinstance(o, BlockOverlay) and o.block.text.startswith(start))


def _entries(menu) -> dict:
    return {a.text().replace("&", ""): a for a in menu.actions()}


def _menu(win, item, pos) -> dict:
    win.menu = win.view.menu_at(item.mapToScene(pos))  # kept alive
    return _entries(win.menu)


def _texts(win, pno=0):
    return sorted(b.text for b in win.doc.blocks(pno))


def test_box_menu_copies_and_the_page_menu_pastes_there(win):
    page = win.view.pages[0]
    blank = QPointF(120, 300)
    assert not _menu(win, page, blank)["Paste"].isEnabled()
    box = _box(win, "First")
    menu = _menu(win, box, box.rect().center())
    assert list(menu) == ["Cut", "Copy", "Delete"] and win.view.selected_box() is box
    menu["Copy"].trigger()
    assert not win.doc.modified and QGuiApplication.clipboard().text() == "First box"
    menu = _menu(win, page, blank)
    assert list(menu) == ["Paste"]
    menu["Paste"].trigger()
    boxes = [b for b in win.doc.blocks(0) if b.text == "First box"]
    assert len(boxes) == 2
    pasted = win.view.selected_box().block
    assert (pasted.rect.x0, pasted.rect.y0) == pytest.approx((120, 300), abs=3)  # the fonts differ in height
    assert pasted.paras[0].spans[0].size == pytest.approx(11, abs=0.05)
    win.undo()
    assert _texts(win) == ["First box", "Second box"] and not win.doc.can_undo()


def test_cut_and_delete_take_only_that_box(win):
    box = _box(win, "First")
    _menu(win, box, box.rect().center())["Cut"].trigger()
    assert _texts(win) == ["Second box"]
    _menu(win, win.view.pages[0], QPointF(50, 300))["Paste"].trigger()
    assert _texts(win) == ["First box", "Second box"]
    box = _box(win, "Second")
    _menu(win, box, box.rect().center())["Delete"].trigger()
    assert _texts(win) == ["First box"]
    assert win.doc.copied_box.paras[0].text == "First box"  # deleting doesn't replace what was copied


def test_shortcuts_act_on_the_selected_box(win, app):
    assert not win.a_copy.isEnabled() and not win.a_paste.isEnabled()
    win.view._select_box(_box(win, "First"))
    assert win.a_copy.isEnabled() and win.a_cut.isEnabled() and win.a_delete.isEnabled()
    QTest.keyClick(win.view, Qt.Key.Key_C, CTRL)
    assert win.a_paste.isEnabled() and win.doc.copied_box
    QTest.keyClick(win.view, Qt.Key.Key_V, CTRL)
    assert sum(b.text == "First box" for b in win.doc.blocks(0) + win.doc.blocks(1)) > 2
    win.undo()
    win.view._select_box(_box(win, "Second"))
    QTest.keyClick(win.view, Qt.Key.Key_Delete)
    assert _texts(win) == ["First box"]
    win.view._select_box(_box(win, "First"))
    QTest.keyClick(win.view, Qt.Key.Key_Escape)
    assert win.view.selected_box() is None and not win.a_copy.isEnabled()


def _edit(win, start):
    box = _box(win, start)
    win.view.begin_edit(box.page, box.block, box.rect().center())
    return win.view.editor.text


def test_copy_while_editing(win, app):
    text = _edit(win, "First")
    cur = text.textCursor()
    cur.movePosition(QTextCursor.MoveOperation.End)
    text.setTextCursor(cur)
    QTest.keyClicks(win.view.viewport(), "es")
    QTest.keyClick(win.view.viewport(), Qt.Key.Key_C, CTRL)
    assert win.view.editor and "".join(p.text for p in win.doc.copied_box.paras) == "First boxes"
    win.doc.copied_box = None
    cur.select(QTextCursor.SelectionType.WordUnderCursor)
    text.setTextCursor(cur)
    QTest.keyClick(win.view.viewport(), Qt.Key.Key_C, CTRL)
    assert win.doc.copied_box is None and QGuiApplication.clipboard().text() == "boxes"  # just the selected text


def test_menu_while_editing(win):
    text = _edit(win, "First")
    QGuiApplication.clipboard().setText("My ")
    cur = text.textCursor()
    cur.movePosition(QTextCursor.MoveOperation.Start)
    text.setTextCursor(cur)
    menu = _menu(win, text, QPointF(5, 5))
    assert list(menu) == ["Cut", "Copy", "Delete", "Paste"]
    menu["Paste"].trigger()
    assert text.toPlainText() == "My First box"
    menu["Cut"].trigger()
    assert win.view.editor is None and _texts(win) == ["Second box"]
    assert win.doc.copied_box.paras[0].text == "My First box"


def test_a_refused_deletion_keeps_the_text_being_edited(win, monkeypatch):
    text = _edit(win, "First")
    text.textCursor().insertText("My ")
    typed = text.toPlainText()

    def refuse(*_):
        raise ValueError("no")

    with monkeypatch.context() as m:
        m.setattr(win.doc, "replace_block", refuse)
        m.setattr(QtWidgets.QMessageBox, "warning", lambda *_: None)
        m.setattr(QtWidgets.QMessageBox, "critical", lambda *_: None)
        win.view.delete()
    assert win.view.editor and win.view.editor.text is text and text.toPlainText() == typed
    assert win.view.undo_text() and text.toPlainText() == "First box"
    win.view.delete()
    assert win.view.editor is None and _texts(win) == ["Second box"]


def test_pasting_on_a_rotated_page_keeps_the_text_upright_and_inside(win):
    box = _box(win, "First")
    _menu(win, box, box.rect().center())["Copy"].trigger()
    page = win.view.pages[1]
    _menu(win, page, QPointF(395, 295))["Paste"].trigger()
    pasted = win.view.selected_box()
    assert pasted.block.text == "First box" and pasted.block.frame.upright
    assert page._rect.contains(pasted.mapRectToItem(page, pasted.rect().adjusted(2, 2, -2, -2)))


def test_right_click_opens_the_menu(win, app, monkeypatch):
    shown = []
    monkeypatch.setattr(PageView, "_menu", lambda self, *entries: shown.append([e[0] for e in entries]))
    view = win.view

    def right_click(item, pos):
        at = view.mapFromScene(item.mapToScene(pos))
        QTest.mouseClick(view.viewport(), Qt.MouseButton.RightButton, Qt.KeyboardModifier.NoModifier, at)
        app.sendEvent(view.viewport(), QContextMenuEvent(QContextMenuEvent.Reason.Mouse, at, QPoint(0, 0)))

    box = _box(win, "First")
    right_click(box, box.rect().center())
    assert shown.pop() == ["cut", "copy", "delete"] and view.editor is None
    right_click(view.pages[0], QPointF(150, 300))
    assert shown.pop() == ["paste"] and view.selected_box() is None
    win.a_tool_select.trigger()
    right_click(view.pages[0], QPointF(150, 300))
    assert not shown
