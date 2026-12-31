import os

import pymupdf
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("PDFEDIT_LANG", "en")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from PySide6.QtCore import QEvent, QMimeData, QPoint, QPointF, Qt, QUrl  # noqa: E402
from PySide6.QtGui import (QContextMenuEvent, QDragEnterEvent, QDragLeaveEvent, QDragMoveEvent,  # noqa: E402
                           QDropEvent, QMouseEvent, QWheelEvent)
from PySide6.QtTest import QTest  # noqa: E402

from pdfedit.editor import organizer as module  # noqa: E402
from pdfedit.editor.app import MainWindow  # noqa: E402
from pdfedit.editor.document import EditableDocument  # noqa: E402
from pdfedit.editor.organizer import Organizer  # noqa: E402


def _doc(*texts):
    doc = pymupdf.open()
    for t in texts:
        doc.new_page(width=300, height=400).insert_text((50, 50), t, fontsize=40)
    return doc


def _texts(doc):
    return [p.get_text().strip() for p in doc]


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def org(app):
    dialog = Organizer(_doc(*"abcde"), "book.pdf")
    dialog.show()
    for _ in range(12):
        app.processEvents()
    yield dialog
    dialog.done(0)


def _order(org):
    return [r.page for r in org.arrangement.pages]


def _drop(org, pos, urls):
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(u)) for u in urls])
    event = QDropEvent(QPointF(pos), Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton,
                       Qt.KeyboardModifier.NoModifier)
    org.list.dropEvent(event)


def _drag(org, row, to, release=True):
    view, start = org.list.viewport(), org.list.visualItemRect(org.list.item(row)).center()
    QTest.mousePress(view, Qt.MouseButton.LeftButton, pos=start)
    for pos in (start + QPoint(30, 0), to):
        _mouse_move(view, pos)
    if release:
        QTest.mouseRelease(view, Qt.MouseButton.LeftButton, pos=to)


def _mouse_move(view, pos, buttons=Qt.MouseButton.LeftButton):
    QtWidgets.QApplication.sendEvent(view, QMouseEvent(
        QEvent.Type.MouseMove, QPointF(pos), QPointF(view.mapToGlobal(pos)), Qt.MouseButton.NoButton, buttons,
        Qt.KeyboardModifier.NoModifier))


def test_thumbnails_are_drawn_and_follow_rotation(org, app):
    assert len(org._thumbs) == 5 and not org._timer.isActive()
    size = org.list.item(0).icon().availableSizes()[0]
    assert size.height() > size.width()
    org._select([0])
    org.a_right.trigger()
    size = org.list.item(0).icon().availableSizes()[0]
    assert size.width() > size.height()
    assert org.rows() == [0] and org.ok.isEnabled()
    org.a_undo.trigger()
    assert not org.ok.isEnabled()


def test_thumbnails_out_of_the_cache_leave_the_list_too(org, monkeypatch):
    def drawn(i):
        return org.list.item(i).icon().pixmap(module.THUMB).toImage().pixelColor(20, 20).alpha() > 0

    assert all(map(drawn, range(5)))
    monkeypatch.setattr(module, "CACHED", 2)
    org._thumbs.popitem()
    org._draw_next()
    assert [drawn(i) for i in range(5)] == [(r.source, r.page, r.size) in org._thumbs for r in org.arrangement.pages]
    assert len(org._thumbs) == 2


def test_dragging_reorders(org):
    org._select([0, 1])
    r = org.list.visualItemRect(org.list.item(3))
    _drag(org, 1, r.center() + (r.topRight() - r.topLeft()) / 4)  # right half of the fourth page
    assert _order(org) == [2, 3, 0, 1, 4] and org.rows() == [2, 3]
    r = org.list.visualItemRect(org.list.item(0))
    _drag(org, 2, r.topLeft() + (r.center() - r.topLeft()) / 2)
    assert _order(org) == [0, 1, 2, 3, 4]
    _drag(org, 4, r.topLeft() + QPoint(5, 5))  # not selected before
    assert _order(org) == [4, 0, 1, 2, 3] and org.rows() == [0]


def test_the_wheel_scrolls_during_a_drag(org, app):
    org.resize(500, 400)
    app.processEvents()
    view, bar = org.list.viewport(), org.list.verticalScrollBar()
    pos = QPoint(20, view.height() // 2)
    _drag(org, 0, pos, release=False)
    before = org.list.drop_row(pos)
    QTest.qWait(100)
    assert bar.value() == 0  # far from the borders
    app.sendEvent(view, QWheelEvent(QPointF(pos), QPointF(view.mapToGlobal(pos)), QPoint(), QPoint(0, -1200),
                                    Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                                    Qt.ScrollPhase.NoScrollPhase, False))
    assert bar.value() > 0
    row = org.list.drop_row(pos)
    assert row > before
    QTest.mouseRelease(view, Qt.MouseButton.LeftButton, pos=pos)
    assert _order(org).index(0) == row - 1


def test_a_drag_can_be_cancelled(org):
    r = org.list.visualItemRect(org.list.item(3))
    _drag(org, 0, r.center(), release=False)
    QTest.keyClick(org.list, Qt.Key.Key_Delete)
    assert org.list._moving and _order(org) == [0, 1, 2, 3, 4]
    QTest.keyClick(org.list, Qt.Key.Key_Escape)
    _mouse_move(org.list.viewport(), r.center() + QPoint(30, 0))
    assert not org.list._moving  # the button is still down
    QTest.mouseRelease(org.list.viewport(), Qt.MouseButton.LeftButton, pos=r.center())
    assert org.isVisible() and _order(org) == [0, 1, 2, 3, 4]
    _drag(org, 0, r.center(), release=False)
    _mouse_move(org.list.viewport(), r.center(), Qt.MouseButton.NoButton)
    assert not org.list._moving and _order(org) == [0, 1, 2, 3, 4]


def test_keys_stay_blocked_after_a_cancel_until_the_release(org):
    view, pos = org.list.viewport(), org.list.visualItemRect(org.list.item(3)).center()

    def cancelled_drag():
        _drag(org, 0, pos, release=False)
        QTest.keyClick(org.list, Qt.Key.Key_Escape)

    cancelled_drag()
    QTest.mousePress(view, Qt.MouseButton.RightButton, pos=pos)
    QTest.mouseRelease(view, Qt.MouseButton.RightButton, pos=pos)
    for key in (Qt.Key.Key_Escape, Qt.Key.Key_Delete):
        QTest.keyClick(org.list, key)
    assert org.isVisible() and _order(org) == [0, 1, 2, 3, 4]
    QTest.mouseRelease(view, Qt.MouseButton.LeftButton, pos=pos)
    QTest.keyClick(org.list, Qt.Key.Key_Delete)
    assert _order(org) == [1, 2, 3, 4]

    cancelled_drag()
    _mouse_move(view, pos, Qt.MouseButton.NoButton)  # the release went elsewhere
    org._select([0])
    QTest.keyClick(org.list, Qt.Key.Key_Delete)
    assert _order(org) == [2, 3, 4]


def test_no_context_menu_during_a_drag(org, monkeypatch):
    opened = []
    monkeypatch.setattr(org, "menu", lambda: opened.append(1) or QtWidgets.QMenu(org))
    monkeypatch.setattr(QtWidgets.QMenu, "exec", lambda *args: None)
    pos = org.list.visualItemRect(org.list.item(3)).center()

    def request():
        QtWidgets.QApplication.sendEvent(org.list.viewport(), QContextMenuEvent(
            QContextMenuEvent.Reason.Mouse, pos, org.list.viewport().mapToGlobal(pos)))

    _drag(org, 0, pos, release=False)
    request()
    QTest.keyClick(org.list, Qt.Key.Key_Escape)
    request()
    assert not opened
    QTest.mouseRelease(org.list.viewport(), Qt.MouseButton.LeftButton, pos=pos)
    request()
    assert opened


def test_a_drag_without_a_selection_still_draws_the_bar(org, monkeypatch):
    drawn = []
    bar = org.list.drop_bar
    monkeypatch.setattr(org.list, "drop_bar", lambda pos: drawn.append(pos) or bar(pos))
    _drag(org, 0, org.list.visualItemRect(org.list.item(3)).center(), release=False)
    org._select([])
    drawn.clear()
    org.list.viewport().grab()
    assert drawn


def test_the_pages_accept_drags(org, app):
    org.resize(500, 400)
    app.processEvents()
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile("/other.pdf")])
    args = (QPoint(100, org.list.viewport().height() - 2), Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    for kind in (QDragEnterEvent, QDragMoveEvent):
        event = kind(*args)
        app.sendEvent(org.list.viewport(), event)
        assert event.isAccepted()
    scrollbar = org.list.verticalScrollBar()
    assert scrollbar.value() == 0
    QTest.qWait(200)
    assert scrollbar.value() > 0  # held near the bottom border
    app.sendEvent(org.list.viewport(), QDragLeaveEvent())
    assert org.list._drag_pos is None and not org.list._scroll_timer.isActive()


def test_the_bar_marks_where_the_pages_drop(org):
    rects = [org.list.visualItemRect(org.list.item(i)) for i in range(5)]
    end = next(i for i in range(5) if rects[i + 1].top() > rects[i].top())  # last of the first line

    def bar(i, side):
        pos = rects[i].center() + QPoint(side * rects[i].width() // 4, 0)
        line = org.list.drop_bar(pos)
        assert (line.y1(), line.y2()) == (rects[i].top(), rects[i].bottom())
        return org.list.drop_row(pos), line.x1()

    row, x = bar(0, -1)
    assert row == 0 and 0 < x <= rects[0].left()
    row, x = bar(0, 1)
    assert row == 1 and bar(1, -1) == (row, x)
    assert rects[0].right() < x < rects[1].left()
    row, x = bar(end, 1)
    assert row == end + 1 and x > rects[end].right()
    row, x = bar(4, 1)
    assert row == 5 and x > rects[4].right()


def test_keyboard_actions(org):
    org.a_odd.trigger()
    assert org.rows() == [0, 2, 4]
    org.a_cut.trigger()
    assert _order(org) == [1, 3]
    org._select([0])
    org.a_paste.trigger()
    assert _order(org) == [1, 0, 2, 4, 3] and org.rows() == [1, 2, 3]
    org.a_reverse.trigger()
    assert _order(org) == [1, 4, 2, 0, 3]
    org.a_all.trigger()
    org.a_delete.trigger()
    assert _order(org) == [] and not org.ok.isEnabled()  # a document needs a page
    org.a_blank.trigger()
    assert org.ok.isEnabled()


def test_inserting_a_dropped_file(org, tmp_path, monkeypatch):
    _doc("x", "y", "z").save(tmp_path / "other.pdf")
    monkeypatch.setattr(module.QInputDialog, "getText", lambda *a, **k: ("3,1", True))
    _drop(org, org.list.visualItemRect(org.list.item(1)).topLeft(), [tmp_path / "other.pdf"])
    assert _texts(org.arrangement.build(org.arrangement.pages)) == ["a", "z", "x", "b", "c", "d", "e"]
    errors = []
    monkeypatch.setattr(module.QMessageBox, "critical", lambda *a: errors.append(a))
    (tmp_path / "broken.pdf").write_bytes(b"nothing")
    assert org.insert_file(tmp_path / "broken.pdf", 0) == 0 and errors


def test_exporting(org, tmp_path, monkeypatch):
    monkeypatch.setattr(module.QMessageBox, "information", lambda *a: None)
    monkeypatch.setattr(module.QFileDialog, "getSaveFileName", lambda *a, **k: (str(tmp_path / "part"), ""))
    monkeypatch.setattr(module.QFileDialog, "getExistingDirectory", lambda *a, **k: str(tmp_path))
    org._select([1, 3])
    org.a_export.trigger()
    assert _texts(pymupdf.open(tmp_path / "part.pdf")) == ["b", "d"]
    assert org._dir() == str(tmp_path)
    org.a_export_each.trigger()
    assert _texts(pymupdf.open(tmp_path / "book_2.pdf")) == ["b"] and (tmp_path / "book_4.pdf").exists()


def test_the_open_file_is_never_an_export_target(org, tmp_path, monkeypatch):
    org.path = tmp_path / "book_2.pdf"
    org.path.write_bytes(b"open")
    warned = []
    monkeypatch.setattr(module.QMessageBox, "warning", lambda *a: warned.append(a[-1]))
    monkeypatch.setattr(module.QFileDialog, "getSaveFileName", lambda *a, **k: (str(tmp_path / "book_2"), ""))
    monkeypatch.setattr(module.QFileDialog, "getExistingDirectory", lambda *a, **k: str(tmp_path))
    org._select([0, 1])
    org.a_export.trigger()
    org.a_export_each.trigger()
    assert len(warned) == 2 and "book_2.pdf" in warned[0]
    assert org.path.read_bytes() == b"open" and list(tmp_path.iterdir()) == [org.path]


def test_applying_is_one_undoable_step(app, monkeypatch):
    win = MainWindow()
    win.show()
    win._set_doc(EditableDocument(_doc("a", "b", "c").tobytes(), name="t.pdf"))
    app.processEvents()
    block = win.doc.blocks(0)[0]
    win.doc.replace_block(block, [])  # an ordinary edit before and after
    assert _texts(win.doc.doc) == ["", "b", "c"]

    def arrange(dialog):
        dialog.arrangement.move([2], 0)
        dialog.arrangement.rotate([0], 90)
        dialog.arrangement.delete([1])
        return 1
    monkeypatch.setattr(Organizer, "exec", arrange)
    win.a_organize.trigger()
    assert _texts(win.doc.doc) == ["c", "b"] and win.doc.doc[0].rotation == 90
    assert len(win.view.pages) == 2 and win.doc.modified
    win.doc.replace_block(win.doc.blocks(1)[0], [])
    assert _texts(win.doc.doc) == ["c", ""]
    for state in (["c", "b"], ["", "b", "c"], ["a", "b", "c"]):
        win.undo()
        assert _texts(win.doc.doc) == state and len(win.view.pages) == len(state)
    assert not win.a_undo.isEnabled()
    for state in (["", "b", "c"], ["c", "b"], ["c", ""]):
        win.redo()
        assert _texts(win.doc.doc) == state
    win.doc.modified = False
    win.close()
