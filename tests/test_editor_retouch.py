import os

import numpy as np
import pymupdf
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("PDFEDIT_LANG", "en")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from PySide6.QtCore import QPointF, QSettings, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402

from pdfedit.editor.app import MainWindow  # noqa: E402
from pdfedit.editor.document import EditableDocument  # noqa: E402
from pdfedit.editor.view import BlockOverlay  # noqa: E402

LEFT, NONE = Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def win(app, tmp_path):
    QSettings.setPath(QSettings.defaultFormat(), QSettings.Scope.UserScope, str(tmp_path))
    doc = pymupdf.open()
    for _ in range(2):
        page = doc.new_page(width=300, height=400)
        page.insert_text((50, 60), "Some text", fontsize=16)
        page.draw_line((50, 200), (150, 200), width=2)
        page.draw_line((50, 300), (150, 300), width=2)
    w = MainWindow()
    w.resize(900, 900)
    w.show()
    w._set_doc(EditableDocument(doc.tobytes(), name="t.pdf"))
    _settle(app)
    yield w
    w.doc.modified = False
    w.close()


def _settle(app):
    for _ in range(3):
        app.processEvents()


def _drag(view, a, b, release=True):
    vp = view.viewport()
    a, b = (view.mapFromScene(view.pages[0].mapToScene(QPointF(*p))) for p in (a, b))
    QTest.mousePress(vp, LEFT, NONE, a)
    QTest.mouseMove(vp, (a + b) / 2)
    QTest.mouseMove(vp, b)
    if release:
        QTest.mouseRelease(vp, LEFT, NONE, b)


def _key(view, key, modifiers=NONE):
    QTest.keyClick(view, key, modifiers)


def _ink(win, x0, y0, x1, y1, pno=0) -> bool:
    pix = win.doc.doc[pno].get_pixmap(colorspace=pymupdf.csGRAY)
    return bool((np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.stride)[y0:y1, x0:x1] < 128).any())


def test_tools_and_actions_follow_each_other(win, app):
    assert not win.a_cut.isEnabled() and not win.retouch_bar.isVisible()
    win.a_tool_select.trigger()
    assert win.retouch_bar.isVisible() and not win.a_eraser_size.isVisible() and not win.a_copy.isEnabled()
    _drag(win.view, (40, 190), (160, 210))
    assert win.a_copy.isEnabled() and not win.a_paste.isEnabled()
    win.a_tool_erase.trigger()
    assert win.a_eraser_size.isVisible() and not win.a_copy.isEnabled()
    win.a_tool_edit.trigger()
    assert win.view.retouch is None and not win.retouch_bar.isVisible()
    assert not win.a_paste.isEnabled()


def test_eraser_rubs_out_under_the_stroke(win):
    win.a_tool_erase.trigger()
    win.eraser_size.setValue(10)
    _drag(win.view, (80, 200), (120, 200))
    assert not _ink(win, 78, 195, 122, 205) and _ink(win, 50, 195, 70, 205) and _ink(win, 130, 195, 150, 205)
    _drag(win.view, (70, 300), (70, 300))
    assert not _ink(win, 67, 295, 73, 305) and _ink(win, 50, 295, 62, 305)
    win.a_undo.trigger()
    win.a_undo.trigger()
    assert _ink(win, 80, 195, 120, 205) and not win.a_undo.isEnabled()


def test_brackets_change_the_eraser(win):
    win.a_tool_erase.trigger()
    size = win.eraser_size.value()
    _key(win.view, "]")
    _key(win.view, "]")
    _key(win.view, "[")
    assert win.eraser_size.value() == size + 1 == win.view.retouch.size


def test_a_moved_piece_leaves_what_it_passes_over(win):
    win.a_tool_select.trigger()
    _drag(win.view, (40, 190), (160, 210))
    _drag(win.view, (100, 200), (100, 300))  # on top of the other line
    assert not _ink(win, 50, 195, 150, 205)
    _drag(win.view, (100, 300), (100, 350))
    assert _ink(win, 50, 295, 150, 305) and _ink(win, 50, 345, 150, 355)
    _key(win.view, Qt.Key.Key_Down)
    _key(win.view, Qt.Key.Key_Down, Qt.KeyboardModifier.ShiftModifier)
    assert _ink(win, 50, 359, 150, 363) and not _ink(win, 50, 345, 150, 355)
    win.a_undo.trigger()  # one step for all of it
    assert _ink(win, 50, 195, 150, 205) and not win.a_undo.isEnabled()
    assert win.view.retouch.selection is None


def test_click_selects_a_mark_and_delete_removes_it(win):
    win.a_tool_select.trigger()
    _drag(win.view, (100, 201), (100, 201))
    assert tuple(win.view.retouch.selection[1].box) == pytest.approx((50, 199, 150, 201), abs=2)
    _key(win.view, Qt.Key.Key_Delete)
    assert not _ink(win, 40, 190, 160, 210) and _ink(win, 50, 295, 150, 305)
    _drag(win.view, (250, 100), (250, 100))
    assert win.view.retouch.selection is None


def test_deleting_a_moved_piece_leaves_no_trace(win):
    win.a_tool_select.trigger()
    _drag(win.view, (40, 190), (160, 210))
    _drag(win.view, (100, 200), (100, 300))
    win.a_delete.trigger()
    assert not _ink(win, 40, 190, 160, 210) and _ink(win, 50, 295, 150, 305)


def test_cut_and_paste_twice(win):
    win.a_tool_select.trigger()
    _drag(win.view, (40, 40), (160, 70))
    win.a_cut.trigger()
    assert "Some" not in win.doc.doc[0].get_text() and win.a_paste.isEnabled() and not win.a_cut.isEnabled()
    win.view.centerOn(win.view.pages[1])
    win.a_paste.trigger()
    pno, region = win.view.retouch.selection
    assert win.doc.doc[pno].get_text().count("Some text") == (2 if pno else 1)
    win.a_paste.trigger()
    assert win.doc.doc[pno].get_text().count("Some text") == (3 if pno else 2)
    win.a_delete.trigger()
    assert win.doc.doc[pno].get_text().count("Some text") == (2 if pno else 1)


def test_copy_of_a_moved_piece(win):
    win.a_tool_select.trigger()
    _drag(win.view, (40, 40), (160, 70))
    _drag(win.view, (100, 55), (100, 205))
    moved = win.doc.doc[0].read_contents()
    win.a_copy.trigger()
    assert win.doc.doc[0].read_contents() == moved and win.a_paste.isEnabled()
    assert b"Some" in win.doc.clipboard.content or win.doc.clipboard.resources
    assert not any(k[0] == "XObject" for k in win.doc.clipboard.resources)


def test_escape_drops_the_drag_then_the_selection(win):
    win.a_tool_select.trigger()
    _drag(win.view, (40, 190), (160, 210))
    _drag(win.view, (100, 200), (100, 250), release=False)
    _key(win.view, Qt.Key.Key_Escape)
    QTest.mouseRelease(win.view.viewport(), LEFT)
    assert not win.doc.modified and win.view.retouch.selection
    _key(win.view, Qt.Key.Key_Escape)
    assert win.view.retouch.selection is None


def test_the_text_editor_keeps_its_keys(win, app):
    view = win.view
    block = view.doc.blocks(0)[0]
    view.begin_edit(view.pages[0], block, QPointF(block.rect.x0, block.rect.y0 + 5))
    app.processEvents()
    for ch in "sr":
        QTest.keyClick(view.viewport(), ch)
    assert view.tool == "edit" and view.editor is not None
    win.a_tool_select.trigger()  # commits
    assert view.editor is None and sorted("Some textsr") == sorted(win.doc.blocks(0)[0].text)


def test_text_can_be_edited_again_after_retouching(win, app):
    win.a_tool_erase.trigger()
    _drag(win.view, (80, 200), (120, 200))
    win.a_tool_edit.trigger()
    _settle(app)
    assert any(isinstance(o, BlockOverlay) for o in win.view.pages[0].overlays())


def test_opening_another_document_ends_the_tool(win):
    win.a_tool_select.trigger()
    _drag(win.view, (40, 190), (160, 210))
    win.a_copy.trigger()
    win._set_doc(EditableDocument(win.doc.doc.tobytes(), name="other.pdf"))
    assert win.view.retouch is None and win.a_tool_edit.isChecked() and not win.a_paste.isEnabled()


def test_tools_show_only_icons_and_their_name_on_hover(win):
    bar = win.findChild(QtWidgets.QToolBar, "main")
    names = {win.a_tool_edit: "Edit text and images", win.a_tool_text: "Add text", win.a_add_image: "Add image",
             win.a_tool_select: "Select and move any part", win.a_tool_erase: "Eraser", win.a_fit: "Fit Width"}
    for action, name in names.items():
        button = bar.widgetForAction(action)
        assert button.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonIconOnly
        assert button.toolTip().startswith(name)


@pytest.mark.parametrize("fails", [False, True])
def test_copying_a_moved_piece_does_not_mark_a_saved_document_as_modified(win, monkeypatch, fails):
    win.a_tool_select.trigger()
    _drag(win.view, (40, 190), (160, 210))
    _drag(win.view, (100, 200), (100, 250))
    win.doc.modified = False
    if fails:
        def fail(*_):
            raise ValueError
        monkeypatch.setattr(win.doc, "lift_region", fail)
        monkeypatch.setattr(QtWidgets.QMessageBox, "exec", lambda *_: 0)
        for name in ("warning", "critical"):
            monkeypatch.setattr(QtWidgets.QMessageBox, name, lambda *_: None)
    win.a_copy.trigger()
    assert not win.doc.modified and win.a_undo.isEnabled() and win.a_paste.isEnabled() != fails
