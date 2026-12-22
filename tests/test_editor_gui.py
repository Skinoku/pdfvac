import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("PDFEDIT_LANG", "en")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from PySide6.QtCore import QEvent, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QIcon, QKeyEvent, QTextCursor  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402

from pdfedit.editor import app as editor_app  # noqa: E402
from pdfedit.editor.app import MainWindow  # noqa: E402
from pdfedit.editor.document import EditableDocument  # noqa: E402
from pdfedit.editor.typeset import BREAK  # noqa: E402
from pdfedit.editor.view import BlockOverlay, ImageOverlay  # noqa: E402

from .synth import make_born_digital, make_mixed  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def win(app):
    w = MainWindow()
    w.resize(1000, 800)
    w.show()
    yield w
    if w.doc:
        w.doc.modified = False  # no "save changes?" prompt
    w.close()


def _load(win, app, pdf: bytes):
    win._set_doc(EditableDocument(pdf, name="t.pdf"))
    for _ in range(3):
        app.processEvents()
    return win.view


def _type(app, view, text):
    for ch in text:
        for t in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease):
            app.sendEvent(view.viewport(), QKeyEvent(t, 0, Qt.KeyboardModifier.NoModifier, ch))


def _key(app, view, key):
    for t in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease):
        app.sendEvent(view.viewport(), QKeyEvent(t, key, Qt.KeyboardModifier.NoModifier))


def _overlay(view, cls, pred):
    page = view.pages[0]
    return next(c for c in page.layer.childItems() if isinstance(c, cls) and pred(c))


def _click(view, page_point: QPointF):
    pos = view.mapFromScene(view.pages[0].layer.mapToScene(page_point))
    QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, pos)


def test_click_type_escape_commits_then_undo_redo(win, app):
    view = _load(win, app, make_mixed()[0])
    ov = _overlay(view, BlockOverlay, lambda o: o.block.text.startswith("Nota"))
    end = QPointF(ov.rect().right() - 2, ov.rect().center().y())
    _click(view, end)
    assert view.editor is not None
    cur = view.editor.text.textCursor()
    cur.movePosition(QTextCursor.MoveOperation.End)
    view.editor.text.setTextCursor(cur)
    _type(app, view, " Entro venerdì!")
    _key(app, view, Qt.Key.Key_Escape)
    assert view.editor is None
    assert any(b.text == "Nota: urgente da firmare. Entro venerdì!" for b in win.doc.blocks(0))
    assert win.doc.modified and win.a_undo.isEnabled()
    win.undo()
    assert any(b.text == "Nota: urgente da firmare." for b in win.doc.blocks(0))
    win.redo()
    assert any(b.text.endswith("Entro venerdì!") for b in win.doc.blocks(0))


def test_unchanged_edit_leaves_document_alone(win, app):
    view = _load(win, app, make_mixed()[0])
    ov = _overlay(view, BlockOverlay, lambda o: o.block.text.startswith("Each column"))
    _click(view, ov.rect().center())
    assert view.editor is not None
    _click(view, QPointF(500, 780))  # outside: commits
    assert view.editor is None
    assert not win.doc.modified and not win.doc.can_undo()


def test_bold_and_size_from_toolbar(win, app):
    view = _load(win, app, make_mixed()[0])
    ov = _overlay(view, BlockOverlay, lambda o: o.block.text.startswith("Each column"))
    _click(view, ov.rect().center())
    cur = view.editor.text.textCursor()
    cur.movePosition(QTextCursor.MoveOperation.Start)
    cur.movePosition(QTextCursor.MoveOperation.EndOfWord, QTextCursor.MoveMode.KeepAnchor)
    view.editor.text.setTextCursor(cur)
    win._set_bold(True)
    win.size_box.setValue(14)
    win._set_size()
    view.commit_edit()
    block = next(b for b in win.doc.blocks(0) if b.text.startswith("Each"))
    first = block.paras[0].spans[0]
    assert first.text.strip() == "Each" and first.face.bold and first.face.family == "Georgia" and first.size == 14
    assert not block.paras[0].spans[1].face.bold and block.paras[0].spans[1].size == 10


def test_add_text_tool(win, app):
    view = _load(win, app, make_mixed()[0])
    win.a_tool_text.trigger()
    _click(view, QPointF(320, 600))
    assert view.editor is not None and view.tool == "edit"
    _type(app, view, "Firma del presidente")
    view.commit_edit()
    block = next(b for b in win.doc.blocks(0) if b.text == "Firma del presidente")
    assert block.rect.x0 == pytest.approx(320, abs=2)


def test_drag_image(win, app):
    view = _load(win, app, make_born_digital()[0])
    ov = _overlay(view, ImageOverlay, lambda o: True)
    start = ov.rect().center()
    to_view = lambda p: view.mapFromScene(view.pages[0].layer.mapToScene(p))  # noqa: E731
    QTest.mousePress(view.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, to_view(start))
    QTest.mouseMove(view.viewport(), to_view(start + QPointF(100, 50)))
    QTest.mouseRelease(view.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                       to_view(start + QPointF(100, 50)))
    img = win.doc.images(0)[0]
    assert img.rect.x0 == pytest.approx(ov.img.rect.x0 + 100, abs=2)
    assert img.rect.y0 == pytest.approx(ov.img.rect.y0 + 50, abs=2)
    assert img.rect.width == pytest.approx(ov.img.rect.width, abs=0.5)


def test_lines_kept_until_the_paragraph_is_edited(win, app):
    view = _load(win, app, make_mixed()[0])
    ov = _overlay(view, BlockOverlay, lambda o: o.block.text.startswith("Each column"))
    _click(view, ov.rect().center())
    doc = view.editor.text.document()
    original = doc.toRawText()
    assert doc.firstBlock().layout().lineCount() == len(ov.block.lines)
    assert BREAK in original
    _type(app, view, "x")
    app.processEvents()
    assert BREAK not in doc.toRawText()  # the edited paragraph reflows
    view.undo_text()
    assert doc.toRawText() == original


def test_clearscan_button_offers_handwriting_choice(win):
    from PySide6.QtWidgets import QToolButton
    button = next(b for b in win.findChildren(QToolButton) if b.defaultAction() is win.a_clearscan)
    assert button.menu() is win.handwriting_menu
    assert button.popupMode() == QToolButton.ToolButtonPopupMode.MenuButtonPopup
    assert sum(a.isChecked() for a in win.handwriting_actions.values()) == 1


def test_main_sets_the_application_icon(app, monkeypatch):
    monkeypatch.setattr(QtWidgets.QApplication, "exec", lambda *a: 0)
    app.setWindowIcon(QIcon())
    assert editor_app.main([]) == 0
    assert not app.windowIcon().pixmap(64, 64).isNull()
