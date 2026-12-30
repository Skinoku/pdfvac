import os
import threading
import time

import pymupdf
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("PDFEDIT_LANG", "en")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from PIL import Image  # noqa: E402
from PySide6.QtCore import QEvent, QMimeData, QPoint, QPointF, Qt, QUrl  # noqa: E402
from PySide6.QtGui import QDragEnterEvent, QDropEvent, QIcon, QKeyEvent, QMouseEvent, QTextCursor  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402

from pdfedit import clearscan  # noqa: E402
from pdfedit.editor import app as editor_app  # noqa: E402
from pdfedit.editor.app import MainWindow  # noqa: E402
from pdfedit.editor.document import EditableDocument  # noqa: E402
from pdfedit.editor.typeset import BREAK, Frame, Para, Span  # noqa: E402
from pdfedit.editor.view import BlockOverlay, ImageOverlay  # noqa: E402

from .synth import installed, make_born_digital, make_mixed  # noqa: E402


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
    assert any(" ".join(b.text.split()) == "Nota: urgente da firmare. Entro venerdì!" for b in win.doc.blocks(0))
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
    assert first.text.strip() == "Each" and first.face.bold and first.face.family == installed("Georgia") and first.size == 14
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


def _with_background(pdf: bytes) -> bytes:
    doc = pymupdf.open("pdf", pdf)
    background = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 60, 80))
    background.clear_with(230)
    doc[0].insert_image(doc[0].rect, pixmap=background, overlay=False, keep_proportion=False)
    return doc.tobytes()


def _drag(view, start: QPointF, delta: QPointF):
    a, b = (view.mapFromScene(view.pages[0].layer.mapToScene(p)) for p in (start, start + delta))
    left, none = Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier
    QTest.mousePress(view.viewport(), left, none, a)
    QTest.mouseMove(view.viewport(), b)
    QTest.mouseRelease(view.viewport(), left, none, b)


def test_page_sized_image_moves_only_once_selected(win, app):
    view = _load(win, app, _with_background(make_mixed()[0]))
    background = _overlay(view, ImageOverlay, lambda o: o.page_sized)
    old, empty = background.img.rect, QPointF(500, 780)
    _drag(view, empty, QPointF(-40, -30))
    assert background.isSelected() and not win.doc.modified
    _drag(view, empty, QPointF(-40, -30))
    assert win.doc.modified
    moved = next(i for i in win.doc.images(0) if i.xref == background.img.xref)
    assert moved.rect.x0 == pytest.approx(old.x0 - 40, abs=2)


def test_text_stays_clickable_over_a_selected_page_sized_image(win, app):
    view = _load(win, app, _with_background(make_mixed()[0]))
    _click(view, QPointF(500, 780))
    assert _overlay(view, ImageOverlay, lambda o: o.page_sized).isSelected()
    _click(view, _overlay(view, BlockOverlay, lambda o: o.block.text.startswith("Nota")).rect().center())
    assert view.editor is not None and not win.doc.modified


@pytest.mark.parametrize("zoom", [0.5, 1, 3])
@pytest.mark.parametrize("across", [0.15, 0.5, 0.85])
def test_width_handle_works_over_a_page_wide_image(win, app, zoom, across):
    view = _load(win, app, _with_background(make_mixed()[0]))
    ov = _overlay(view, BlockOverlay, lambda o: o.block.text.startswith("Nota"))
    view.begin_edit(view.pages[0], ov.block, ov.rect().center())
    view.set_zoom(zoom)
    editor = view.editor
    view.centerOn(editor)
    images = [i.rect for i in win.doc.images(0)]
    width, handle = editor.width, editor._width_handle()
    start = view.mapFromScene(editor.mapToScene(
        QPointF(handle.left() + across * handle.width(), handle.center().y())))
    end = start + QPoint(round(30 * zoom), 0)
    left, none = Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier
    QTest.mousePress(view.viewport(), left, none, start)
    QTest.mouseMove(view.viewport(), end)
    QTest.mouseRelease(view.viewport(), left, none, end)
    assert view.editor is editor
    assert editor.width == pytest.approx(width + 30, abs=2)
    view.commit_edit()
    assert [i.rect for i in win.doc.images(0)] == images


def test_add_image_button_places_a_selected_movable_image(win, app, tmp_path, monkeypatch):
    view = _load(win, app, make_mixed()[0])
    path = tmp_path / "logo.png"
    Image.new("RGB", (400, 400), "red").save(path)
    monkeypatch.setattr(win.settings, "setValue", lambda *a: None)
    monkeypatch.setattr(editor_app.QFileDialog, "getOpenFileName", lambda *a, **k: (str(path), ""))
    before = len(win.doc.images(0))
    win.a_add_image.trigger()
    assert len(win.doc.images(0)) == before + 1
    ov = _overlay(view, ImageOverlay, lambda o: o.isSelected())
    old = ov.img.rect
    block = next(b for b in win.doc.blocks(0) if b.rect.intersects(old))
    hit = block.rect & old
    start = QPointF((hit.x0 + hit.x1) / 2, (hit.y0 + hit.y1) / 2)
    to_view = lambda p: view.mapFromScene(view.pages[0].layer.mapToScene(p))  # noqa: E731
    left, none = Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier
    app.processEvents()
    QTest.mousePress(view.viewport(), left, none, to_view(start))
    QTest.mouseMove(view.viewport(), to_view(start + QPointF(40, 30)))
    QTest.mouseRelease(view.viewport(), left, none, to_view(start + QPointF(40, 30)))
    assert view.editor is None  # the text underneath didn't take the click
    assert win.doc.images(0)[-1].rect.x0 == pytest.approx(old.x0 + 40, abs=2)
    app.processEvents()
    _key(app, view, Qt.Key.Key_Delete)  # still selected
    assert len(win.doc.images(0)) == before


def test_adding_a_broken_image_reports_it(win, app, tmp_path):
    view = _load(win, app, make_mixed()[0])
    errors = []
    view.failed.disconnect()
    view.failed.connect(errors.append)
    (tmp_path / "bad.png").write_bytes(b"nothing")
    view.add_image(str(tmp_path / "bad.png"))
    assert errors and not win.doc.modified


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


def test_undo_and_zoom_buttons_show_only_their_icon(win):
    from PySide6.QtWidgets import QToolBar
    bar = win.findChild(QToolBar, "main")
    for action in (win.a_undo, win.a_redo, win.a_zoom_in, win.a_zoom_out):
        button = bar.widgetForAction(action)
        assert button.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonIconOnly
        assert button.toolTip()  # still says what it does


def test_clearscan_button_is_plain(win):
    from PySide6.QtWidgets import QToolBar
    button = win.findChild(QToolBar, "main").widgetForAction(win.a_clearscan)
    assert button.text() == "ClearScan" and button.menu() is None


def _run_clearscan(win, app, monkeypatch, convert):
    monkeypatch.setattr(clearscan, "convert", convert)
    win._lang, win._rest, win._handwriting, win._fonts = "eng", "keep", "image", "match"
    win._run_clearscan()
    deadline = time.monotonic() + 20
    while win._job and time.monotonic() < deadline:
        yield
        app.processEvents()
    assert not win._job


def test_clearscan_progress_is_shown_from_the_ui_thread(win, app, monkeypatch):
    _load(win, app, make_mixed()[0])
    threads = set()
    show = QtWidgets.QProgressDialog.setValue
    monkeypatch.setattr(QtWidgets.QProgressDialog, "setValue",
                        lambda self, v: (threads.add(threading.get_ident()), show(self, v))[1])

    def convert(src, dst, opts, progress, **kwargs):
        progress(1, 1)
        dst.write_bytes(src.read_bytes())
        return {"converted": 1, "copied": 0, "recreated": 0}
    for _ in _run_clearscan(win, app, monkeypatch, convert):
        pass
    assert threads == {threading.get_ident()}
    assert win.doc.name == "t_editable.pdf"


def test_clearscan_can_be_cancelled(win, app, monkeypatch):
    _load(win, app, make_mixed()[0])
    before, folder = win.doc, []

    def convert(src, dst, opts, cancelled, **kwargs):
        folder.append(src.parent)
        while not cancelled():
            time.sleep(0.01)
        raise clearscan.Cancelled
    for _ in _run_clearscan(win, app, monkeypatch, convert):
        win._progress.canceled.emit()  # what its button does
    assert win.doc is before and not folder[0].exists()


def test_main_sets_the_application_icon(app, monkeypatch):
    monkeypatch.setattr(QtWidgets.QApplication, "exec", lambda *a: 0)
    app.setWindowIcon(QIcon())
    assert editor_app.main([]) == 0
    assert not app.windowIcon().pixmap(64, 64).isNull()


def _drop_files(win, app, *paths) -> bool:
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(p)) for p in paths])
    actions = Qt.DropAction.CopyAction | Qt.DropAction.MoveAction
    buttons, mods = Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier
    enter = QDragEnterEvent(QPoint(50, 50), actions, mime, buttons, mods)
    app.sendEvent(win.view.viewport(), enter)
    if not enter.isAccepted():
        return False
    drop = QDropEvent(QPointF(50, 50), actions, mime, buttons, mods)
    drop.setDropAction(Qt.DropAction.MoveAction)
    app.sendEvent(win, drop)
    assert drop.isAccepted() and drop.dropAction() == Qt.DropAction.CopyAction
    app.processEvents()
    return True


@pytest.fixture
def opened(win, monkeypatch):
    paths = []
    monkeypatch.setattr(win, "open", paths.append)
    return paths


def test_dropping_a_file_opens_it(win, app, tmp_path, monkeypatch):
    monkeypatch.setattr(win.settings, "setValue", lambda *a: None)
    path = tmp_path / "Dropped file.PDF"
    path.write_bytes(make_mixed()[0])
    assert _drop_files(win, app, path)
    assert win.doc.path == path and win.view.pages


def test_dropping_while_editing_text_opens_the_file(win, app, tmp_path, opened):
    view = _load(win, app, make_mixed()[0])
    _click(view, _overlay(view, BlockOverlay, lambda o: o.block.text.startswith("Nota")).rect().center())
    assert view.editor is not None
    path = tmp_path / "scan.png"
    path.touch()
    assert _drop_files(win, app, path)
    assert opened == [path]


def test_unsuitable_drops_are_refused(win, app, tmp_path, opened):
    pdf, other, text = tmp_path / "a.pdf", tmp_path / "b.pdf", tmp_path / "c.txt"
    for p in (pdf, other, text):
        p.touch()
    assert not _drop_files(win, app, text)
    assert not _drop_files(win, app, tmp_path)
    assert not _drop_files(win, app, pdf, other)
    win.a_open.setEnabled(False)  # as while drawing areas
    assert not _drop_files(win, app, pdf)
    assert opened == []


def _hello(size=11.0):
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 100), "Hello wonderful world of text", fontsize=size)
    return doc.tobytes()


def _edit(view, block):
    view.begin_edit(view.pages[0], block, QPointF(block.rect.x1 - 1, block.rect.y0 + 5))


def test_undo_closes_a_box_whose_text_did_not_change(win, app):
    view = _load(win, app, _hello())
    _edit(view, win.doc.blocks(0)[0])
    cur = view.editor.text.textCursor()
    cur.select(QTextCursor.SelectionType.Document)
    cur.insertText("Hi")
    view.commit_edit()
    _edit(view, win.doc.blocks(0)[0])
    win.undo()
    assert view.editor is None
    assert [b.text for b in win.doc.blocks(0)] == ["Hello wonderful world of text"]
    _edit(view, win.doc.blocks(0)[0])
    win.redo()
    assert view.editor is None and [b.text for b in win.doc.blocks(0)] == ["Hi"]


def test_leaving_the_size_box_changes_nothing(win, app):
    view = _load(win, app, _hello(10.95))
    _edit(view, win.doc.blocks(0)[0])
    win.size_box.editingFinished.emit()
    assert not view.editor.changed
    win.size_box.setValue(20)
    win.size_box.editingFinished.emit()
    view.commit_edit()
    assert 20 in {s.size for b in win.doc.blocks(0) for s in b.paras[0].spans}


@pytest.mark.parametrize("answer, written", [("Yes", True), ("No", False)])
def test_save_as_asks_before_replacing_the_completed_name(win, app, tmp_path, monkeypatch, answer, written):
    _load(win, app, _hello())
    target = tmp_path / "report.pdf"
    target.write_bytes(b"old")
    monkeypatch.setattr(editor_app.QFileDialog, "getSaveFileName", lambda *a: (str(tmp_path / "report"), ""))
    monkeypatch.setattr(editor_app.QMessageBox, "question",
                        lambda *a: getattr(QtWidgets.QMessageBox.StandardButton, answer))
    assert win.save_as() == written
    assert (target.read_bytes() != b"old") == written


def test_new_text_on_a_rotated_page_reads_as_displayed(win, app):
    doc = pymupdf.open()
    doc.new_page().set_rotation(90)
    view = _load(win, app, doc.tobytes())
    page = view.pages[0]
    view.begin_new_text(page, QPointF(100, 150))
    assert view.editor.mapToItem(page, QPointF(10, 0)).y() == pytest.approx(150, abs=5)
    view.editor.text.textCursor().insertText("Upright")
    view.commit_edit()
    page._build_overlays()
    block, = win.doc.blocks(0)
    assert block.frame.upright and block.frame.x0 == pytest.approx(100, abs=2)
    overlay, = page.overlays()
    assert overlay.mapRectToItem(page, overlay.rect()).contains(QPointF(110, 158))


def test_pages_out_of_sight_do_not_keep_their_pixels(win, app, monkeypatch):
    from pdfedit.editor import view as view_module
    doc = pymupdf.open()
    for _ in range(12):
        doc.new_page()
    view = _load(win, app, doc.tobytes())
    monkeypatch.setattr(view_module, "MAX_PIXELS", 3 * view.pages[0].pixels())
    for page in view.pages:
        view.centerOn(page)
        app.processEvents()
        assert page.pixels()
    assert sum(bool(p.pixels()) for p in view.pages) <= 4


def test_undo_is_available_as_soon_as_a_box_opens(win, app):
    view = _load(win, app, _hello())
    assert not win.a_undo.isEnabled()
    _edit(view, win.doc.blocks(0)[0])
    assert win.a_undo.isEnabled() and win.a_redo.isEnabled()
    view.commit_edit()
    assert not win.a_undo.isEnabled()


def test_drawing_areas_leaves_the_text_tool(win, app):
    view = _load(win, app, _hello())
    win.a_tool_text.trigger()
    view.begin_areas(True)
    _click(view, QPointF(300, 400))
    assert view.editor is None and view.tool == "edit" and win.a_tool_edit.isChecked()


def test_an_image_can_be_made_only_taller(win, app):
    view = _load(win, app, make_born_digital()[0])
    ov = _overlay(view, ImageOverlay, lambda o: True)
    _click(view, ov.rect().center())
    old = ov.img.rect
    a = ov._handle().center()
    a, b = (view.mapFromScene(view.pages[0].layer.mapToScene(p)) for p in (a, a + QPointF(0, 40)))
    left, shift = Qt.MouseButton.LeftButton, Qt.KeyboardModifier.ShiftModifier
    QTest.mousePress(view.viewport(), left, shift, a)
    app.sendEvent(view.viewport(), QMouseEvent(QEvent.Type.MouseMove, QPointF(b), view.viewport().mapToGlobal(QPointF(b)),
                                               Qt.MouseButton.NoButton, left, shift))
    QTest.mouseRelease(view.viewport(), left, shift, b)
    new = win.doc.images(0)[0].rect
    assert new.height == pytest.approx(old.height + 40, abs=2) and new.width == pytest.approx(old.width, abs=0.5)


def test_text_that_cannot_be_written_stays_open(win, app, tmp_path):
    view = _load(win, app, _hello())
    errors = []
    view.failed.disconnect()
    view.failed.connect(errors.append)
    win.doc.path = tmp_path / "t.pdf"
    _edit(view, win.doc.blocks(0)[0])
    editor = view.editor
    editor.text.textCursor().insertText("\U000e8fff")
    typed = editor.text.document().toPlainText()
    before = win.doc
    for action in (view.commit_edit, win.save, lambda: win.open(tmp_path / "other.pdf"), win.close, win.organize,
                   win.clearscan):
        errors.clear()
        assert not action()
        assert len(errors) == 1 and view.editor is editor
        assert editor.text.document().toPlainText() == typed
    assert win.doc is before and win.isVisible() and not (tmp_path / "t.pdf").exists()
    win.undo()
    assert view.commit_edit() and view.editor is None and not win.doc.modified


def test_a_move_that_cannot_be_done_can_be_undone(win, app, monkeypatch):
    view = _load(win, app, _hello())
    view.failed.disconnect()
    monkeypatch.setattr(win.doc, "replace_block", lambda *a: 1 / 0)
    _edit(view, win.doc.blocks(0)[0])
    view.editor.moveBy(20, 20)
    view.editor.moved = True
    assert not view.commit_edit()
    win.undo()
    assert view.editor.pos() == view.editor.origin
    assert view.commit_edit() and view.editor is None


def test_alignment_keeps_the_indent_of_every_paragraph(win, app):
    view = _load(win, app, make_born_digital()[0])
    face = view._default_style(0)[0]
    paras = [Para([Span(text, face, 11)], "left", indent) for text, indent in (("One", 20.0), ("Two", 0.0))]
    view._open_editor(view.pages[0], None, paras, Frame(72, 300, 200), None)
    cursor = view.editor.text.textCursor()
    cursor.select(QTextCursor.SelectionType.Document)
    view.editor.text.setTextCursor(cursor)
    view.set_alignment("justify")
    assert [(p.align, p.indent) for p in view.editor.result()[0]] == [("justify", 20.0), ("justify", 0.0)]
    assert view.commit_edit()


def test_editing_keeps_blank_lines_and_enter_adds_none(win, app):
    view = _load(win, app, make_born_digital()[0])
    face = view._default_style(0)[0]
    paras = [Para([Span(text, face, 11)], gap=gap) for text, gap in (("One", 0.0), ("Two", 0.0), ("Three", 14.0))]
    view._open_editor(view.pages[0], None, paras, Frame(72, 300, 200), None)

    def lines():
        return [(p.text, p.gap) for p in view.editor.result()[0]]

    _type(app, view, "x")
    assert lines() == [("One", 0), ("Two", 0), ("Threex", 14)]
    _key(app, view, Qt.Key.Key_Return)
    _type(app, view, "Four")
    assert lines() == [("One", 0), ("Two", 0), ("Threex", 14), ("Four", 0)]
    while view.undo_text():
        pass
    assert lines() == [("One", 0), ("Two", 0), ("Three", 14)]
    assert view.commit_edit()
