import os

import pymupdf
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("PDFEDIT_LANG", "en")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from PySide6.QtCore import QEvent, QPointF, QSettings, Qt  # noqa: E402
from PySide6.QtGui import QKeyEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402

from pdfedit.editor import app as editor_app  # noqa: E402
from pdfedit.editor.app import MainWindow  # noqa: E402
from pdfedit.editor.areas import ClearScanDialog  # noqa: E402
from pdfedit.editor.document import EditableDocument  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def win(app):
    doc = pymupdf.open()
    for _ in range(2):
        page = doc.new_page(width=300, height=400)
        page.insert_text((50, 60), "Some text")
    doc[0].set_cropbox(pymupdf.Rect(20, 30, 280, 380))
    doc[0].set_rotation(90)
    w = MainWindow()
    w.resize(900, 700)
    w.show()
    w._set_doc(EditableDocument(doc.tobytes(), name="t.pdf"))
    for _ in range(3):
        app.processEvents()
    yield w
    w.doc.modified = False
    w.close()


def _enter(win, monkeypatch, scope, rest="keep"):
    def choose(dialog):
        dialog.scope.select(scope)
        dialog.rest.select(rest)
        return 1
    monkeypatch.setattr(ClearScanDialog, "exec", choose)
    win.clearscan()
    return win.view.areas


def _at(view, pno, x, y):
    return view.mapFromScene(view.pages[pno].mapToScene(QPointF(x, y)))


def _drag(view, pno, a, b, release=True):
    vp, left, none = view.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier
    QTest.mousePress(vp, left, none, _at(view, pno, *a))
    QTest.mouseMove(vp, _at(view, pno, *b))
    if release:
        QTest.mouseRelease(vp, left, none, _at(view, pno, *b))


def _key(app, view, key):
    app.sendEvent(view.viewport(), QKeyEvent(QEvent.Type.KeyPress, key, Qt.KeyboardModifier.NoModifier))
    app.sendEvent(view, QKeyEvent(QEvent.Type.KeyPress, key, Qt.KeyboardModifier.NoModifier))


def _shown(areas, pno, i=0):
    r = areas.overlays[pno].rects()[i]
    return r.left(), r.top(), r.right(), r.bottom()


def test_dialog_offers_the_rest_only_for_areas(app):
    dialog = ClearScanDialog()
    assert dialog.scope.value() == "whole" and not dialog.rest_group.isEnabled()
    dialog.scope.select("only")
    assert dialog.rest_group.isEnabled()
    dialog.lang.setText(" ")
    assert not dialog.ok.isEnabled()


def test_dialog_remembers_the_handwriting_choice(app):
    dialog = ClearScanDialog()
    assert dialog.handwriting.value() == "image"
    dialog.handwriting.select("text")
    dialog.reject()
    assert ClearScanDialog().handwriting.value() == "image"
    dialog.accept()
    assert ClearScanDialog().handwriting.value() == "text"


def test_dialog_titles_its_font_choice(app):
    titles = [g.title() for g in ClearScanDialog().findChildren(QtWidgets.QGroupBox)]
    assert "Fonts" in titles and "Embedded fonts" not in titles


def test_an_unknown_stored_choice_is_ignored(app):
    QSettings("pdfvac", "pdfedit").setValue("handwriting", "neither")
    assert ClearScanDialog().handwriting.value() == "image"


def test_handwriting_choice_reaches_the_conversion(win, monkeypatch):
    runs = []
    monkeypatch.setattr(win, "_run_clearscan", lambda areas=None: runs.append(win._handwriting))
    for mode in ("text", "image"):
        monkeypatch.setattr(ClearScanDialog, "exec", lambda dialog: dialog.handwriting.select(mode) or 1)
        win.clearscan()
    assert runs == ["text", "image"]


def test_fonts_choice_is_remembered_and_reaches_the_conversion(win, monkeypatch):
    assert ClearScanDialog().fonts.value() == "match"
    seen = []
    monkeypatch.setattr(win, "_run_clearscan", lambda areas=None: seen.append(win._fonts))
    monkeypatch.setattr(ClearScanDialog, "exec", lambda dialog: dialog.fonts.select("recreate") or dialog.accept() or 1)
    win.clearscan()
    assert seen == ["recreate"] and ClearScanDialog().fonts.value() == "recreate"

    monkeypatch.setattr("pdfedit.clearscan.convert", lambda src, dst, opts, **kw: seen.append(opts.fonts))
    editor_app._ClearScanJob(None, None, "eng", "image", "recreate").run()
    assert seen == ["recreate", "recreate"]


def test_losing_the_undo_history_needs_confirmation(win, monkeypatch):
    runs, asked, answer = [], [], editor_app.QMessageBox.StandardButton.No
    monkeypatch.setattr(win, "_run_clearscan", lambda areas=None: runs.append(areas))
    monkeypatch.setattr(editor_app.QMessageBox, "question", lambda *a: asked.append(a[-1]) or answer)
    _enter(win, monkeypatch, "whole")
    assert len(runs) == 1 and not asked  # nothing to lose
    win.doc.replace_block(win.doc.blocks(0)[0], [])
    assert _enter(win, monkeypatch, "only") is None and len(asked) == 1  # before any area is drawn
    answer = editor_app.QMessageBox.StandardButton.Yes
    _enter(win, monkeypatch, "whole")
    assert len(runs) == 2 and len(asked) == 2


def test_whole_document_runs_at_once_without_areas(win, monkeypatch):
    runs = []
    monkeypatch.setattr(win, "_run_clearscan", lambda areas=None: runs.append(areas))
    assert _enter(win, monkeypatch, "whole") is None
    assert runs == [None]


def test_draw_move_resize_delete_undo(win, app, monkeypatch):
    view, areas = win.view, _enter(win, monkeypatch, "except")
    assert win.areas_bar.isVisible() and not win.a_save.isEnabled()
    _drag(view, 0, (50, 40), (150, 100))
    assert _shown(areas, 0) == pytest.approx((50, 40, 150, 100), abs=1)
    page = win.doc.doc[0]
    stored = pymupdf.Rect(areas.selection.pages[0].masks[0])
    assert stored in pymupdf.Rect(20, 20, 280, 370) and stored.width == pytest.approx(60, abs=1)  # rotated page
    assert page.rotation == 90

    before = areas.selection.pages[0].masks
    view.set_zoom(view.zoom * 1.5)
    assert areas.selection.pages[0].masks == before
    assert _shown(areas, 0) == pytest.approx((50, 40, 150, 100), abs=1)
    view.fit_width()

    _drag(view, 0, (100, 70), (120, 80))
    assert _shown(areas, 0) == pytest.approx((70, 50, 170, 110), abs=2)
    _drag(view, 0, (170, 110), (200, 140))  # corner handle
    assert _shown(areas, 0) == pytest.approx((70, 50, 200, 140), abs=2)
    _drag(view, 0, (100, 80), (-500, -500))  # stays on the page
    assert _shown(areas, 0)[:2] == pytest.approx((0, 0), abs=0.01)

    _key(app, view, Qt.Key.Key_Delete)
    assert not areas.selection.pages[0].masks
    win.a_undo.trigger()
    assert len(areas.selection.pages[0].masks) == 1
    for _ in range(4):
        win.a_undo.trigger()
    assert not areas.selection.pages[0].masks and not win.a_undo.isEnabled()
    win.a_redo.trigger()
    assert areas.selection.pages[0].masks == before


def test_escape_cancels_the_drawing_only(win, app, monkeypatch):
    view, areas = win.view, _enter(win, monkeypatch, "only")
    _drag(view, 0, (50, 40), (150, 100), release=False)
    assert len(areas.overlays[0].rects()) == 1
    _key(app, view, Qt.Key.Key_Escape)
    QTest.mouseRelease(view.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                       _at(view, 0, 150, 100))
    assert not areas.overlays[0].rects() and not areas.selection.can_undo()
    assert view.areas is areas


def test_colours_follow_the_page_state(win, monkeypatch):
    view, areas = win.view, _enter(win, monkeypatch, "except")
    overlay = areas.overlays[0]
    assert overlay.fills() == []
    _drag(view, 0, (50, 40), (150, 100))
    _drag(view, 0, (30, 20), (100, 70))
    (path, state), = overlay.fills()
    assert state is False and path.contains(QPointF(75, 60))  # the overlap is filled too
    menu = overlay.menu(QPointF(200, 200))
    assert [a.text() for a in menu.actions()] == ["&Invert this page"]
    menu.actions()[0].trigger()
    (path, state), (rest, tint) = overlay.fills()
    assert state is True and tint is False
    assert rest.contains(QPointF(200, 200)) and not rest.contains(QPointF(75, 60))
    menu = overlay.menu(QPointF(75, 60))
    assert [a.text() for a in menu.actions()] == ["&Delete"]
    menu.actions()[0].trigger()
    assert len(areas.selection.pages[0].masks) == 1


def test_start_passes_the_areas_and_cancel_drops_them(win, monkeypatch):
    runs = []
    monkeypatch.setattr(win, "_run_clearscan", lambda areas=None: runs.append(areas))
    messages = []
    monkeypatch.setattr(editor_app.QMessageBox, "information", lambda *a: messages.append(a[-1]))
    areas = _enter(win, monkeypatch, "only", "ocr")
    win.a_areas_start.trigger()
    assert messages and not runs and win.view.areas is areas  # nothing drawn yet
    _drag(win.view, 0, (50, 40), (150, 100))
    pages = areas.selection.pages
    win.a_areas_start.trigger()
    assert runs == [pages] and win._rest == "ocr"
    assert win.view.areas is None and not win.areas_bar.isVisible() and win.a_save.isEnabled()

    _enter(win, monkeypatch, "except")
    win.a_areas_start.trigger()
    assert runs[-1] is None  # nothing excluded: the whole document
    _enter(win, monkeypatch, "except")
    win.a_areas_cancel.trigger()
    assert win.view.areas is None and len(runs) == 2
