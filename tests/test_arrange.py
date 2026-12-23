import pymupdf
import pytest

from pdfedit.arrange import BLANK, Arrangement, PageRef, apply, export, open_source, parse_pages


def _doc(*texts, width=300):
    doc = pymupdf.open()
    for t in texts:
        doc.new_page(width=width, height=400).insert_text((50, 50), t)
    return doc


def _texts(doc):
    return [p.get_text().strip() for p in doc]


def _pages(ar):
    return [p.page for p in ar.pages]


def test_parse_pages():
    assert parse_pages("1-3, 7", 7) == [0, 1, 2, 6]
    assert parse_pages("3-1", 3) == [2, 1, 0]
    for bad in ("0", "8", "a", "", "1-", "1,,2"):
        with pytest.raises(ValueError):
            parse_pages(bad, 7)


def test_moving_rows():
    ar = Arrangement(_doc(*"abcde"))
    assert ar.move([0, 1], 4) == [2, 3] and _pages(ar) == [2, 3, 0, 1, 4]
    ar.undo()
    assert ar.move([1, 3], 0) == [0, 1] and _pages(ar) == [1, 3, 0, 2, 4]
    ar.undo()
    ar.move([1, 3], 5)
    assert _pages(ar) == [0, 2, 4, 1, 3]
    ar.undo()
    ar.move([1, 2], 2)  # dropped on itself
    assert not ar.changed and not ar.can_undo()


def test_other_operations_and_history():
    ar = Arrangement(_doc(*"abcd"))
    assert ar.duplicate([0, 2]) == [1, 4] and _pages(ar) == [0, 0, 1, 2, 2, 3]
    assert ar.delete([1, 4]) == [1] and not ar.changed
    ar.reverse([0, 1, 3])
    assert _pages(ar) == [3, 1, 2, 0]
    ar.rotate([0], 90)
    ar.rotate([0], -180)
    assert ar.pages[0].turn == 270
    assert ar.delete([0, 1, 2, 3]) == [] and ar.pages == []
    while ar.can_undo():
        ar.undo()
    assert not ar.changed
    while ar.can_redo():
        ar.redo()
    assert ar.pages == []


def test_apply_keeps_outline_and_links():
    doc = _doc("a", "b", "c")
    doc.set_toc([[1, "to a", 1], [1, "to c", 3]])
    doc[0].insert_link({"kind": pymupdf.LINK_GOTO, "page": 2, "from": pymupdf.Rect(0, 0, 9, 9),
                        "to": pymupdf.Point(0, 0)})
    ar = Arrangement(doc)
    ar.insert_document(_doc("x", "y", "z", width=500), [2, 0, 1], 1)
    ar.duplicate([0])
    ar.insert_blank(len(ar.pages))
    ar.move([6], 0)
    ar.rotate([1], 90)
    apply(doc, ar.pages, ar.sources)
    assert _texts(doc) == ["c", "a", "a", "z", "x", "y", "b", ""]
    assert [p.rotation for p in doc] == [0, 90, 0, 0, 0, 0, 0, 0]  # the duplicate turns on its own
    assert doc[3].rect.width == 500 and doc[7].rect.width == 300
    assert doc.get_toc() == [[1, "to a", 2], [1, "to c", 1]]
    assert doc[1].get_links()[0]["page"] == 0


def test_a_document_needs_a_page():
    with pytest.raises(ValueError):
        apply(_doc("a"), [], [])


def test_export_to_new_and_existing_files(tmp_path):
    ar = Arrangement(_doc("a", "b", "c"))
    ar.rotate([2], 90)
    out = tmp_path / "out.pdf"
    export(ar, [ar.pages[2], ar.pages[0]], out)
    export(ar, [ar.pages[1], PageRef(BLANK, size=(200, 100), turn=90)], out, append=True)
    doc = pymupdf.open(out)
    assert _texts(doc) == ["c", "a", "b", ""]
    assert doc[0].rotation == 90 and tuple(doc[3].rect[2:]) == (100, 200)
    assert _texts(ar.sources[0]) == ["a", "b", "c"] and ar.sources[0][2].rotation == 0
    assert [f.name for f in tmp_path.iterdir()] == ["out.pdf"]


def test_sources_can_be_images_but_not_locked_files(tmp_path):
    _doc("a")[0].get_pixmap().save(tmp_path / "a.png")
    assert open_source(tmp_path / "a.png").is_pdf
    _doc("a").save(tmp_path / "locked.pdf", encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="x", owner_pw="y")
    with pytest.raises(ValueError):
        open_source(tmp_path / "locked.pdf")
