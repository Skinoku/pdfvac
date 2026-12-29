import pymupdf
import pytest

from pdfedit import arrange, links
from pdfedit.areas import pdf_to_view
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


def _linked(named=False, rotation=0):
    doc = _doc("a", "b", "c")
    doc.xref_set_key(doc[2].xref, "Rotate", str(rotation))
    doc = pymupdf.open("pdf", doc.tobytes())
    doc[0].insert_link({"kind": pymupdf.LINK_GOTO, "page": 2, "from": pymupdf.Rect(10, 20, 60, 40),
                        "to": pymupdf.Point(0, 0)})
    link = doc[0].get_links()[0]["xref"]
    target = f"[{doc[2].xref} 0 R /XYZ 100 300 0]"
    if named:
        doc.xref_set_key(doc.pdf_catalog(), "Dests", f"<< /there {target} >>")
        target = "/there"
    doc.xref_set_key(link, "A", f"<< /S /GoTo /D {target} >>")
    return pymupdf.open("pdf", doc.tobytes())


@pytest.mark.parametrize("named", [False, True])
@pytest.mark.parametrize("rotation", [0, 90, 180])
@pytest.mark.parametrize("order", [[2, 1, 0], [0, 1, 2], [0, 2]])
def test_links_between_copied_pages_survive_any_order(tmp_path, named, rotation, order):
    src = _linked(named, rotation)
    where = pymupdf.Point(100, 300) * pdf_to_view(src[2])
    ar = Arrangement(src)
    built = ar.build([PageRef(0, p) for p in order])
    other = _doc("x")
    ar = Arrangement(other)
    ar.insert_document(src, order, 1)
    apply(other, ar.pages, ar.sources)
    _doc("x").save(tmp_path / "out.pdf")
    export(Arrangement(src), [PageRef(0, p) for p in order], tmp_path / "out.pdf", append=True)
    for doc, first in ((built, 0), (other, 1), (pymupdf.open(tmp_path / "out.pdf"), 1)):
        doc = pymupdf.open("pdf", doc.tobytes())
        link, = doc[first + order.index(0)].get_links()
        assert link["page"] == first + order.index(2)
        assert tuple(link["from"]) == pytest.approx((10, 20, 60, 40), abs=0.1)
        assert tuple(link["to"]) == pytest.approx(tuple(where), abs=0.1)


def test_links_stay_within_their_copy():
    built = Arrangement(_linked()).build([PageRef(0, p) for p in (0, 1, 2, 0, 1, 2)])
    assert [built[i].get_links()[0]["page"] for i in (0, 3)] == [2, 5]


def test_links_to_pages_left_out_are_dropped():
    assert not Arrangement(_linked()).build([PageRef(0, 0), PageRef(0, 1)])[0].get_links()


def test_writing_never_follows_a_planted_link(tmp_path, monkeypatch):
    victim, target = tmp_path / "victim", tmp_path / "out.pdf"
    victim.write_bytes(b"mine")
    monkeypatch.setattr(arrange.secrets, "token_hex", lambda n: "guessed")
    (tmp_path / ".guessed.part").symlink_to(victim)
    with pytest.raises(FileExistsError):
        arrange.replace_file(target, b"data")
    assert victim.read_bytes() == b"mine" and not target.exists()


VIEWS = ["/Fit", "/FitH 300", "/FitV 100", "/FitR 10 20 200 300", "/XYZ 100 300 2", "/XYZ null null null"]


def _view_of_link(doc, pno):
    link, = doc[pno].get_links()
    return links.destination(doc, link)


@pytest.mark.parametrize("named", [False, True])
@pytest.mark.parametrize("view", VIEWS)
def test_links_keep_their_view(named, view):
    src = _linked(named)
    if named:
        src.xref_set_key(src.pdf_catalog(), "Dests", f"<< /there [{src[2].xref} 0 R {view}] >>")
    else:
        links.lead(src, src[0].get_links()[0]["xref"], 2, view)
    src = pymupdf.open("pdf", src.tobytes())
    built = Arrangement(src).build([PageRef(0, 2), PageRef(0, 0)])
    assert _view_of_link(built, 1) == (0, view)
    apply(src, [PageRef(0, 2), PageRef(0, 0)], [src])
    assert _view_of_link(src, 1) == (0, view)


@pytest.mark.parametrize("named", [False, True])
def test_links_of_duplicated_pages_stay_within_their_copy(named):
    doc = _linked(named)
    apply(doc, [PageRef(0, p) for p in (0, 1, 2, 0, 1, 2)], [doc])
    doc = pymupdf.open("pdf", doc.tobytes(garbage=3))
    assert [_view_of_link(doc, i)[0] for i in (0, 3)] == [2, 5]


def test_links_to_missing_pages_are_dropped():
    src = _linked()
    link = src[0].get_links()[0]["xref"]
    src.xref_set_key(link, "A", f"<</S/GoTo/D[{src.pdf_catalog()} 0 R /Fit]>>")
    assert not Arrangement(src).build([PageRef(0, 0), PageRef(0, 2)])[0].get_links()


def test_tiny_coordinates_are_written_without_exponents():
    src = _linked()
    links.lead(src, src[0].get_links()[0]["xref"], 2, "/XYZ 0.00001 300 0")
    assert _view_of_link(src, 0) == (2, "/XYZ 0 300 0")


def test_named_outline_entries_survive():
    doc = _linked(named=True)
    doc.set_toc([[1, "there", 3], [1, "gone", 2], [1, "web", -1, {"kind": pymupdf.LINK_URI, "uri": "https://a.example"}]])
    xref = doc.get_outline_xrefs()[0]
    doc.xref_set_key(xref, "Dest", "null")
    doc.xref_set_key(xref, "A", "<</S/GoTo/D/there>>")
    apply(doc, [PageRef(0, 2), PageRef(0, 0)], [doc])
    toc = pymupdf.open("pdf", doc.tobytes(garbage=3)).get_toc(simple=False)
    there, web = toc[0], toc[-1]
    assert there[1:3] == ["there", 1] and tuple(there[3]["to"]) == pytest.approx((100, 100), abs=0.1)
    assert web[3]["uri"] == "https://a.example"
