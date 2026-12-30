import pymupdf
import pytest

from pdfedit.editor.document import EditableDocument
from pdfedit.editor.typeset import BREAK, Frame, Para, Span
from pdfedit.fonts import FontCatalog
from pdfedit.structure import TEXT_BOX, add_text_box

from .synth import installed

ROWS = ["First paragraph here", "Second paragraph here", "Third paragraph here"]


def _object(doc, body):
    xref = doc.get_new_xref()
    doc.update_object(xref, body)
    return xref


def _tagged(tree="nums", root_kids="single"):
    """Three tagged paragraphs one line apart, with the parent tree stored in different ways."""
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 60), " ", fontsize=11)
    font = page.get_fonts()[0][4]
    root, top = _object(doc, "<< >>"), _object(doc, "<< >>")
    elems = [_object(doc, f"<< /Type /StructElem /S /P /P {top} 0 R /Pg {page.xref} 0 R /K {i} >>") for i in range(3)]
    array = f"[{' '.join(f'{e} 0 R' for e in elems)}]"
    if tree == "ref":
        array = f"{_object(doc, array)} 0 R"
    nums = f"/Nums [0 {array}]"
    if tree == "kids":
        nums = f"/Kids [{_object(doc, f'<< /Limits [0 0] {nums} >>')} 0 R]"
    kids = f"{top} 0 R" if root_kids == "single" else f"[{top} 0 R]"
    doc.update_object(top, f"<< /Type /StructElem /S /Document /P {root} 0 R /K [{' '.join(f'{e} 0 R' for e in elems)}] >>")
    doc.update_object(root, f"<< /Type /StructTreeRoot /K {kids} /ParentTree << {nums} >> /ParentTreeNextKey 1 >>")
    doc.xref_set_key(doc.pdf_catalog(), "StructTreeRoot", f"{root} 0 R")
    doc.xref_set_key(page.xref, "StructParents", "0")
    content = "\n".join(f"/P << /MCID {i} >> BDC BT /{font} 11 Tf 72 {742 - 14 * i} Td ({text}) Tj ET EMC"
                        for i, text in enumerate(ROWS))
    doc.update_stream(page.get_contents()[0], content.encode())
    return doc.tobytes()


def _texts(doc):
    return sorted(b.text for b in doc.blocks(0))


def _rewrite(doc, start, suffix=""):
    b = next(b for b in doc.blocks(0) if b.text.startswith(start))
    s = b.paras[0].spans[0]
    doc.replace_block(b, [Para([Span(b.text + suffix, s.face, s.size)])], Frame(b.frame.x0, 300, b.frame.first_baseline))


@pytest.mark.parametrize("tree", ["nums", "ref", "kids"])
@pytest.mark.parametrize("root_kids", ["single", "array"])
def test_edited_neighbours_stay_separate(tmp_path, tree, root_kids):
    doc = EditableDocument(_tagged(tree, root_kids))
    assert _texts(doc) == sorted(ROWS)
    for text in ROWS:
        _rewrite(doc, text, "!")
    edited = sorted(t + "!" for t in ROWS)
    assert _texts(doc) == edited
    doc.save(tmp_path / "out.pdf")
    again = EditableDocument(tmp_path / "out.pdf")
    assert _texts(again) == edited
    _rewrite(again, "Second", "!")
    assert _texts(again) == sorted([ROWS[0] + "!", ROWS[1] + "!!", ROWS[2] + "!"])


def test_boxes_stay_separate_through_undo_and_redo():
    doc = EditableDocument(_tagged())
    _rewrite(doc, "First", " 1")
    _rewrite(doc, "Second", " 2")
    doc.undo()
    doc.undo()
    assert _texts(doc) == sorted(ROWS)
    doc.redo()
    doc.undo()
    _rewrite(doc, "Third", " 3")  # the undone edits' numbers are not taken again
    _rewrite(doc, "Second", " 2")
    assert _texts(doc) == sorted([ROWS[0], ROWS[1] + " 2", ROWS[2] + " 3"])


def test_text_added_to_an_untagged_page_stays_separate():
    src = pymupdf.open()
    src.new_page()
    src.new_page()
    doc = EditableDocument(src.tobytes())
    face = FontCatalog.system().face(installed("Arial"), False, False)
    for pno in (0, 1):
        for i, text in enumerate(ROWS):
            doc.add_text(pno, [Para([Span(text, face, 11)])], Frame(72, 300, 100 + 14 * i))
        assert sorted(b.text for b in doc.blocks(pno)) == sorted(ROWS)


def test_an_edited_box_is_read_back_whole():
    """Blank lines, another size and a word left out as an image don't cut it."""
    src = pymupdf.open()
    src.new_page()
    doc = EditableDocument(src.tobytes())
    face = FontCatalog.system().face(installed("Arial"), False, False)
    paras = [Para([Span("Title", face, 20)]), Para([]), Para([Span("Name: ", face, 11, word_spacing=80), Span("Rossi", face, 11)])]
    doc.add_text(0, paras, Frame(72, 300, 100))
    (block,) = doc.blocks(0)
    assert [p.text for p in block.paras] == ["Title", "Name: Rossi"]


def test_existing_numbers_are_not_reused():
    src = pymupdf.open(stream=_tagged())
    page = src[0]
    src.xref_set_key(page.xref, "StructParents", "null")  # like a page copied from another document
    assert add_text_box(src, page) == 3
    assert add_text_box(src, page) == 4


def test_an_unreadable_tree_is_left_alone():
    src = pymupdf.open(stream=_tagged())
    root = int(src.xref_get_key(src.pdf_catalog(), "StructTreeRoot")[1].split()[0])
    src.xref_set_key(root, "ParentTree", "<< /Nums [0 (odd)] >>")
    assert add_text_box(src, src[0]) is None
    assert src.xref_get_key(root, "ParentTree/Nums")[1].replace(" ", "") == "[0(odd)]"


def test_a_box_added_after_undoing_the_first_gets_its_own_number():
    src = pymupdf.open()
    src.new_page()
    doc = EditableDocument(src.tobytes())
    face = FontCatalog.system().face(installed("Arial"), False, False)
    for text in ROWS:
        doc.add_text(0, [Para([Span(text, face, 11)])], Frame(72, 300, 100))
        doc.undo()
    doc.redo()
    pdf = doc.doc
    numbers = [pdf.xref_get_key(x, "K")[1] for x in range(1, pdf.xref_length())
               if pdf.xref_get_key(x, "S")[1] == f"/{TEXT_BOX}"]
    assert sorted(numbers) == ["0", "1", "2"]
    assert _texts(doc) == [ROWS[2]]


@pytest.mark.parametrize("sizes", [(10, 20, 10), (10, 14, 10), (10, 10, 10)])
def test_lines_of_any_size_keep_their_baselines(sizes):
    src = pymupdf.open()
    src.new_page()
    doc = EditableDocument(src.tobytes())
    face = FontCatalog.system().face(installed("Arial"), False, False)
    spans = [Span("n" * (280 // size) + (BREAK if i < 2 else ""), face, size) for i, size in enumerate(sizes)]
    doc.add_text(0, [Para(spans)], Frame(72, 300, 100))
    baselines = [100, 100 + 1.2 * sizes[1], 100 + 1.2 * (sizes[1] + sizes[2])]
    for _ in range(2):
        (block,) = doc.blocks(0)
        assert [ln.baseline for ln in block.lines] == pytest.approx(baselines, abs=0.05)
        doc.replace_block(block, block.paras)


def test_a_tree_with_repeated_nodes_is_left_alone():
    src = pymupdf.open(stream=_tagged())
    root = int(src.xref_get_key(src.pdf_catalog(), "StructTreeRoot")[1].split()[0])
    node = _object(src, "<< /Nums [0 [null]] >>")
    for _ in range(3):
        node = _object(src, f"<< /Kids [{node} 0 R {node} 0 R] >>")
    src.xref_set_key(root, "ParentTree", f"{node} 0 R")
    assert add_text_box(src, src[0]) is None


@pytest.mark.parametrize("content, mcid", [
    (rb"BT (/MCID 1000) Tj (a \) (/MCID 1000) b) Tj ET", 0),
    (b"% /MCID 1000\n/P << /MCID 4 >> BDC EMC", 5),
    (b"/P << /ActualText (50% \\() /MCID 4 >> BDC EMC", 5),
    (b"BI /W 1 /H 1 /BPC 8 /CS /G ID ( EI /P << /MCID 4 >> BDC (a) Tj EMC", 5),
    (b"(open /P << /MCID 4 >> BDC EMC", 5),
])
def test_only_marked_content_takes_numbers(content, mcid):
    src = pymupdf.open()
    page = src.new_page()
    page.insert_text((72, 60), "x")
    src.update_stream(page.get_contents()[0], content)
    assert add_text_box(src, page) == mcid


@pytest.mark.parametrize("number", ["5000000", "9" * 5000])
def test_a_huge_number_leaves_the_document_alone(number):
    src = pymupdf.open()
    page = src.new_page()
    page.insert_text((72, 60), "x")
    src.update_stream(page.get_contents()[0], f"/P << /MCID {number} >> BDC EMC".encode())
    assert add_text_box(src, page) is None
    assert src.xref_get_key(src.pdf_catalog(), "StructTreeRoot")[0] == "null"
