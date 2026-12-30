"""Adds text boxes to a PDF's structure tree, which is what keeps neighbouring texts apart when it is read back."""
from __future__ import annotations

import re
from typing import Iterator

import pymupdf

from .writer import _new_object, resources_dict

_MCID = re.compile(r"/MCID\s+(\d{1,9})")
_STRING = r"\((?:[^\\()]|\\.)*\)"
for _ in range(3):  # parentheses inside strings
    _STRING = rf"\((?:[^\\()]|\\.|{_STRING})*\)"
# a stray parenthesis in an inline image must not hide the numbers after it
_NOT_CODE = re.compile(rf"{_STRING}|%[^\r\n]*|(?<![/\w])ID\s.*?(?:\sEI\b|\Z)", re.S)
_REF = re.compile(r"(\d+) \d+ R\b")
_ENTRY = re.compile(r"\s*(\d+)\s*(\[[^\[\]]*\]|\d+ \d+ R\b|null)")
TEXT_BOX = "PdfeditBox"  # the tag of what the editor writes; other programs see a P
MAX_DEPTH = 20
MAX_MCID = 20_000  # the parent tree lists every number up to the one used


def _own(doc: pymupdf.Document, xref: int, key: str, default: str) -> int:
    """The object under the key, made indirect or created when needed."""
    kind, val = doc.xref_get_key(xref, key)
    if kind == "xref":
        return int(val.split()[0])
    new = _new_object(doc, val if kind == "dict" else default)
    doc.xref_set_key(xref, key, f"{new} 0 R")
    return new


def _append(doc: pymupdf.Document, xref: int, key: str, item: str) -> None:
    """Adds to a value that may be missing, single, an array, or a reference to an array."""
    kind, val = doc.xref_get_key(xref, key)
    if kind == "xref":
        target = int(val.split()[0])
        content = doc.xref_object(target, compressed=True).strip()
        if content.startswith("["):
            doc.update_object(target, f"{content[:-1]} {item}]")
            return
    old = "" if kind == "null" else val.strip()[1:-1] if kind == "array" else val
    doc.xref_set_key(xref, key, f"[{old} {item}]")


def _leaves(doc: pymupdf.Document, xref: int, seen: set[int], depth: int = 0) -> Iterator[tuple[int, dict[int, str]]]:
    """The nodes of a number tree that hold entries. Raises ValueError when they can't be read."""
    def array(key: str) -> str:
        kind, val = doc.xref_get_key(xref, key)
        return doc.xref_object(int(val.split()[0]), compressed=True) if kind == "xref" else val if kind == "array" else ""

    if depth > MAX_DEPTH or xref in seen:
        raise ValueError("number tree too deep or with repeated nodes")
    seen.add(xref)
    if nums := array("Nums").strip()[1:-1]:
        if _ENTRY.sub("", nums).strip():
            raise ValueError("unexpected number tree")
        yield xref, {int(k): v for k, v in _ENTRY.findall(nums)}
    for kid in _REF.findall(array("Kids")):
        yield from _leaves(doc, int(kid), seen, depth + 1)


def _first_free(doc: pymupdf.Document, page: pymupdf.Page) -> int:
    """The first marked-content number the page doesn't use."""
    res, prefix = resources_dict(doc, page.xref)
    kind, props = doc.xref_get_key(res, prefix + "Properties")
    if kind == "xref":
        props = doc.xref_object(int(props.split()[0]), compressed=True)
    texts = [page.read_contents().decode("latin-1"), props,
             *(doc.xref_object(int(x), compressed=True) for x in _REF.findall(props))]
    return max((int(n) for text in texts for n in _MCID.findall(_NOT_CODE.sub(" ", text))), default=-1) + 1


def _left_by_undo(doc: pymupdf.Document, page: pymupdf.Page, entries: dict[int, str]) -> int | None:
    """The page's key in the parent tree, which undoing its first text box took from the page but not from the tree."""
    for key, value in entries.items():
        if value.endswith("R"):
            value = doc.xref_object(int(value.split()[0]), compressed=True).strip()
        ref = _REF.search(value) if value.startswith("[") else None
        if ref and doc.xref_get_key(int(ref[1]), "S")[1] == f"/{TEXT_BOX}" \
                and doc.xref_get_key(int(ref[1]), "Pg")[1] == f"{page.xref} 0 R":
            return key
    return None


def add_text_box(doc: pymupdf.Document, page: pymupdf.Page) -> int | None:
    """Registers a new text box and returns its MCID, None when the document's structure can't be extended.

    Undoing an edit leaves its number taken, so that redoing it finds its box again."""
    mcid = _first_free(doc, page)
    if mcid > MAX_MCID:
        return None
    root = _own(doc, doc.pdf_catalog(), "StructTreeRoot", "<< /Type /StructTreeRoot >>")
    tree = _own(doc, root, "ParentTree", "<< /Nums [] >>")
    try:
        leaves = list(_leaves(doc, tree, set()))
    except ValueError:
        return None
    kind, val = doc.xref_get_key(page.xref, "StructParents")
    key = int(val) if kind == "int" else None
    if not any(key in e for _, e in leaves):
        key = next((k for _, e in leaves if (k := _left_by_undo(doc, page, e)) is not None), None)
        if key is not None:
            doc.xref_set_key(page.xref, "StructParents", str(key))
    leaf, entries = next(((x, e) for x, e in leaves if key in e), (0, {}))
    value = entries.get(key, "null")
    parents = doc.xref_object(int(value.split()[0]), compressed=True) if value.endswith("R") else value
    if not parents.strip().startswith("["):
        leaf, parents = 0, "[]"
    listed = re.findall(r"\d+ \d+ R\b|null", parents)
    mcid = max(mcid, len(listed))

    doc.xref_set_key(_own(doc, root, "RoleMap", "<< >>"), TEXT_BOX, "/P")
    top_kind, top = doc.xref_get_key(root, "K")
    holder = int(top.split()[0]) if top_kind == "xref" else 0
    if top_kind == "null":
        holder = _new_object(doc, f"<< /Type /StructElem /S /Document /P {root} 0 R >>")
        doc.xref_set_key(root, "K", f"{holder} 0 R")
    elif not holder or doc.xref_get_key(holder, "S")[1] != "/Document":
        holder = root
    elem = _new_object(doc, f"<< /Type /StructElem /S /{TEXT_BOX} /P {holder} 0 R /Pg {page.xref} 0 R /K {mcid} >>")
    _append(doc, holder, "K", f"{elem} 0 R")

    listed = f"[{' '.join([*listed, *['null'] * (mcid - len(listed)), f'{elem} 0 R'])}]"
    if leaf and value.endswith("R"):
        doc.update_object(int(value.split()[0]), listed)
    elif leaf:
        entries[key] = listed
        doc.xref_set_key(leaf, "Nums", f"[{' '.join(f'{k} {v}' for k, v in entries.items())}]")
    else:
        kind, val = doc.xref_get_key(root, "ParentTreeNextKey")
        key = max([int(val) if kind == "int" else 0, *(k + 1 for _, e in leaves for k in e)])
        if doc.xref_get_key(tree, "Kids")[0] != "null":
            new = _new_object(doc, f"<< /Limits [{key} {key}] /Nums [{key} {listed}] >>")
            _append(doc, tree, "Kids", f"{new} 0 R")
        else:
            _append(doc, tree, "Nums", f"{key} {listed}")
        doc.xref_set_key(root, "ParentTreeNextKey", str(key + 1))
        doc.xref_set_key(page.xref, "StructParents", str(key))
    return mcid
