from pdfedit.layout import rebuild, split_line
from pdfedit.model import Line, Paragraph, Rule, Word


def _line(words, y, h=30, par=0):
    ws = [Word(t, (x, y, x + w, y + h), 95) for t, x, w in words]
    return Line(ws, (ws[0].box[0], y, ws[-1].box[2], y + h), baseline=y + h - 6, ocr_par=par)


def _text(par):
    return " ".join(w.text for ln in par.lines for w in ln.words)


def test_split_line_at_column_gutter():
    ln = _line([("left", 0, 80), ("col", 92, 60), ("right", 400, 90), ("col", 502, 60)], 0)
    parts = split_line(ln)
    assert [[w.text for w in p.words] for p in parts] == [["left", "col"], ["right", "col"]]
    assert all(p.split for p in parts)


def test_merged_columns_are_read_column_by_column():
    rows = [_line([(f"a{i}", 0, 80), (f"b{i}", 92, 80), (f"c{i}", 400, 80), (f"d{i}", 492, 80)], i * 40, par=i)
            for i in range(3)]
    pars = rebuild([Paragraph(rows, (0, 0, 572, 110))], [])
    assert [_text(p) for p in pars] == ["a0 b0 a1 b1 a2 b2", "c0 d0 c1 d1 c2 d2"]


def test_paragraph_gap_and_rules_split_blocks():
    lines = [_line([("one", 0, 80)], 0), _line([("two", 0, 80)], 40),
             _line([("three", 0, 80)], 140),  # paragraph spacing
             _line([("four", 0, 80)], 180)]
    pars = rebuild([Paragraph(lines, (0, 0, 80, 210))], [Rule(0, 175, 300, 175, 2, (0, 0, 0))])
    assert [_text(p) for p in pars] == ["one two", "three", "four"]
