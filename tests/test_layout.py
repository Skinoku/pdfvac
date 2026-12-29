from pdfedit.layout import rebuild, split_line, split_rows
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


def test_stacked_rows_read_as_one_line_are_separated():
    words = [Word("Aircraft:", (10, 10, 90, 30), 90), Word("Aeromobile:", (10, 40, 120, 60), 90), Word(",", (91, 26, 94, 34), 90)]
    rows = split_rows(Line(words, (10, 10, 120, 60)))
    assert [[w.text for w in r.words] for r in rows] == [["Aircraft:", ","], ["Aeromobile:"]]


def test_tall_word_does_not_glue_two_rows():
    words = [Word("Skill", (10, 10, 60, 30), 90), Word("test", (70, 10, 110, 30), 90), Word("Dettagli", (10, 40, 90, 60), 90),
             Word("dello", (100, 40, 150, 60), 90), Word("TBA", (200, 5, 300, 65), 60)]
    rows = split_rows(Line(words, (10, 5, 300, 65)))
    assert [[w.text for w in r.words] for r in rows] == [["Skill", "test", "TBA"], ["Dettagli", "dello"]]


def test_skewed_line_across_two_columns_stays_one_row():
    words = [Word("per", (654, 653, 714, 684), 92), Word("tre", (914, 648, 966, 676), 91),
             Word("anni,", (980, 645, 1067, 682), 92), Word("the", (1456, 631, 1513, 664), 92),
             Word("shapes", (1686, 631, 1809, 673), 92), Word("and", (1822, 631, 1888, 664), 92)]
    assert len(split_rows(Line(words, (654, 631, 1888, 684)))) == 1


def test_only_staggered_cells_of_a_table_row_are_split():
    ln = _line([("16-feb-18", 0, 100), ("ROSSI", 200, 100), ("14:50", 400, 100), ("75", 600, 40)], 0)
    assert len(split_line(ln)) == 1
    for w in ln.words[2:]:
        w.box = (w.box[0], 18, w.box[2], 48)
    assert [[w.text for w in p.words] for p in split_line(ln)] == [["16-feb-18", "ROSSI"], ["14:50", "75"]]


def test_rows_of_a_cell_are_not_joined_by_the_cell_beside_it():
    words = [Word("30", (0, 20, 40, 50), 95), Word("Functional", (300, 0, 480, 30), 95), Word("C.S.", (350, 40, 420, 70), 95)]
    pars = rebuild([Paragraph([Line(words, (0, 0, 480, 70), baseline=30)], (0, 0, 480, 70))], [])
    lines = [[w.text for w in ln.words] for p in pars for ln in p.lines]
    assert sorted(lines) == [["30"], ["C.S."], ["Functional"]]


def test_a_piece_of_the_rule_between_cells_does_not_join_them():
    words = [Word("4", (0, 0, 20, 30), 95), Word("days", (80, 0, 160, 30), 95), Word("I", (190, 10, 192, 40), 60),
             Word("NAV", (320, 22, 400, 52), 95)]
    parts = split_line(Line(words, (0, 0, 400, 52)))
    assert [[w.text for w in p.words] for p in parts] == [["4", "days", "I"], ["NAV"]]
