import sys
from pathlib import Path

import pytest
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.platypus import SimpleDocTemplate, Table as RL, TableStyle

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]
from lookup_eval import right  # noqa: E402
from tablerag.extract import extract_pdf  # noqa: E402
from tablerag.index import row_text  # noqa: E402
from tablerag.lookup import number  # noqa: E402


def draw(path, rows, xs, top=700, caption=None, prose=()):
    c = canvas.Canvas(str(path), pagesize=A4)
    c.setFont("Helvetica", 10)
    if caption:
        c.drawString(60, top + 24, caption)
    for i, r in enumerate(rows):
        for x, v in zip(xs, r):
            c.drawString(x, top - 14 * i, v)
    for i, l in enumerate(prose):
        c.drawString(60, top - 14 * len(rows) - 50 - 13 * i, l)
    c.save()


def test_table_without_lines(tmp_path):
    f = tmp_path / "a.pdf"
    draw(f, [["Region", "2023", "2024"], ["Otago", "120", "135"], ["Waikato", "310", "298"], ["Total", "430", "433"]],
         [60, 200, 280], caption="Table 1. Farms by region",
         prose=["This paragraph of ordinary text sits below the table and should stay prose, not cells."] * 4)
    r = extract_pdf(f, "a")
    assert len(r["tables"]) == 1
    t = r["tables"][0]
    assert t.caption == "Table 1. Farms by region"
    assert t.headers == ["Region", "2023", "2024"]
    assert t.rows[1] == {"label": "Waikato", "group": "", "values": ["310", "298"]}
    assert "ordinary text" in r["prose"][0] and "Waikato" not in r["prose"][0]


def test_header_over_two_columns(tmp_path):
    f = tmp_path / "b.pdf"
    rows = [["Item", "2023", "", "2024", ""], ["", "No.", "Share", "No.", "Share"],
            ["Apples", "10", "50%", "12", "40%"], ["Pears", "10", "50%", "18", "60%"]]
    RLt = RL(rows, colWidths=80)
    RLt.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.black), ("SPAN", (1, 0), (2, 0)), ("SPAN", (3, 0), (4, 0))]))
    SimpleDocTemplate(str(f)).build([RLt])
    t = extract_pdf(f, "b")["tables"][0]
    assert t.route == "ruled"
    assert t.headers[1:] == ["2023 > No.", "2023 > Share", "2024 > No.", "2024 > Share"]
    d = t.to_dict()
    assert row_text(d, d["rows"][1]) == "Pears | 2023 No. = 10; 2023 Share = 50%; 2024 No. = 18; 2024 Share = 60%"


def test_prose_is_not_a_table(tmp_path):
    f = tmp_path / "c.pdf"
    draw(f, [["The council met on Tuesday to discuss the budget and", "Residents spoke for an hour about the new library and"],
             ["agreed that the draft should go out for comment before", "asked whether the opening hours would change over the"]] * 6, [40, 310])
    assert extract_pdf(f, "c")["tables"] == []


@pytest.mark.parametrize("s,v", [("$1,314,000", 1314000), ("(4.7)", 4.7), ("12.4*", 12.4), ("*–0.5", -0.5), ("10 000", 10000), ("NA", None), ("—", None)])
def test_number(s, v):
    assert number(s) == v


def test_grading_needs_the_whole_value():
    assert right("The answer is 23%.", ["23%"]) and right("1029", ["1,029"])
    assert not right("230", ["23"]) and not right("1.23", ["23"]) and not right("23.5", ["23"])
