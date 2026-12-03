"""Charts (beta): read from a PDF's drawing, opt-in, and never a reason for a document to fail."""
import json, os, re
from pathlib import Path

from conftest import FUGU
from fugu_ocr import charts
from test_cli import run

CHART = Path(__file__).parent / "data" / "bar_chart.pdf"  # matplotlib: four bars Q1-Q4, 120 340 275 410 printed on them


def test_the_bars_of_a_chart_are_read_with_their_labels_and_printed_values():
    (chart,) = charts.read(CHART, [1])[1]
    assert [(b["label"], b["printed"], b["agrees"]) for b in chart["bars"]] == [
        ("Q1", "120", True), ("Q2", "340", True), ("Q3", "275", True), ("Q4", "410", True)]


def test_a_page_that_takes_too_long_is_refused_not_waited_for():
    assert charts.read(CHART, [1], limit=0.001) == {1: [{"refused": "took too long"}]}


def test_a_file_the_chart_reader_cannot_open_gives_refusals_not_an_exception(tmp_path):
    (tmp_path / "bad.pdf").write_bytes(b"%PDF-1.4 not really")
    assert all("refused" in c[0] for c in charts.read(tmp_path / "bad.pdf", [1, 2]).values())


def test_no_pymupdf_in_the_chart_reader():
    """PyMuPDF is AGPL: the research copy could use it; the package must not."""
    here = Path(charts.__file__).parent
    assert [p.name for p in here.glob("*.py") if re.search(r"\bimport\s+(\w+\.)*(\w*mupdf\w*|fitz)\b", p.read_text(), re.I)] == []


def test_charts_option_adds_charts_and_changes_nothing_else(tmp_path):
    (tmp_path / "chart.pdf").write_bytes(CHART.read_bytes())
    plain = run(["chart.pdf", "--threads", "1", "--json", "plain.jsonl"], tmp_path, FUGU_OCR_GPU="none")
    with_charts = run(["chart.pdf", "--threads", "1", "--json", "charts.jsonl", "--charts"], tmp_path, FUGU_OCR_GPU="none")
    assert plain.returncode == with_charts.returncode == 0, with_charts.stderr
    stripped = re.sub(rb', "charts": \[.*\]\}$', b"}", (tmp_path / "charts.jsonl").read_bytes().rstrip(b"\n"))
    assert stripped + b"\n" == (tmp_path / "plain.jsonl").read_bytes()


def test_a_chart_timeout_does_not_fail_the_document(tmp_path):
    (tmp_path / "chart.pdf").write_bytes(CHART.read_bytes())
    done = run(["chart.pdf", "--threads", "1", "--json", "out.jsonl", "--charts"], tmp_path, FUGU_OCR_GPU="none", FUGU_OCR_CHART_SECONDS="0.001")
    record = json.loads((tmp_path / "out.jsonl").read_text())
    assert (done.returncode, record["charts"], "Q1" in record["text"]) == (0, [{"refused": "took too long"}], True), done.stderr


# matplotlib, no value axis, numbers printed on the parts without a sign. A stacked column (14.2 4.4 3.2 2.7 2.7 0.9 from
# nought), a floating bar (6.3) standing on the column's third boundary (21.8), and a bar of 21.8 from nought: that
# boundary is touched by three edges, the true base by two, so it passes for the base and the parts below it come out
# negative. The signs cannot be told from the drawing; their printed numbers say they are positive.
SHARED_EDGE = Path(__file__).parent / "data" / "stacked_shared_edge.pdf"
# matplotlib: four columns, two parts up from nought and two down, every number printed with its sign; with and without an axis
DIVERGING = Path(__file__).parent / "data" / "stacked_diverging.pdf"
DIVERGING_AXIS = Path(__file__).parent / "data" / "stacked_diverging_axis.pdf"
SIGNED = sorted([3, 2, -2, -1.5, 4.5, 1.5, -1, -2.5, 2.5, 3.5, -3, -1, 5, 1, -1.5, -0.5])


def test_stacked_parts_measured_against_their_printed_signs_are_refused_not_given_the_wrong_sign():
    assert [c.get("refused") for c in charts.read(SHARED_EDGE, [1])[1] if "bars" in c or "base line" in c.get("refused", "")] == [
        "the stacked bars' signs contradict their printed numbers: the base line is uncertain"]


def test_a_diverging_stack_with_signed_numbers_and_no_axis_is_read_with_its_signs():
    (chart,) = [c for c in charts.read(DIVERGING, [1])[1] if "bars" in c]
    assert (chart["scale"], sorted(b["value"] for b in chart["bars"]), chart["check"]) == ("printed values", SIGNED, [16, 16])


def test_a_diverging_stack_with_an_axis_is_read_with_its_signs():
    (chart,) = [c for c in charts.read(DIVERGING_AXIS, [1])[1] if "bars" in c]
    assert ([round(b["value"], 2) for b in sorted(chart["bars"], key=lambda b: b["value"])], chart["check"]) == (SIGNED, [16, 16])
