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
