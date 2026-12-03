"""What the command decides and adds on its own: the reader choice, --html, demo, progress, and the Python function."""
import importlib.util, json, os, pty, re, subprocess, threading

import pytest

from conftest import FUGU
from fugu_ocr import weights
from pdfs import SAMPLE, make_pdf


TORCH = importlib.util.find_spec("torch") is not None  # the full extra is installed


def have(names):
    local = os.environ.get("FUGU_OCR_WEIGHTS")
    return all(os.path.isfile(os.path.join(local, os.path.basename(n))) if local else (weights.home() / "blobs" / weights.WEIGHTS[n]["sha256"]).is_file() for n in names)


def run(args, cwd, **env):
    return subprocess.run(FUGU + args, cwd=cwd, env={**os.environ, **env}, capture_output=True, text=True)


@pytest.fixture(scope="module")
def no_gpu(tmp_path_factory):
    """`fugu-ocr statement.pdf` on a machine without a GPU, nothing chosen by the user."""
    tmp = tmp_path_factory.mktemp("no_gpu")
    (tmp / "statement.pdf").write_bytes(make_pdf([SAMPLE]))
    return run(["statement.pdf", "--threads", "1", "--json", "out.jsonl", "--html", "out.html"], tmp, FUGU_OCR_GPU="none"), tmp


def test_without_a_gpu_the_quick_path_is_chosen(no_gpu):
    done, tmp = no_gpu
    if not weights.RELEASE["text_layer"]:
        pytest.skip("this build has no --text-layer, so the output cannot show which path ran")
    assert json.loads((tmp / "out.jsonl").read_text().splitlines()[0]).get("path") == "text_layer", done.stderr


def test_the_choice_is_announced_in_one_line(no_gpu):
    done, _ = no_gpu
    assert len([line for line in done.stderr.splitlines() if line.startswith("fugu-ocr:") and "quick path" in line]) == 1, done.stderr


def test_html_view_carries_the_boxes_of_the_json(no_gpu):
    """The view is only worth having if its boxes are the reader's boxes."""
    _, tmp = no_gpu
    record = json.loads((tmp / "out.jsonl").read_text().splitlines()[0])
    data = json.loads(re.search(r'<script type="application/json">(.*?)</script>', (tmp / "out.html").read_text(), re.S)[1])
    assert [l["box"] for l in data["lines"]] == [l["box"] for l in record["lines"] if l.get("text")]


def test_html_view_loads_nothing_from_another_site(no_gpu):
    _, tmp = no_gpu
    assert re.findall(r"""(?:src|href)=["'](?!data:|#)[^"']+""", (tmp / "out.html").read_text()) == []


@pytest.fixture(scope="module")
def full_on_cpu(tmp_path_factory):
    if not TORCH or not have(weights.needed([])):
        pytest.skip("the full reader (the full extra and its weights) is not here")
    tmp = tmp_path_factory.mktemp("full_on_cpu")
    (tmp / "statement.pdf").write_bytes(make_pdf([SAMPLE[:2]]))
    return run(["statement.pdf", "--reader", "full", "--device", "cpu", "--threads", "2", "--json", "out.jsonl"], tmp), tmp


def test_an_explicit_full_reader_on_a_cpu_is_honoured(full_on_cpu):
    done, tmp = full_on_cpu
    assert "chars" in json.loads((tmp / "out.jsonl").read_text().splitlines()[0]), done.stderr


def test_the_full_reader_on_a_cpu_comes_with_a_warning_about_its_speed(full_on_cpu):
    done, _ = full_on_cpu
    assert "about 11 s a page" in done.stderr


def test_demo_reads_the_bundled_statement(tmp_path):
    done = run(["demo", "--no-open", "--threads", "1"], tmp_path, FUGU_OCR_GPU="none")
    assert "Larkspur & Vane Holdings plc" in done.stdout, done.stderr


def test_demo_leaves_the_html_view_it_names(tmp_path):
    done = run(["demo", "--no-open", "--threads", "1"], tmp_path, FUGU_OCR_GPU="none")
    path = done.stdout.strip().splitlines()[-1].rsplit(": ", 1)[-1]
    try:
        assert os.path.getsize(path) > 10_000
    finally:
        if path.endswith(".html") and os.path.exists(path):
            os.unlink(path)


def three_pages(tmp_path):
    (tmp_path / "three.pdf").write_bytes(make_pdf([SAMPLE] * 3))
    return FUGU + ["three.pdf", "--reader", "small", "--device", "cpu", "--threads", "1"]


def test_no_progress_line_when_stderr_is_not_a_terminal(tmp_path):
    done = subprocess.run(three_pages(tmp_path), cwd=tmp_path, capture_output=True)
    assert b"\r" not in done.stderr


def test_progress_line_on_a_terminal_counts_the_pages(tmp_path):
    master, slave = pty.openpty()
    proc = subprocess.Popen(three_pages(tmp_path), cwd=tmp_path, stdout=subprocess.DEVNULL, stderr=slave)
    os.close(slave)
    seen = []

    def drain():
        try:
            while chunk := os.read(master, 65536):
                seen.append(chunk)
        except OSError:
            pass
    thread = threading.Thread(target=drain, daemon=True)
    thread.start(); proc.wait(120); thread.join(5)
    assert b"page 3/3" in b"".join(seen)


def test_progress_keeps_standard_output_as_the_reader_wrote_it(tmp_path):
    """The progress line needs the reader's output piped through this process; it must arrive unchanged."""
    command = three_pages(tmp_path)
    plain = subprocess.run(command, cwd=tmp_path, capture_output=True).stdout
    master, slave = pty.openpty()
    threading.Thread(target=lambda: [None for _ in iter(lambda: _read(master), b"")], daemon=True).start()
    piped = subprocess.run(command, cwd=tmp_path, stdout=subprocess.PIPE, stderr=slave).stdout
    os.close(slave)
    strip = lambda out: re.sub(rb"render \d+ ms, read \d+ ms", b"", out)
    assert strip(piped) == strip(plain)


def _read(fd):
    try:
        return os.read(fd, 65536)
    except OSError:
        return b""


def test_python_read_returns_the_page_records(tmp_path):
    import fugu_ocr
    (tmp_path / "statement.pdf").write_bytes(make_pdf([SAMPLE]))
    pages = fugu_ocr.read(tmp_path / "statement.pdf", reader="quick", threads=1)
    assert [(p["page"], "Revenue 4,124,501" in p["text"]) for p in pages] == [(1, True)]


def test_markdown_table_keeps_a_label_and_its_amounts_in_one_row():
    """The reader lists a table's cells one per line; in a statement the amount must stay with its label."""
    from fugu_ocr import markdown
    cell = lambda text, x0, y0, x1: {"text": text, "box": [x0, y0, x1, y0 + 10]}
    lines = [cell("Revenue", 72, 100, 110), cell("Cost of sales", 72, 118, 130), cell("48,216.4", 400, 100.5, 440),
             cell("(29,871.0)", 395, 118.4, 440), cell("44,903.7", 500, 99.8, 540), cell("(28,140.2)", 495, 118, 540)]
    record = {"page": 1, "text": "", "lines": lines, "blocks": [{"label": "Table", "conf": 1.0, "box": [72, 100, 540, 128], "lines": list(range(6))}]}
    assert markdown.page(record).splitlines() == ["| Revenue | 48,216.4 | 44,903.7 |", "| --- | --- | --- |", "| Cost of sales | (29,871.0) | (28,140.2) |"]


@pytest.fixture(scope="module")
def full_without_torch(tmp_path_factory):
    if TORCH:
        pytest.skip("PyTorch is installed here; this is about the base install")
    tmp = tmp_path_factory.mktemp("full_without_torch")
    (tmp / "statement.pdf").write_bytes(make_pdf([SAMPLE]))
    return run(["statement.pdf", "--reader", "full"], tmp)


def test_base_install_refuses_the_full_reader(full_without_torch):
    assert full_without_torch.returncode != 0


def test_base_install_names_the_extra_in_one_line_when_asked_for_the_full_reader(full_without_torch):
    """A new user who asks for the full reader must learn what to install, not read a traceback."""
    assert (full_without_torch.stderr.count("\n"), "fugu-ocr[full]" in full_without_torch.stderr) == (1, True), full_without_torch.stderr


def test_base_install_says_how_to_get_the_full_reader_when_it_picks_the_quick_path(no_gpu):
    if TORCH:
        pytest.skip("PyTorch is installed here; this is about the base install")
    assert "fugu-ocr[full]" in no_gpu[0].stderr
