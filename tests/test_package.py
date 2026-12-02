import functools, hashlib, http.server, os, subprocess, threading
from pathlib import Path

import pytest

from conftest import FUGU
from fugu_ocr import weights


def test_vendored_reader_is_byte_identical_to_the_release():
    """Editing a file under _reader/ would silently void the release's own checks."""
    sums = dict(reversed(line.split(None, 1)) for line in (weights.READER_DIR / "SHA256SUMS").read_text().splitlines())
    changed = [name for name, digest in sums.items() if hashlib.sha256((weights.READER_DIR / name.strip()).read_bytes()).hexdigest() != digest]
    assert changed == []


@pytest.fixture
def weight_host(tmp_path):
    """A local web server that stands in for the model repository; yields (folder it serves, its URL)."""
    root = tmp_path / "host"
    (root / "weights").mkdir(parents=True)
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(root))
    handler.log_message = lambda *a: None
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield root, f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def fetch_small(tmp_path, url):
    env = {k: v for k, v in os.environ.items() if k != "FUGU_OCR_WEIGHTS"}
    env.update(FUGU_OCR_HOME=str(tmp_path / "home"), FUGU_OCR_WEIGHTS_URL=url)
    return subprocess.run(FUGU + ["weights", "--reader", "small"], env=env, capture_output=True, text=True)


def small_reader_files():
    source = os.environ.get("FUGU_OCR_WEIGHTS")
    if not source:
        pytest.skip("needs FUGU_OCR_WEIGHTS=<folder> as the source of the files to serve")
    return [Path(source) / Path(n).name for n in weights.needed(["--reader", "strip", "--device", "cpu"])]


def test_downloaded_weights_read_a_pdf(tmp_path, weight_host):
    """The path every new user takes: nothing cached, no local folder, weights fetched and then used by the reader."""
    from pdfs import SAMPLE, make_pdf
    root, url = weight_host
    for f in small_reader_files():
        os.symlink(f, root / "weights" / f.name)
    (tmp_path / "statement.pdf").write_bytes(make_pdf([SAMPLE]))
    env = {k: v for k, v in os.environ.items() if k != "FUGU_OCR_WEIGHTS"}
    env.update(FUGU_OCR_HOME=str(tmp_path / "home"), FUGU_OCR_WEIGHTS_URL=url)
    done = subprocess.run(FUGU + ["quick", "statement.pdf", "--threads", "1"], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert "Revenue 4,124,501" in done.stdout, done.stderr


def test_download_with_a_wrong_sha256_is_refused(tmp_path, weight_host):
    root, url = weight_host
    for f in small_reader_files():
        (root / "weights" / f.name).write_bytes(b"not the weights")
    done = fetch_small(tmp_path, url)
    assert done.returncode != 0 and "sha256" in done.stderr


def test_a_refused_download_leaves_nothing_in_the_cache(tmp_path, weight_host):
    root, url = weight_host
    for f in small_reader_files():
        (root / "weights" / f.name).write_bytes(b"not the weights")
    fetch_small(tmp_path, url)
    assert list((tmp_path / "home" / "blobs").iterdir()) == []


def test_quick_says_for_each_page_which_path_it_took(tmp_path):
    """quick trusts the PDF's own text on some pages; a reader of the output must be able to tell which."""
    if not weights.RELEASE["text_layer"]:
        pytest.skip("this build has no --text-layer")
    import json
    from pdfs import SAMPLE, make_pdf
    (tmp_path / "two.pdf").write_bytes(make_pdf([SAMPLE, SAMPLE]))
    subprocess.run(FUGU + ["quick", "two.pdf", "--threads", "1", "--json", "out.jsonl"], cwd=tmp_path, check=True, capture_output=True)
    paths = [json.loads(line).get("path") for line in (tmp_path / "out.jsonl").read_text().splitlines()]
    assert paths == ["text_layer", "text_layer"]
