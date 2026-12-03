"""fugu-ocr app: the local page, its page pictures, and what keeps other websites out."""
import io, os, signal, subprocess, time, urllib.error, urllib.request

import pytest

from conftest import FUGU, READER, call, free_port
from pdfs import SAMPLE, make_pdf


def start_app(*options):
    port = free_port()
    proc = subprocess.Popen(FUGU + ["app", "--no-open", "--port", str(port), *options, *READER], stderr=subprocess.DEVNULL)
    base = f"http://127.0.0.1:{port}"
    for _ in range(600):
        try:
            urllib.request.urlopen(base + "/healthz", timeout=2)
            return proc, base
        except OSError:
            if proc.poll() is not None:
                raise RuntimeError("the app did not start")
            time.sleep(0.1)
    proc.kill()
    raise RuntimeError("the app did not answer /healthz within 60 s")


@pytest.fixture(scope="module")
def app():
    proc, base = start_app()
    yield base
    proc.terminate()
    proc.wait(120)


def get(base, path, headers=None):
    """(status, headers, body bytes)"""
    try:
        with urllib.request.urlopen(urllib.request.Request(base + path, headers=headers or {}), timeout=60) as r:
            return r.status, r.headers, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers, e.read()


def read(base, data):
    """The id of a document posted to the app, once it is read (or failed)."""
    _, queued = call(base, "POST", "/v1/documents", data, token=None)
    for _ in range(1200):
        _, body = call(base, "GET", f"/v1/documents/{queued['id']}", token=None)
        if body["status"] not in ("queued", "reading"):
            return queued["id"]
        time.sleep(0.05)
    raise AssertionError("still not read after 60 s")


@pytest.fixture(scope="module")
def sample(app):
    return read(app, make_pdf([SAMPLE]))


def test_the_page_names_the_reader_that_runs(app):
    _, _, page = get(app, "/")
    assert b"Quick path: small reader on the CPU" in page


def test_the_page_needs_nothing_from_another_site(app):
    import re
    _, _, page = get(app, "/")
    assert re.findall(r"""(?:src|href)=["'](?:https?:)?//[^"']+""", page.decode()) == []


def test_page_picture_is_a_jpeg_of_sane_size(app, sample):
    from PIL import Image
    _, _, body = get(app, f"/v1/documents/{sample}/pages/1.jpg")
    assert 400 <= Image.open(io.BytesIO(body)).width <= 2200


def test_page_picture_states_the_page_size_the_boxes_are_measured_in(app, sample):
    """Without it the page cannot place the line boxes on the picture."""
    _, headers, _ = get(app, f"/v1/documents/{sample}/pages/1.jpg")
    assert (headers["X-Page-Width"], headers["X-Page-Height"]) == ("612.00", "792.00")


def test_page_beyond_the_end_is_404(app, sample):
    status, _, _ = get(app, f"/v1/documents/{sample}/pages/2.jpg")
    assert status == 404


def test_first_picture_of_a_30_page_document_renders_that_page_only(app):
    """A 300-page report must open at once, with memory flat: pictures are made one page at a time, when asked for."""
    doc = read(app, make_pdf([[f"Page {i}", *SAMPLE] for i in range(30)]))
    before = call(app, "GET", "/healthz", token=None)[1]["pages_rendered"]
    get(app, f"/v1/documents/{doc}/pages/1.jpg")
    assert call(app, "GET", "/healthz", token=None)[1]["pages_rendered"] - before == 1


@pytest.mark.parametrize("header", [{"Origin": "http://evil.example"}, {"Sec-Fetch-Site": "cross-site"}])
def test_a_post_from_another_website_is_refused(app, header):
    status, _ = call(app, "POST", "/v1/documents", make_pdf([SAMPLE]), headers=header, token=None)
    assert status == 403


def test_a_post_from_the_apps_own_page_is_taken(app):
    headers = {"Origin": app, "Sec-Fetch-Site": "same-origin"}
    status, _ = call(app, "POST", "/v1/documents", make_pdf([SAMPLE]), headers=headers, token=None)
    assert status == 202


def test_a_request_under_another_host_name_is_refused(app, sample):
    """DNS rebinding: a website whose name resolves to 127.0.0.1 must not be able to read the documents."""
    status, _, _ = get(app, f"/v1/documents/{sample}", headers={"Host": "evil.example"})
    assert status == 403


def test_a_png_is_read(app, tmp_path):
    import pypdfium2
    pdf = pypdfium2.PdfDocument(make_pdf([SAMPLE]))
    png = io.BytesIO()
    pdf[0].render(scale=200 / 72).to_pil().save(png, "PNG", dpi=(200, 200))
    pdf.close()
    doc = read(app, png.getvalue())
    _, body = call(app, "GET", f"/v1/documents/{doc}", token=None)
    assert "Revenue" in body["pages"][0]["text"], body


def test_the_app_refuses_an_address_other_machines_can_reach():
    done = subprocess.run(FUGU + ["app", "--no-open", "--host", "0.0.0.0", "--port", "0"], capture_output=True, text=True, timeout=60)
    assert done.returncode != 0 and "this machine only" in done.stderr


def test_ctrl_c_stops_the_reader_process_too(tmp_path):
    spool = tmp_path / "spool"
    proc, _ = start_app("--spool", str(spool))
    ps = lambda: [l for l in subprocess.run(["ps", "-axww", "-o", "command"], capture_output=True, text=True).stdout.splitlines() if str(spool) in l]
    if not ps():
        raise RuntimeError("the reader process is not visible to ps, so this test cannot tell whether it stopped")
    proc.send_signal(signal.SIGINT)
    proc.wait(120)
    assert ps() == []


def test_a_document_its_pdf_and_its_pictures_are_deleted_after_keep_hours(tmp_path):
    """Uploaded statements must not stay on disk past the time the app states, whether they were read or failed."""
    spool = tmp_path / "spool"
    proc, base = start_app("--spool", str(spool), "--keep-hours", str(1 / 3600))  # one second
    try:
        good, bad = read(base, make_pdf([SAMPLE])), read(base, b"%PDF-1.4 this is not a PDF")
        get(base, f"/v1/documents/{good}/pages/1.jpg")
        for _ in range(100):
            left = [p.name for p in spool.rglob("*") if p.name.startswith((good, bad))]
            if not left:
                break
            time.sleep(0.1)
    finally:
        proc.terminate()
        proc.wait(120)
    assert left == []


def test_a_page_record_has_no_charts_unless_asked(app):
    """The JSON of the API stays what the reader wrote; charts=true is opt-in."""
    doc = read(app, open(os.path.join(os.path.dirname(__file__), "data", "bar_chart.pdf"), "rb").read())
    _, record = call(app, "GET", f"/v1/documents/{doc}/pages/1", token=None)
    assert "charts" not in record


def test_charts_true_adds_the_charts_before_the_document_is_done(app):
    _, queued = call(app, "POST", "/v1/documents?charts=true", open(os.path.join(os.path.dirname(__file__), "data", "bar_chart.pdf"), "rb").read(), token=None)
    for _ in range(1200):
        _, body = call(app, "GET", f"/v1/documents/{queued['id']}", token=None)
        if body["status"] not in ("queued", "reading"):
            break
        time.sleep(0.05)
    assert [len(c["bars"]) for c in body["pages"][0]["charts"]] == [4]


def test_layout_is_refused_on_the_quick_path(app, sample):
    """The page shows the Layout switch disabled from this, and the API says why instead of starting a reader that cannot run."""
    status, body = call(app, "POST", f"/v1/documents/{sample}/layout", b"", token=None)
    assert (status, call(app, "GET", "/v1/documents", token=None)[1]["layout"]) == (400, False), body
