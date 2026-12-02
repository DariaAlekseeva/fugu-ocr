import json, os, signal, subprocess, time
from concurrent.futures import ThreadPoolExecutor

import pytest

from conftest import FUGU, MAX_MB, READER, call, start_server
from pdfs import SAMPLE, make_pdf


def wait_done(base, doc):
    for _ in range(1200):
        status, body = call(base, "GET", f"/v1/documents/{doc}")
        if status != 200 or body["status"] not in ("queued", "reading"):
            return status, body
        time.sleep(0.05)
    raise AssertionError("still queued after 60 s")


def test_http_pages_equal_the_command_lines_json(server, pdf_bytes, tmp_path):
    (tmp_path / "statement.pdf").write_bytes(pdf_bytes)
    subprocess.run(FUGU + ["statement.pdf", *READER, "--json", "out.jsonl"], cwd=tmp_path, check=True, capture_output=True)
    expected = [json.loads(line) for line in (tmp_path / "out.jsonl").read_text().splitlines()]
    _, body = call(server, "POST", "/v1/read", pdf_bytes)
    assert body["pages"] == expected


def test_queued_document_becomes_done(server, pdf_bytes):
    _, queued = call(server, "POST", "/v1/documents", pdf_bytes)
    _, body = wait_done(server, queued["id"])
    assert body["status"] == "done"


def test_corrupt_pdf_is_reported_failed_with_the_cause(server):
    _, queued = call(server, "POST", "/v1/documents", b"%PDF-1.4 this is not a PDF")
    _, body = wait_done(server, queued["id"])
    assert (body["status"], "cannot open" in body["error"]) == ("failed", True)


def test_server_still_reads_after_a_corrupt_pdf(server, pdf_bytes):
    call(server, "POST", "/v1/read", b"%PDF-1.4 this is not a PDF")
    status, _ = call(server, "POST", "/v1/read", pdf_bytes)
    assert status == 200


@pytest.mark.parametrize("header", [{}, {"Authorization": "Bearer wrong"}, {"Authorization": "test-token"}])
@pytest.mark.parametrize("method, path", [("POST", "/v1/documents"), ("POST", "/v1/read"), ("GET", "/v1/documents/" + "0" * 32)])
def test_request_without_the_token_is_refused(server, pdf_bytes, header, method, path):
    status, _ = call(server, method, path, pdf_bytes if method == "POST" else None, headers=header, token=None)
    assert status == 401


def test_body_over_the_limit_is_refused(server):
    status, _ = call(server, "POST", "/v1/documents", b"%PDF-" + b"0" * int(MAX_MB * 1e6))
    assert status == 413


def test_two_uploads_with_the_same_file_name_are_both_read(server, pdf_bytes):
    boundary = "xxBOUNDARYxx"
    body = (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="../statement.pdf"\r\n'
            "Content-Type: application/pdf\r\n\r\n").encode() + pdf_bytes + f"\r\n--{boundary}--\r\n".encode()
    post = lambda _: call(server, "POST", "/v1/read", body, headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(post, range(2)))
    assert [(status, r["status"]) for status, r in results] == [(200, "done")] * 2


def test_unknown_document_id_is_404(server):
    status, _ = call(server, "GET", "/v1/documents/" + "f" * 32)
    assert status == 404


def test_sigterm_stops_the_reader_process_too(tmp_path):
    spool = tmp_path / "spool"
    proc, _ = start_server("--spool", str(spool))
    if str(spool) not in subprocess.run(["ps", "-axww", "-o", "command"], capture_output=True, text=True).stdout:
        raise RuntimeError("the reader process is not visible to ps, so this test cannot tell whether it stopped")
    proc.send_signal(signal.SIGTERM)
    proc.wait(120)
    readers = [line for line in subprocess.run(["ps", "-axww", "-o", "command"], capture_output=True, text=True).stdout.splitlines() if str(spool) in line]
    assert readers == []


def test_public_address_without_a_token_is_refused():
    env = {k: v for k, v in os.environ.items() if k != "FUGU_OCR_TOKEN"}
    done = subprocess.run(FUGU + ["serve", "--host", "0.0.0.0", "--port", "0"], env=env, capture_output=True, text=True, timeout=60)
    assert done.returncode != 0 and "without a token" in done.stderr


def test_a_document_the_reader_has_taken_is_reported_as_reading(server):
    """A client that shows progress must be able to tell waiting in the queue from being read."""
    _, queued = call(server, "POST", "/v1/documents", make_pdf([SAMPLE] * 6))
    seen = set()
    for _ in range(3000):
        _, body = call(server, "GET", f"/v1/documents/{queued['id']}")
        seen.add(body["status"])
        if body["status"] in ("done", "failed"):
            break
        time.sleep(0.02)
    assert "reading" in seen


def test_the_api_description_is_served_without_a_token(server):
    import urllib.request
    from fugu_ocr import server as module
    with urllib.request.urlopen(server + "/openapi.yaml", timeout=30) as r:
        served = r.read()
    assert served == (module.HERE / "openapi.yaml").read_bytes()


def test_the_docs_page_needs_nothing_from_another_site(server):
    import re, urllib.request
    with urllib.request.urlopen(server + "/docs", timeout=30) as r:
        page = r.read().decode()
    assert re.findall(r"""(?:src|href)=["'](?:https?:)?//[^"']+""", page) == []
