"""The tests run the real command and the real server as processes, with the small reader on one CPU thread.

They need the weights: either FUGU_OCR_WEIGHTS=<release folder>/weights, or a cache that already holds them.
"""
import json, os, socket, subprocess, sys, time, urllib.error, urllib.request
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from pdfs import SAMPLE, make_pdf

READER = ["--reader", "strip", "--device", "cpu", "--threads", "1"]
TOKEN = "test-token"
MAX_MB = 0.05
FUGU = [sys.executable, "-m", "fugu_ocr.cli"]


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def call(base, method, path, body=None, headers=None, token=TOKEN):
    """(status, parsed JSON) of one request."""
    headers = dict(headers or {})
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(base + path, data=body, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def start_server(*options, env=None):
    port = free_port()
    proc = subprocess.Popen(FUGU + ["serve", "--port", str(port), "--quiet", *options, *READER], env={**os.environ, **(env or {})})
    base = f"http://127.0.0.1:{port}"
    for _ in range(600):
        try:
            urllib.request.urlopen(base + "/healthz", timeout=2)
            return proc, base
        except OSError:
            if proc.poll() is not None:
                raise RuntimeError("the server did not start")
            time.sleep(0.1)
    proc.kill()
    raise RuntimeError("the server did not answer /healthz within 60 s")


@pytest.fixture(scope="session")
def pdf_bytes():
    return make_pdf([SAMPLE])


@pytest.fixture(scope="session")
def server():
    proc, base = start_server("--max-mb", str(MAX_MB), env={"FUGU_OCR_TOKEN": TOKEN})
    yield base
    proc.terminate()
    proc.wait(120)
