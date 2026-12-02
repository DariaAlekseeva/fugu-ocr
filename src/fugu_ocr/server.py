"""fugu-ocr serve: a small HTTP service in front of the reader's serve mode.

The reader's own serve mode is a daemon over a local folder (a spool): PDFs put into <spool>/in/ come out as
<spool>/out/<name>.jsonl or <spool>/failed/<name>.err. This module starts that daemon on a private spool and puts four
HTTP endpoints in front of it (openapi.yaml). Standard library only: one process, a thread per request, nothing to install.
"""
import argparse, hmac, json, os, re, shutil, signal, subprocess, sys, tempfile, threading, time, uuid
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from . import __version__, cli, weights

ID = re.compile(r"[0-9a-f]{32}")
PENDING = re.compile(rb'"status": "(queued|reading)"')
HERE = Path(__file__).resolve().parent
LOOPBACK = ("127.0.0.1", "localhost", "::1")


class Service:
    """The reader daemon and its spool. Documents are named by ids made here, never by a client's file name."""

    def __init__(self, reader_args=(), spool=None, keep_hours=24.0):
        self.own_spool = spool is None
        self.spool = Path(spool or tempfile.mkdtemp(prefix="fugu-ocr-spool-")).resolve()
        for d in ("in", "work", "out", "done", "failed"):
            (self.spool / d).mkdir(parents=True, exist_ok=True)
        self.keep = keep_hours * 3600
        command, cwd = cli.reader_command(["--serve", str(self.spool), *reader_args])
        # its own session: a Ctrl-C in the terminal reaches only this process, which then stops the daemon once, cleanly
        self.daemon = subprocess.Popen(command, cwd=cwd, start_new_session=True)

    def alive(self):
        return self.daemon.poll() is None

    def submit(self, data):
        doc = uuid.uuid4().hex
        tmp = self.spool / "in" / f".{doc}.tmp"  # the daemon skips names that start with a dot
        tmp.write_bytes(data)
        os.replace(tmp, self.spool / "in" / f"{doc}.pdf")
        self._sweep()
        return doc

    def get(self, doc):
        """The document's state as the JSON body (bytes), or None if there is no such document."""
        if not ID.fullmatch(doc):
            return None
        for _ in range(2):  # files move between these checks, so look twice before saying "unknown"
            try:
                lines = (self.spool / "out" / f"{doc}.jsonl").read_bytes().splitlines()
                return b'{"id": "%s", "status": "done", "pages": [%s]}' % (doc.encode(), b", ".join(lines))
            except FileNotFoundError:
                pass
            try:
                err = json.loads((self.spool / "failed" / f"{doc}.err").read_text(encoding="utf-8"))
                return json.dumps({"id": doc, "status": "failed", "error": err["error"], "page": err["page"]}).encode()
            except FileNotFoundError:
                pass
            if any((self.spool / "work").glob(f"*/{doc}.pdf")):
                return json.dumps({"id": doc, "status": "reading"}).encode()
            if (self.spool / "in" / f"{doc}.pdf").exists():
                return json.dumps({"id": doc, "status": "queued"}).encode()
        return None

    def wait(self, doc, timeout):
        end = time.monotonic() + timeout
        while True:
            body = self.get(doc)
            if body is None or not PENDING.search(body[:80]) or time.monotonic() > end or not self.alive():
                return body
            time.sleep(0.05)

    def _sweep(self):
        """Delete inputs that were read, and results older than keep_hours."""
        now = time.time()
        for d, age in (("done", 0), ("out", self.keep), ("failed", self.keep)):
            for f in os.scandir(self.spool / d):
                try:
                    if now - f.stat().st_mtime >= age:
                        os.unlink(f.path)
                except OSError:
                    pass

    def stop(self, timeout=90):
        if self.alive():
            self.daemon.send_signal(signal.SIGTERM)  # the daemon finishes the documents it holds (at most 60 s)
            try:
                self.daemon.wait(timeout)
            except subprocess.TimeoutExpired:
                os.killpg(self.daemon.pid, signal.SIGKILL)
                self.daemon.wait()
        if self.own_spool:
            shutil.rmtree(self.spool, ignore_errors=True)


def pdf_from_multipart(content_type, body):
    """The first file part of a multipart/form-data body, or None."""
    msg = BytesParser().parsebytes(b"Content-Type: " + content_type.encode("latin-1") + b"\r\n\r\n" + body)
    if not msg.is_multipart():
        return None
    parts = msg.get_payload()
    part = next((p for p in parts if p.get_filename()), parts[0] if parts else None)
    return part.get_payload(decode=True) if part is not None else None


class Handler(BaseHTTPRequestHandler):
    server_version = f"fugu-ocr/{__version__}"
    protocol_version = "HTTP/1.1"

    def reply(self, status, body, content_type="application/json"):
        if not isinstance(body, bytes):  # a dict
            body = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        if self.command == "POST" and status in (400, 401, 404, 411, 413):
            self.send_header("Connection", "close"); self.close_connection = True  # the request body was not read
        self.end_headers()
        self.wfile.write(body)

    def authorised(self):
        token = self.server.token
        if token and not hmac.compare_digest(self.headers.get("Authorization", "").encode(), f"Bearer {token}".encode()):
            self.reply(401, {"error": "missing or wrong bearer token"})
            return False
        return True

    def do_GET(self):
        path = urlsplit(self.path).path
        service = self.server.service
        if path == "/healthz":  # no token: it tells a load balancer only whether the reader process is running
            return self.reply(200, {"status": "ok"}) if service.alive() else self.reply(503, {"status": "reader stopped"})
        if path == "/openapi.yaml":  # the description of this API and a page about it: public, like /healthz
            return self.reply(200, (HERE / "openapi.yaml").read_bytes(), "application/yaml")
        if path in ("/", "/docs"):
            return self.reply(200, (HERE / "docs.html").read_bytes(), "text/html; charset=utf-8")
        if not self.authorised():
            return
        m = re.fullmatch(r"/v1/documents/([0-9a-f]{32})", path)
        body = service.get(m[1]) if m else None
        return self.reply(404, {"error": "no such document"}) if body is None else self.reply(200, body)

    def do_POST(self):
        url = urlsplit(self.path)
        if url.path not in ("/v1/documents", "/v1/read"):
            return self.reply(404, {"error": "not found"})
        if not self.authorised():
            return
        length = self.headers.get("Content-Length", "")
        if not length.isdigit():
            return self.reply(411, {"error": "Content-Length is required"})
        length = int(length)
        if length > self.server.max_bytes:
            return self.reply(413, {"error": f"the body is larger than the limit of {self.server.max_bytes} bytes"})
        data = self.rfile.read(length)
        ctype = self.headers.get("Content-Type", "")
        if ctype.lower().startswith("multipart/form-data"):
            data = pdf_from_multipart(ctype, data)
        if not data:
            return self.reply(400, {"error": "send the PDF as the request body, or as a file in multipart/form-data"})
        if not self.server.service.alive():
            return self.reply(503, {"error": "the reader has stopped"})
        doc = self.server.service.submit(data)
        if url.path == "/v1/documents":
            return self.reply(202, {"id": doc, "status": "queued"})
        try:
            timeout = min(float(parse_qs(url.query).get("timeout", ["60"])[0]), 3600.0)
        except ValueError:
            return self.reply(400, {"error": "timeout must be a number of seconds"})
        body = self.server.service.wait(doc, timeout)
        head = body[:80]  # 202: not ready in time, ask GET /v1/documents/{id} later; 422: the document could not be read
        return self.reply(202 if PENDING.search(head) else 422 if b'"status": "failed"' in head else 200, body)

    def log_message(self, fmt, *args):
        if not self.server.quiet:
            super().log_message(fmt, *args)


class Server(ThreadingHTTPServer):
    daemon_threads = True


def main(argv):
    p = argparse.ArgumentParser(prog="fugu-ocr serve", allow_abbrev=False, description=
        "HTTP service: POST /v1/documents, GET /v1/documents/{id}, POST /v1/read, GET /healthz, /docs, /openapi.yaml. Options this command "
        "does not know go to the reader (for example --reader strip --device cpu); they apply to every request.")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--token-env", default="FUGU_OCR_TOKEN", metavar="NAME",
                   help="environment variable that holds the bearer token (default FUGU_OCR_TOKEN); if it is set, every request must send it")
    p.add_argument("--max-mb", type=float, default=50.0, help="largest request body in MB (default 50)")
    p.add_argument("--keep-hours", type=float, default=24.0, help="results are deleted after this many hours (default 24)")
    p.add_argument("--spool", help="folder for the queue and the results (default: a temporary folder, removed at exit)")
    p.add_argument("--quick", action="store_true", help="the quick CPU path for every request (see fugu-ocr --help)")
    p.add_argument("--quiet", action="store_true", help="no request log")
    o, reader_args = p.parse_known_args(argv)
    token = os.environ.get(o.token_env, "")
    if o.host not in LOOPBACK and not token:
        sys.exit(f"fugu-ocr serve: refusing to listen on {o.host} without a token: set {o.token_env}, or use --host 127.0.0.1")
    reader_args = cli.choose(reader_args, o.quick)
    cli.warn_unknown(reader_args)

    def on_signal(sig, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, on_signal)
    httpd = Server((o.host, o.port), Handler)  # bind first: a port in use fails before the models load
    service = Service(reader_args, o.spool, o.keep_hours)
    httpd.service, httpd.token, httpd.max_bytes, httpd.quiet = service, token, int(o.max_mb * 1e6), o.quiet

    def watch():  # the reader died on its own: stop serving, so that a supervisor restarts the whole thing
        service.daemon.wait()
        os.kill(os.getpid(), signal.SIGTERM)
    threading.Thread(target=watch, daemon=True).start()
    print(f"fugu-ocr serve: http://{o.host}:{httpd.server_address[1]} ({'token required' if token else 'no token'})", file=sys.stderr, flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN); signal.signal(signal.SIGINT, signal.SIG_IGN)
        code = service.daemon.poll()
        httpd.server_close()
        service.stop()
    return 1 if code else 0
