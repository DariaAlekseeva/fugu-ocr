"""fugu-ocr serve and fugu-ocr app: a small HTTP service, and a local web page, in front of the reader's serve mode.

The reader's own serve mode is a daemon over a local folder (a spool): PDFs put into <spool>/in/ come out as
<spool>/out/<name>.jsonl or <spool>/failed/<name>.err. This module starts that daemon on a private spool and puts HTTP
endpoints in front of it (openapi.yaml), and for `fugu-ocr app` a page to add documents and look at the results (app.html).
Two things are added here, outside the reader, on request: a document's charts (charts=true at upload: they are spliced
into its result file before it is shown as done) and a second reading with --layout (POST .../layout, full reader only:
a one-off reader process whose records are kept apart, since --layout changes the lines the blocks point to).
Standard library only: one process, a thread per request, nothing to install.
"""
import argparse, hmac, io, json, os, re, shutil, signal, subprocess, sys, tempfile, threading, time, uuid
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from . import __version__, charts, cli, weights

ID = re.compile(r"[0-9a-f]{32}")
PENDING = re.compile(rb'"status": "(queued|reading)"')
HERE = Path(__file__).resolve().parent
LOOPBACK = ("127.0.0.1", "localhost", "::1")
PICTURE_DPI = 110       # of the page pictures the app shows
PICTURE_MAX = 2200      # pixels on the longer side, whatever the page's size
PDFIUM = threading.Lock()  # PDFium is not thread-safe and this server has a thread per request


def picture_to_pdf(data):
    """A PNG or JPEG as a one-page PDF (the reader takes PDFs only), or the data as it is if it is neither."""
    if not data.startswith((b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff")):
        return data
    from PIL import Image
    image = Image.open(io.BytesIO(data))
    dpi = image.info.get("dpi", (0, 0))[0]
    if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:  # transparent parts on white paper, not black
        rgba = image.convert("RGBA")
        image = Image.new("RGB", rgba.size, "white"); image.paste(rgba, mask=rgba.getchannel("A"))
    out = io.BytesIO()
    image.convert("L" if image.mode in ("1", "L") else "RGB").save(out, "PDF", resolution=float(dpi) if 50 <= dpi <= 1200 else 200.0)
    return out.getvalue()


class Service:
    """The reader daemon and its spool. Documents are named by ids made here, never by a client's file name."""

    def __init__(self, reader_args=(), spool=None, keep_hours=24.0):
        self.own_spool = spool is None
        self.spool = Path(spool or tempfile.mkdtemp(prefix="fugu-ocr-spool-")).resolve()
        for d in ("in", "work", "out", "done", "failed", "pages", "layout"):
            (self.spool / d).mkdir(parents=True, exist_ok=True)
        self.keep = keep_hours * 3600
        self.docs = {}      # id -> what this process knows about a document it took: name, size, times
        self.rendered = 0   # page pictures rendered so far (not those served from the cache)
        self.reader_args = list(reader_args)
        self.charting = set()  # documents read, whose charts are being added: still "reading" to clients
        self.procs = set()     # reader processes run for --layout readings
        self.layout_lock = threading.Lock()  # one at a time: each is a full reader with its models
        command, cwd = cli.reader_command(["--serve", str(self.spool), *reader_args])
        # its own session: a Ctrl-C in the terminal reaches only this process, which then stops the daemon once, cleanly
        self.daemon = subprocess.Popen(command, cwd=cwd, start_new_session=True)

    def alive(self):
        return self.daemon.poll() is None

    def submit(self, data, name="", with_charts=False):
        doc = uuid.uuid4().hex
        try:
            data = picture_to_pdf(data)
        except Exception:
            pass  # not a picture Pillow can open: the reader will say what is wrong with it
        self.docs[doc] = {"name": name[:200], "bytes": len(data), "submitted": time.time()}
        tmp = self.spool / "in" / f".{doc}.tmp"  # the daemon skips names that start with a dot
        tmp.write_bytes(data)
        if with_charts:
            self.charting.add(doc)  # before the PDF is in place: the daemon may be quicker than the next line
            threading.Thread(target=self._add_charts, args=(doc,), daemon=True).start()
        os.replace(tmp, self.spool / "in" / f"{doc}.pdf")
        self._sweep()
        return doc

    def _add_charts(self, doc):
        """Once the reader is done with a document, add each page's charts to its result file."""
        out = self.spool / "out" / f"{doc}.jsonl"
        try:
            while not out.exists():
                if (self.spool / "failed" / f"{doc}.err").exists() or doc not in self.docs or not self.alive():
                    return
                time.sleep(0.1)
            lines = charts.add(out.read_bytes().splitlines(), self.pdf(doc))
            tmp = out.with_name(f".{doc}.charts.tmp")
            tmp.write_bytes(b"".join(line + b"\n" for line in lines))
            os.replace(tmp, out)
        except Exception as exc:  # charts never fail a document: it is shown without them
            print(f"fugu-ocr: charts of {doc}: {type(exc).__name__}: {exc}", file=sys.stderr)
        finally:
            self.charting.discard(doc)

    def status(self, doc):
        """queued, reading, done or failed, from where the document's files are; None if there is no such document."""
        for _ in range(2):  # files move between these checks, so look twice before saying "unknown"
            if (self.spool / "out" / f"{doc}.jsonl").exists():
                return "reading" if doc in self.charting else "done"
            if (self.spool / "failed" / f"{doc}.err").exists():
                return "failed"
            if any((self.spool / "work").glob(f"*/{doc}.pdf")):
                return "reading"
            if (self.spool / "in" / f"{doc}.pdf").exists():
                return "queued"
        return None

    def get(self, doc):
        """The document's state with all its pages as the JSON body (bytes), or None if there is no such document."""
        if not ID.fullmatch(doc):
            return None
        status = self.status(doc)
        try:
            if status == "done":
                lines = (self.spool / "out" / f"{doc}.jsonl").read_bytes().splitlines()
                return b'{"id": "%s", "status": "done", "pages": [%s]}' % (doc.encode(), b", ".join(lines))
            if status == "failed":
                err = json.loads((self.spool / "failed" / f"{doc}.err").read_text(encoding="utf-8"))
                return json.dumps({"id": doc, "status": "failed", "error": err["error"], "page": err["page"]}).encode()
        except FileNotFoundError:
            return None
        return json.dumps({"id": doc, "status": status}).encode() if status else None

    def wait(self, doc, timeout):
        end = time.monotonic() + timeout
        while True:
            body = self.get(doc)
            if body is None or not PENDING.search(body[:80]) or time.monotonic() > end or not self.alive():
                return body
            time.sleep(0.05)

    def summary(self, doc):
        """A document in a few fields, without reading its pages: for the list the app shows."""
        info, status = self.docs.get(doc, {}), self.status(doc)
        if status is None:
            return None
        row = {"id": doc, "status": status, "name": info.get("name", ""), "bytes": info.get("bytes")}
        try:
            if status == "done":
                index = self._index(doc)
                row.update(pages=len(index["offsets"]), first_page=index["first"])
                row["seconds"] = round(index["finished"] - info["submitted"], 1) if "submitted" in info else None
            elif status == "failed":
                err = json.loads((self.spool / "failed" / f"{doc}.err").read_text(encoding="utf-8"))
                row.update(error=err["error"], page=err["page"])
            elif status == "reading":  # the daemon writes the result into a hidden file as it goes; its lines are pages read
                row["pages_total"] = self._page_count(doc)
                row["pages_read"] = sum(f.read_bytes().count(b"\n") for f in (self.spool / "out").glob(f".{doc}.*.jsonl.tmp"))
                if doc in self.charting and (self.spool / "out" / f"{doc}.jsonl").exists():
                    row.update(pages_read=row["pages_total"], charts="reading")
            if self.layout_state(doc):
                row["layout"] = self.layout_state(doc)
        except (OSError, ValueError):
            pass
        return row

    def listing(self):
        held = list(self.docs.items())  # a copy: the sweep may forget a document meanwhile
        rows = [self.summary(doc) for doc, _ in sorted(held, key=lambda item: item[1].get("submitted", 0))]
        return [r for r in rows if r]

    def _index(self, doc):
        """Where each page's record starts in the result file, found once per document."""
        info = self.docs.setdefault(doc, {})
        if "index" not in info:
            path = self.spool / "out" / f"{doc}.jsonl"
            offsets, at = [], 0
            with open(path, "rb") as f:
                first = None
                for line in f:
                    if first is None:
                        m = re.match(rb'\{"page": (\d+)', line)
                        first = int(m[1]) if m else 1
                    offsets.append((at, len(line))); at += len(line)
            info["index"] = {"offsets": offsets, "first": first or 1, "finished": path.stat().st_mtime}
        return info["index"]

    def record(self, doc, page):
        """The JSON record (bytes) of one page of a finished document, by its page number in the PDF; None if there is none."""
        if not ID.fullmatch(doc) or self.status(doc) != "done":
            return None
        index = self._index(doc)
        i = page - index["first"]
        if not 0 <= i < len(index["offsets"]):
            return None
        with open(self.spool / "out" / f"{doc}.jsonl", "rb") as f:
            f.seek(index["offsets"][i][0])
            return f.read(index["offsets"][i][1]).strip()

    def layout_state(self, doc):
        """None (never asked), "reading", "done" or "failed": the document's second reading, with --layout."""
        if (self.spool / "layout" / f"{doc}.jsonl").exists():
            return "done"
        return self.docs.get(doc, {}).get("layout")

    def layout(self, doc):
        """Start reading a finished document again with --layout, unless that is done or under way. Its state, or None if
        there is no such finished document."""
        state = self.layout_state(doc)
        if state in ("reading", "done"):
            return state
        path = self.pdf(doc)
        if not ID.fullmatch(doc) or path is None or self.status(doc) != "done":
            return None
        self.docs.setdefault(doc, {})["layout"] = "reading"
        threading.Thread(target=self._layout, args=(doc, path), daemon=True).start()
        return "reading"

    def _layout(self, doc, path):
        out = self.spool / "layout" / f"{doc}.jsonl"
        tmp = out.with_name(f".{doc}.jsonl.tmp")
        info = self.docs.setdefault(doc, {})
        try:
            command, cwd = cli.reader_command([str(path), *self.reader_args, "--layout", "--json", str(tmp)])
            with self.layout_lock:
                proc = subprocess.Popen(command, cwd=cwd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
                self.procs.add(proc)
                try:
                    proc.wait()
                finally:
                    self.procs.discard(proc)
            if proc.returncode or not tmp.exists():
                info["layout"] = "failed"
                return
            # the charts, if the document has them, belong to the PDF and not to a reading: the same here
            found = {}
            for line in (self.spool / "out" / f"{doc}.jsonl").read_bytes().splitlines():
                record = json.loads(line)
                if "charts" in record:
                    found[record["page"]] = record["charts"]
            lines = tmp.read_bytes().splitlines()
            if found:
                lines = [charts.splice(line, found.get(json.loads(line)["page"], [])) for line in lines]
            tmp.write_bytes(b"".join(line + b"\n" for line in lines))
            os.replace(tmp, out)
        except Exception:
            info["layout"] = "failed"
        finally:
            tmp.unlink(missing_ok=True)

    def layout_record(self, doc, page):
        """The record (bytes) of one page of the document's --layout reading; None if there is none."""
        path = self.spool / "layout" / f"{doc}.jsonl"
        if not ID.fullmatch(doc) or not path.exists():
            return None
        head = b'{"page": %d,' % page
        return next((line for line in path.read_bytes().splitlines() if line.startswith(head)), None)

    def pdf(self, doc):
        """The stored PDF of a document, wherever the daemon has it now; None if it is gone."""
        if not ID.fullmatch(doc):
            return None
        places = [self.spool / "done", self.spool / "failed", *(self.spool / "work").glob("*"), self.spool / "in"]
        return next((d / f"{doc}.pdf" for d in places if (d / f"{doc}.pdf").is_file()), None)

    def _page_count(self, doc):
        info = self.docs.setdefault(doc, {})
        if "page_count" not in info:
            import pypdfium2
            try:
                with PDFIUM:
                    pdf = pypdfium2.PdfDocument(self.pdf(doc)); info["page_count"] = len(pdf); pdf.close()
            except Exception:
                info["page_count"] = None
        return info["page_count"]

    def picture(self, doc, page):
        """(JPEG bytes, width, height) of page `page` (from 1) of a stored document, rendered on first request and kept on
        disk; None if there is no such page. Width and height are the page's size in points, the unit of the line boxes."""
        path = self.pdf(doc)
        if path is None or page < 1:
            return None
        cached = self.spool / "pages" / f"{doc}-{page}.jpg"
        sizes = self.docs.setdefault(doc, {}).setdefault("sizes", {})
        if cached.is_file() and page in sizes:
            return cached.read_bytes(), *sizes[page]
        import pypdfium2
        try:
            with PDFIUM:
                pdf = pypdfium2.PdfDocument(path)
                try:
                    if page > len(pdf):
                        return None
                    width, height = sizes[page] = pdf[page - 1].get_size()
                    if cached.is_file():  # rendered by an earlier run on this spool
                        return cached.read_bytes(), width, height
                    scale = min(PICTURE_DPI / 72, PICTURE_MAX / max(width, height, 1))
                    out = io.BytesIO()
                    pdf[page - 1].render(scale=scale).to_pil().convert("RGB").save(out, "JPEG", quality=70)
                    self.rendered += 1
                finally:
                    pdf.close()
        except Exception:
            return None  # not a PDF that PDFium can open
        tmp = cached.with_name(f".{cached.name}.{threading.get_ident()}.tmp")
        tmp.write_bytes(out.getvalue()); os.replace(tmp, cached)
        return out.getvalue(), width, height

    def text(self, doc):
        """The text of every page of a finished document, pages separated by a form feed line; None if it is not done."""
        if not ID.fullmatch(doc) or self.status(doc) != "done":
            return None
        with open(self.spool / "out" / f"{doc}.jsonl", encoding="utf-8") as f:
            return "\n\f\n".join(json.loads(line)["text"] for line in f) + "\n"

    def html(self, doc):
        """The self-contained HTML view of a finished document (what --html writes), as bytes; None if it is not done."""
        path = self.pdf(doc)
        if path is None or self.status(doc) != "done":
            return None
        from . import view
        with open(self.spool / "out" / f"{doc}.jsonl", encoding="utf-8") as f:
            pages = [json.loads(line) for line in f]
        out = self.spool / "pages" / f".{doc}.{threading.get_ident()}.html"
        try:
            with PDFIUM:
                view.write(path, pages, out, name=self.docs.get(doc, {}).get("name") or "document")
            return out.read_bytes()
        finally:
            out.unlink(missing_ok=True)

    def _sweep(self):
        """Delete what is older than keep_hours: a result goes together with its PDF and its page pictures."""
        now = time.time()
        for d, suffix in (("out", ".jsonl"), ("failed", ".err")):
            for f in list(os.scandir(self.spool / d)):
                try:
                    if f.name.endswith(suffix) and not f.name.startswith(".") and now - f.stat().st_mtime >= self.keep:
                        self.forget(f.name[:-len(suffix)])
                except OSError:
                    pass

    def forget(self, doc):
        self.docs.pop(doc, None)
        files = [self.spool / "out" / f"{doc}.jsonl", self.spool / "failed" / f"{doc}.err", self.spool / "failed" / f"{doc}.pdf",
                 self.spool / "done" / f"{doc}.pdf", *(self.spool / "pages").glob(f"{doc}-*.jpg"), self.spool / "layout" / f"{doc}.jsonl"]
        for f in files:
            f.unlink(missing_ok=True)

    def reader(self):
        """What is running, in words, for the app's status line."""
        args = self.reader_args
        try:
            device = json.loads((self.spool / "status.json").read_text())["device"]
        except (OSError, ValueError, KeyError):
            device = cli.opt(args, "--device") or cli.gpu() or "cpu"
        if cli.opt(args, "--reader", "line") == "strip":
            text_layer = any(a.startswith("--text-layer") for a in args)
            name = "Quick path: small reader on the CPU" + ("; takes the PDF's own text where it checks out" if text_layer else "")
            other = ("For scans, restart with: fugu-ocr app --reader full" if cli.have_torch() else
                     "For scans, the full reader is an extra: fugu-ocr[full] (see the README)")
        else:
            name = f"Full reader on {device}"
            other = "For clean PDFs on a CPU, restart with: fugu-ocr app --quick"
        layout = cli.opt(args, "--reader", "line") != "strip"
        why = "" if layout else ("Layout needs the full reader: restart with fugu-ocr app --reader full" if cli.have_torch() else "Layout needs fugu-ocr[full]")
        return {"reader": name, "other": other, "layout": layout, "layout_note": why}

    def stop(self, timeout=90):
        charts.stop_all()
        for proc in list(self.procs):
            proc.terminate()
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
    """(bytes, file name) of the first file part of a multipart/form-data body, or (None, "")."""
    msg = BytesParser().parsebytes(b"Content-Type: " + content_type.encode("latin-1") + b"\r\n\r\n" + body)
    if not msg.is_multipart():
        return None, ""
    parts = msg.get_payload()
    part = next((p for p in parts if p.get_filename()), parts[0] if parts else None)
    return (part.get_payload(decode=True), part.get_filename() or "") if part is not None else (None, "")


class Handler(BaseHTTPRequestHandler):
    server_version = f"fugu-ocr/{__version__}"
    protocol_version = "HTTP/1.1"

    def reply(self, status, body, content_type="application/json"):
        if not isinstance(body, bytes):  # a dict
            body = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        if self.command == "POST" and status in (400, 401, 403, 404, 411, 413):
            self.send_header("Connection", "close"); self.close_connection = True  # the request body was not read
        self.end_headers()
        self.wfile.write(body)

    def authorised(self):
        token = self.server.token
        if token and not hmac.compare_digest(self.headers.get("Authorization", "").encode(), f"Bearer {token}".encode()):
            self.reply(401, {"error": "missing or wrong bearer token"})
            return False
        return True

    def allowed(self):
        """serve: the bearer token rule, as it always was. app: refuse what another website could make a browser send.

        The app has no token: it is for this machine (it listens on 127.0.0.1 only), and any program on this machine
        could read its spool anyway. What remains is a web page from elsewhere, open in the same browser, sending requests
        here. That is enough to stop it:
        - Any request: the Host header must name this machine, so a page under another name that resolves here ("DNS
          rebinding") is refused, and with it the only way such a page could read an answer (no CORS headers are sent).
        - A POST (the only request that changes anything): browsers send Origin on every cross-site POST, form or fetch,
          and Sec-Fetch-Site on every request; a POST whose Origin is not this service, or whose Sec-Fetch-Site is not
          same-origin, is refused. Programs such as curl send neither and are let through: they already run here.
        A GET of a document's data needs its id, 128 random bits that another site cannot read or guess.
        """
        if not self.server.app:
            return self.authorised()
        host = self.headers.get("Host", "")
        name = host.rsplit(":", 1)[0] if not host.endswith("]") else host
        if name.strip("[]").lower() not in LOOPBACK:
            self.reply(403, {"error": "this service answers on 127.0.0.1 and localhost only"})
            return False
        if self.command == "POST":
            origin, site = self.headers.get("Origin"), self.headers.get("Sec-Fetch-Site")
            if (origin is not None and origin != f"http://{host}") or (site is not None and site not in ("same-origin", "none")):
                self.reply(403, {"error": "requests from other websites are refused"})
                return False
        return True

    def send_file(self, body, content_type, name):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Content-Disposition", f'attachment; filename="{name}"')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlsplit(self.path)
        path = url.path
        service = self.server.service
        if path == "/healthz":  # no token: it tells a load balancer only whether the reader process is running
            body = {"status": "ok" if service.alive() else "reader stopped", "pages_rendered": service.rendered}
            return self.reply(200 if service.alive() else 503, body)
        if path == "/openapi.yaml":  # the description of this API and a page about it: public, like /healthz
            return self.reply(200, (HERE / "openapi.yaml").read_bytes(), "application/yaml")
        if path == "/docs" or (path == "/" and not self.server.app):
            return self.reply(200, (HERE / "docs.html").read_bytes(), "text/html; charset=utf-8")
        if not self.allowed():
            return
        if path == "/" and self.server.app:
            return self.reply(200, self.server.page(), "text/html; charset=utf-8")
        if path == "/v1/documents":
            return self.reply(200, {**service.reader(), "documents": service.listing()})
        m = re.fullmatch(r"/v1/documents/([0-9a-f]{32})(?:/(pages/(\d{1,6})(\.jpg)?|text|jsonl|html|summary))?", path)
        if not m:
            return self.reply(404, {"error": "not found"})
        doc, what = m[1], m[2]
        if what is None:
            body = service.get(doc)
            return self.reply(404, {"error": "no such document"}) if body is None else self.reply(200, body)
        if what == "summary":
            body = service.summary(doc)
            return self.reply(404, {"error": "no such document"}) if body is None else self.reply(200, body)
        if m[4]:
            found = service.picture(doc, int(m[3]))
            if found is None:
                return self.reply(404, {"error": "no such page"})
            body, width, height = found
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg"); self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Page-Width", f"{width:.2f}"); self.send_header("X-Page-Height", f"{height:.2f}")
            self.send_header("Cache-Control", "private, max-age=3600")
            self.end_headers()
            return self.wfile.write(body)
        if m[3]:
            layout = parse_qs(url.query).get("layout", [""])[0].lower() in ("1", "true", "yes")
            body = service.layout_record(doc, int(m[3])) if layout else service.record(doc, int(m[3]))
            return self.reply(404, {"error": "no such page"}) if body is None else self.reply(200, body)
        short = f"fugu-ocr-{doc[:8]}"  # never the client's file name in a header
        if what == "jsonl" and service.status(doc) == "done":
            return self.send_file((service.spool / "out" / f"{doc}.jsonl").read_bytes(), "application/x-ndjson", short + ".jsonl")
        body = service.text(doc) if what == "text" else service.html(doc) if what == "html" else None
        if body is None:
            return self.reply(404, {"error": "no finished document of that id"})
        if what == "text":
            return self.send_file(body.encode(), "text/plain; charset=utf-8", short + ".txt")
        return self.send_file(body, "text/html; charset=utf-8", short + ".html")

    def do_POST(self):
        url = urlsplit(self.path)
        again = re.fullmatch(r"/v1/documents/([0-9a-f]{32})/layout", url.path)
        if url.path not in ("/v1/documents", "/v1/read") and not again:
            return self.reply(404, {"error": "not found"})
        if not self.allowed():
            return
        if again:
            length = self.headers.get("Content-Length", "0")
            self.rfile.read(int(length) if length.isdigit() else 0)  # nothing is expected; read whatever was sent
            if not self.server.service.reader()["layout"]:
                return self.reply(400, {"error": "layout needs the full reader, an extra: fugu-ocr[full]"})
            state = self.server.service.layout(again[1])
            return self.reply(404, {"error": "no finished document of that id"}) if state is None else self.reply(202, {"id": again[1], "layout": state})
        length = self.headers.get("Content-Length", "")
        if not length.isdigit():
            return self.reply(411, {"error": "Content-Length is required"})
        length = int(length)
        if length > self.server.max_bytes:
            return self.reply(413, {"error": f"the file is larger than this service's limit of {self.server.max_bytes / 1e6:g} MB"})
        data = self.rfile.read(length)
        ctype = self.headers.get("Content-Type", "")
        query = parse_qs(url.query)
        name = query.get("name", [""])[0]
        if ctype.lower().startswith("multipart/form-data"):
            data, sent = pdf_from_multipart(ctype, data)
            name = name or sent
        if not data:
            return self.reply(400, {"error": "send the PDF as the request body, or as a file in multipart/form-data"})
        if not self.server.service.alive():
            return self.reply(503, {"error": "the reader has stopped"})
        with_charts = query.get("charts", [""])[0].lower() in ("1", "true", "yes")
        doc = self.server.service.submit(data, os.path.basename(name.replace("\\", "/")), with_charts)
        if url.path == "/v1/documents":
            return self.reply(202, {"id": doc, "status": "queued"})
        try:
            timeout = min(float(query.get("timeout", ["60"])[0]), 3600.0)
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
    app = False

    def page(self):
        """The app's page, with what the page needs to know written into it."""
        facts = {**self.service.reader(), "max_mb": self.max_bytes / 1e6, "keep_hours": self.service.keep / 3600,
                 "until_stop": self.service.own_spool, "version": __version__}
        page = (HERE / "app.html").read_text(encoding="utf-8")
        return page.replace("__FACTS__", json.dumps(facts).replace("</", "<\\/")).encode()


def bind(host, port, fallback):
    try:
        return Server((host, port), Handler)
    except OSError:
        if not fallback:
            raise
        return Server((host, 0), Handler)  # the port is taken: any free one


def can_open_browser():
    if sys.platform in ("darwin", "win32"):
        return "SSH_CONNECTION" not in os.environ
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def main(argv, app=False):
    """fugu-ocr serve (app=False) and fugu-ocr app (app=True: this machine only, with the page at /)."""
    prog = "fugu-ocr app" if app else "fugu-ocr serve"
    about = ("A page in your browser to add PDFs (and PNG or JPEG pictures) and look at what was read. This machine only. "
             if app else "HTTP service: POST /v1/documents, GET /v1/documents/{id}, POST /v1/read, GET /healthz, /docs, /openapi.yaml. ")
    p = argparse.ArgumentParser(prog=prog, allow_abbrev=False, description=about +
        "Options this command does not know go to the reader (for example --reader full); they apply to every document.")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=None, help="default 8000" + ("; if it is taken, any free port" if app else ""))
    if app:
        p.add_argument("--no-open", action="store_true", help="do not open the browser; print the address only")
        p.add_argument("--sample", action="store_true", help="read the bundled sample statement at start (what fugu-ocr demo does)")
        p.add_argument("--verbose", action="store_true", help="log every request")
    else:
        p.add_argument("--token-env", default="FUGU_OCR_TOKEN", metavar="NAME",
                       help="environment variable that holds the bearer token (default FUGU_OCR_TOKEN); if it is set, every request must send it")
        p.add_argument("--quiet", action="store_true", help="no request log")
    p.add_argument("--max-mb", type=float, default=50.0, help="largest file in MB (default 50)")
    p.add_argument("--keep-hours", type=float, default=24.0,
                   help="a document's result, its PDF and its page pictures are deleted together after this many hours (default 24)")
    p.add_argument("--spool", help="folder for the queue, the PDFs and the results (default: a temporary folder, removed at exit)")
    p.add_argument("--quick", action="store_true", help="the quick CPU path for every document (see fugu-ocr --help)")
    o, reader_args = p.parse_known_args(argv)
    token = "" if app else os.environ.get(o.token_env, "")
    if app and o.host not in LOOPBACK:
        sys.exit("fugu-ocr app: this page is for this machine only (127.0.0.1). For other machines use fugu-ocr serve with a token.")
    if o.host not in LOOPBACK and not token:
        sys.exit(f"fugu-ocr serve: refusing to listen on {o.host} without a token: set {o.token_env}, or use --host 127.0.0.1")
    if "--charts" in reader_args:
        reader_args = [a for a in reader_args if a != "--charts"]
        print(f"{prog}: --charts is not an option here: charts are asked for per document (POST ...?charts=true; the app always asks)", file=sys.stderr)
    reader_args = cli.choose(reader_args, o.quick)
    cli.warn_unknown(reader_args)

    def on_signal(sig, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, on_signal)
    httpd = bind(o.host, 8000 if o.port is None else o.port, fallback=app and o.port is None)  # bind first: a port in use fails before the models load
    service = Service(reader_args, o.spool, o.keep_hours)
    httpd.service, httpd.token, httpd.max_bytes, httpd.app = service, token, int(o.max_mb * 1e6), app
    httpd.quiet = not o.verbose if app else o.quiet
    url = f"http://{o.host}:{httpd.server_address[1]}"

    def watch():  # the reader died on its own: stop serving, so that a supervisor restarts the whole thing
        service.daemon.wait()
        os.kill(os.getpid(), signal.SIGTERM)
    threading.Thread(target=watch, daemon=True).start()

    def sweep():  # results, PDFs and pictures go when they are older than --keep-hours, uploads or not
        while True:
            time.sleep(max(1.0, min(60.0, o.keep_hours * 3600 / 4)))
            service._sweep()
    threading.Thread(target=sweep, daemon=True).start()
    if app:
        if o.sample:
            doc = service.submit((HERE / "sample" / "statement.pdf").read_bytes(), "sample statement.pdf", with_charts=True)
            url += f"/#d={doc}"

            def show():  # the sample's text in the terminal too: not everyone who runs this has a browser at hand
                body = json.loads(service.wait(doc, 600) or b"{}")
                print("\n\n".join(page["text"] for page in body.get("pages", [])) or body.get("error", ""), flush=True)
                print(f"\nfugu-ocr app: {url}  (Ctrl-C stops it)", file=sys.stderr, flush=True)
            threading.Thread(target=show, daemon=True).start()
        print(f"fugu-ocr app: {url}  (Ctrl-C stops it). Everything stays on this machine.", file=sys.stderr, flush=True)
        if not o.no_open and can_open_browser():
            import webbrowser
            threading.Thread(target=webbrowser.open, args=(url,), daemon=True).start()
    else:
        print(f"fugu-ocr serve: {url} ({'token required' if token else 'no token'})", file=sys.stderr, flush=True)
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
