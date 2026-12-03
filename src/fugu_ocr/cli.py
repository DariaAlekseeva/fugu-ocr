"""The fugu-ocr command: a thin front for the reader (read_pdf.py), which is run unchanged in its own process."""
import ast, contextlib, importlib.util, json, os, platform, re, shutil, subprocess, sys, tempfile, threading, time
from pathlib import Path

from . import __version__, weights

USAGE = """\
fugu-ocr <file.pdf> [options]         read a PDF: the full reader if it is installed and there is a GPU, else the quick path
fugu-ocr quick <file.pdf> [options]   CPU path for clean, born-digital PDFs: the small reader{quick}
fugu-ocr app                          a page in your browser: drop PDFs on it, look at what was read (this machine only)
fugu-ocr demo                         the same page with a bundled sample statement already read
                                      (demo --no-open, or with no browser here: print the sample's text, write a static HTML view, exit)
fugu-ocr serve [--host H] [--port P]  HTTP service on this machine (fugu-ocr serve --help)
fugu-ocr weights [--reader small|full|all]   download the weights now and check their sha256 (default: what this install can run)

Options:
  --reader full|small  choose the reader yourself. The full reader needs the extra: fugu-ocr[full]
  --json out.jsonl     also write one JSON line per page (text, lines with boxes and confidences)
  --html out.html      also write one HTML file that shows each page with the boxes of the lines read
  --format markdown    print Markdown (headings, paragraphs, tables) instead of plain text; full reader only
  --pages A-B          pages to read, counted from 1
  --table-columns      table rows as tab-separated columns (can misplace a figure where cells are empty or merged)
  --no-table-rows      one table cell per line, instead of a row's label and figures on one line
  --device cuda|mps|cpu      --threads N
  --layout             label blocks (heading, text, table, ...) in reading order (full reader)
  --charts             read the values of charts drawn in the PDF (bar, line, pie) into the --json records; beta
fugu-ocr --reader-help prints every reader option. fugu-ocr --version prints the version.

Weights are downloaded on first use to FUGU_OCR_HOME (default ~/.cache/fugu-ocr).
FUGU_OCR_WEIGHTS=<folder> uses a local weights folder instead. FUGU_OCR_GPU=none keeps the readers off the GPU.
"""
QUICK = ["--reader", "strip", "--device", "cpu"]
FULL = "uvx --from 'fugu-ocr[full]' fugu-ocr ..., or pip install 'fugu-ocr[full]'"
PATH_OPTIONS = ("--json", "--file-list", "--output-dir", "--serve", "--submit", "--line-weights", "--strip-finder", "--strip-rec")
READER_NAMES = {"full": "line", "small": "strip"}
OWN_OPTIONS = ("--html", "--format")  # options of this command, not of the reader (and --charts, which takes no value)


@contextlib.contextmanager
def stderr_to(stream):
    """Send this process's messages (which reader was chosen, downloads) to another stream for a while."""
    saved, sys.stderr = sys.stderr, stream
    try:
        yield
    finally:
        sys.stderr = saved


def opt(args, name, default=None):
    return args[args.index(name) + 1] if name in args[:-1] else default


def gpu():
    """"cuda", "mps" or None, found without importing torch (which the reader's process imports anyway).

    FUGU_OCR_GPU=cuda|mps|none overrides the guess.
    """
    forced = os.environ.get("FUGU_OCR_GPU", "").lower()
    if forced:
        return forced if forced in ("cuda", "mps") else None
    if not have_torch():
        return None
    if sys.platform == "darwin":
        return "mps" if platform.machine() == "arm64" else None
    return "cuda" if nvidia_card() and cuda_torch() else None


def have_torch():
    """Whether the full extra's PyTorch is installed (looked up, not imported)."""
    return importlib.util.find_spec("torch") is not None


def nvidia_card():
    return os.path.exists("/proc/driver/nvidia/version") or bool(shutil.which("nvidia-smi"))


def cuda_torch():
    """Whether the installed PyTorch is a CUDA build, told from its files."""
    spec = importlib.util.find_spec("torch")
    return bool(spec and spec.origin and any((Path(spec.origin).parent / "lib").glob("*torch_cuda*")))


def choose(args, quick=False):
    """Settle which reader runs. Returns the reader's options; says on stderr what it chose when the user did not.

    An explicit --reader, --device or `quick` always wins. With none of them: a GPU means the full reader, no GPU
    means the quick path.
    """
    args = list(args)
    if "--reader" in args[:-1]:
        i = args.index("--reader") + 1
        args[i] = READER_NAMES.get(args[i], args[i])
    device = opt(args, "--device") or gpu() or "cpu"
    if os.environ.get("FUGU_OCR_GPU", "").lower() == "none" and "--device" not in args:
        args += ["--device", "cpu"]
    if quick:
        args = args + quick_args()  # after the user's options: the reader takes the first of a repeated option
    if not have_torch():
        what = needs_full(args)
        if what:
            sys.exit(f"fugu-ocr: {what} needs the full reader, which this install does not have. Install the extra: {FULL}")
        if not quick and "--reader" not in args:
            print("fugu-ocr: using the quick path (small reader on the CPU; the PDF's own text where it checks out). "
                  f"The full reader, for scans and GPUs, is an extra: {FULL}", file=sys.stderr)
            args = args + quick_args()
        return args if "--device" in args else args + ["--device", "cpu"]
    if quick:
        return args
    if "--reader" not in args and not any(a.endswith(".pt") for a in args):
        if device == "cpu":
            why = ("this install has the CPU build of PyTorch (reinstall with uv's --no-sources to use the NVIDIA GPU)"
                   if "--device" not in args and "FUGU_OCR_GPU" not in os.environ and nvidia_card() and not cuda_torch() else "no GPU here")
            print(f"fugu-ocr: {why}, so using the quick path (small reader; the PDF's own text where it checks out). "
                  "--reader full gives the full reader, about 11 s a page on a CPU.", file=sys.stderr)
            return args + quick_args()
        print(f"fugu-ocr: using the full reader on {device}. `fugu-ocr quick <pdf>` is the fast CPU path for clean PDFs.", file=sys.stderr)
    elif opt(args, "--reader", "line") == "line" and device == "cpu":
        print("fugu-ocr: warning: the full reader on a CPU takes about 11 s a page; `fugu-ocr quick <pdf>` is the CPU path", file=sys.stderr)
    return args


def needs_full(args):
    """The first of these options that only the full install (PyTorch) can serve, or None."""
    reader, device, engine = opt(args, "--reader"), opt(args, "--device"), opt(args, "--cpu-engine")
    if reader and reader != "strip":
        return f"--reader {'full' if reader == 'line' else reader}"
    if device and device != "cpu":
        return f"--device {device}"
    if engine and engine != "onnx":
        return f"--cpu-engine {engine}"
    own = {i + 1 for i, a in enumerate(args) if a in ("--strip-finder", "--strip-rec")}  # the small reader's weights are fine
    return next((a for i, a in enumerate(args) if a in ("--layout", "--layout-text", "--compile") or (a.endswith(".pt") and i not in own)), None)


def quick_args():
    """The quick path's reader options. The one place to change when the quick path gets its own launcher."""
    return QUICK + (["--text-layer=fast"] if weights.RELEASE["text_layer"] else [])


def reader_doc():
    return ast.get_docstring(ast.parse((weights.READER_DIR / "read_pdf.py").read_text(encoding="utf-8")))


def absolute(args):
    """The reader runs from another folder, so make the user's paths absolute. Its own weights/... names stay as they are."""
    out, path_next = [], False
    for i, a in enumerate(args):
        opt, eq, value = a.partition("=")
        if path_next:
            a = _abs(a)
        elif eq and opt in PATH_OPTIONS:
            a = f"{opt}={_abs(value)}"
        elif not a.startswith("-") and (i == 0 or a.lower().endswith((".pdf", ".pt"))):
            a = _abs(a)
        path_next = a in PATH_OPTIONS
        out.append(a)
    return out


def pdf_first(args):
    """The reader takes its first argument as the PDF; let people write options before it."""
    if args and args[0].startswith("-") and not {"--file-list", "--serve", "--submit"} & {a.partition("=")[0] for a in args}:
        for i, a in enumerate(args):
            if a.lower().endswith(".pdf") and args[i - 1] not in PATH_OPTIONS:
                return [a] + args[:i] + args[i + 1:]
    return args


def _abs(p):
    return p if p.startswith("weights/") and not os.path.exists(p) else os.path.abspath(p)


def warn_unknown(args):
    """The reader ignores a misspelled option without a word; say so here."""
    known = set(re.findall(r"--[a-z][a-z0-9-]*", reader_doc()))
    for a in args:
        name = a.partition("=")[0]
        if name.startswith("--") and name not in known and name not in OWN_OPTIONS + ("--charts",):
            print(f"fugu-ocr: warning: the reader does not know {name}; it will be ignored", file=sys.stderr)


def reader_command(args):
    """(argv, cwd) that runs the reader with these options."""
    run = weights.run_dir(weights.needed(args))
    return [sys.executable, str(run / "read_pdf.py"), *absolute(args)], run


def cmd_weights(args):
    reader = opt(args, "--reader", "full" if have_torch() else "small")
    if reader not in ("small", "full", "all"):
        sys.exit("fugu-ocr weights [--reader small|full|all]")
    names = sorted(weights.WEIGHTS) if reader == "all" else weights.needed(QUICK if reader == "small" else [])
    paths = weights.fetch(names)
    bad = weights.verify(names)
    for n in names:
        print(f"{'BAD ' if n in bad else 'ok  '} {weights.WEIGHTS[n]['size'] / 1e6:7.1f} MB  {Path(n).name}  {paths[n]}")
    if bad:
        sys.exit(f"fugu-ocr: sha256 mismatch: {', '.join(bad)}")
    return 0


def page_numbers(pdf, args):
    """The page numbers (from 1) a run with these options reads, or [] if the PDF cannot be opened here."""
    import pypdfium2
    try:
        doc = pypdfium2.PdfDocument(pdf)
        n = len(doc); doc.close()
    except Exception:
        return []
    m = re.fullmatch(r"(\d+)(?:-(\d+))?", opt(args, "--pages", "") or "")
    first, last = (int(m[1]), int(m[2] or m[1])) if m else (1, n)
    return list(range(max(first, 1), min(last, n) + 1))


def run_reader(args, capture=False):
    """Run the reader with these options. Returns (exit status, its standard output if capture else None).

    With a terminal on standard error and more than one page to read, one line there shows the progress; the reader's
    standard output is passed on unchanged.
    """
    command, cwd = reader_command(args)
    batch = {"--file-list", "--serve", "--submit"} & {a.partition("=")[0] for a in args}
    total = len(page_numbers(command[2], args)) if sys.stderr.isatty() and not batch else 0
    try:
        if total < 2:
            done = subprocess.run(command, cwd=cwd, stdout=subprocess.PIPE if capture else None)
            return done.returncode, done.stdout
        proc = subprocess.Popen(command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env={**os.environ, "PYTHONUNBUFFERED": "1"})
        lock, state = threading.Lock(), {"shown": False}

        def clear():
            if state["shown"]:
                sys.stderr.write("\r\033[K"); state["shown"] = False

        def notes():  # the reader's own messages: take the progress line away first, so that they start on a clean line
            for line in proc.stderr:
                with lock:
                    clear(); sys.stderr.write(line.decode("utf-8", "replace")); sys.stderr.flush()
        thread = threading.Thread(target=notes, daemon=True); thread.start()
        out, pages, first = [], 0, 0.0
        for line in proc.stdout:
            with lock:
                if capture:
                    out.append(line)
                else:
                    if sys.stdout.isatty():
                        clear(); sys.stderr.flush()
                    sys.stdout.buffer.write(line); sys.stdout.buffer.flush()
                if line.startswith(b"--- page "):
                    pages += 1
                    first = first or time.monotonic()
                if pages:
                    spent = time.monotonic() - first
                    rate = (pages - 1) / spent if spent > 0.5 else 0
                    eta = f", {rate:.1f} pages/s, about {(total - pages) / rate:.0f} s left" if rate else ""
                    sys.stderr.write(f"\r\033[Kpage {min(pages, total)}/{total}{eta}"); sys.stderr.flush(); state["shown"] = True
        status = proc.wait(); thread.join(5)
        with lock:
            clear(); sys.stderr.flush()
        return status, b"".join(out) if capture else None
    except KeyboardInterrupt:
        return 130, None


def read_command(args, quick=False):
    """fugu-ocr [quick] <pdf> [options]: run the reader, then write the HTML view if it was asked for."""
    own, with_charts = {}, "--charts" in args
    args = [a for a in args if a != "--charts"]
    if with_charts and not opt(args, "--json"):
        sys.exit('fugu-ocr: --charts adds "charts" to the --json records: add --json out.jsonl')
    for name in OWN_OPTIONS:
        if name in args[:-1]:
            i = args.index(name); own[name] = args[i + 1]; args = args[:i] + args[i + 2:]
    html, markdown = own.get("--html"), own.get("--format", "text") == "markdown"
    if own.get("--format", "text") not in ("text", "markdown"):
        sys.exit("fugu-ocr: --format is text or markdown")
    if markdown:
        if not have_torch():
            sys.exit(f"fugu-ocr: --format markdown needs the full reader, which this install does not have. Install the extra: {FULL}")
        args += [] if "--layout" in args else ["--layout"]  # the blocks come from the layout model, which the full reader runs
        args += [] if "--reader" in args else ["--reader", "line"]
    args = pdf_first(choose(args, quick))
    warn_unknown(args)
    if markdown and opt(args, "--reader", "line") != "line":
        sys.exit("fugu-ocr: --format markdown needs the full reader (add --reader full): the small reader has no layout step")
    if not html and not markdown and not with_charts:
        return run_reader(args)[0]
    with tempfile.TemporaryDirectory() as tmp:
        records = opt(args, "--json")
        if not records:
            records = os.path.join(tmp, "pages.jsonl"); args += ["--json", records]
        status = run_reader(args, capture=markdown)[0]
        if status == 0 and with_charts:
            try:
                add_charts(records, args[0])
            except Exception as exc:  # the read succeeded; the records stay as the reader wrote them
                print(f"fugu-ocr: charts were not added: {type(exc).__name__}: {exc}", file=sys.stderr)
        if status == 0:
            with open(records, encoding="utf-8") as f:
                pages = [json.loads(line) for line in f]
            if markdown:
                from . import markdown as md
                print("\n\n".join(md.page(p) for p in pages))
            if html:
                from . import view
                view.write(args[0], pages, html)
                print(f"fugu-ocr: wrote {html}", file=sys.stderr)
    return status


def add_charts(records, pdf):
    """Add each page's charts to the JSONL file the reader wrote, in place; say on stderr what was found."""
    from . import charts
    with open(records, "rb") as f:
        lines = charts.add(f.read().splitlines(), pdf)
    with open(records + ".tmp", "wb") as f:
        f.write(b"".join(line + b"\n" for line in lines))
    os.replace(records + ".tmp", records)
    found = [(json.loads(line)["page"], c) for line in lines for c in json.loads(line)["charts"]]
    read_ = [f"page {p}: {c['kind']}" for p, c in found if "kind" in c]
    print(f"fugu-ocr: charts: {'; '.join(read_) if read_ else 'none read'}"
          + (f" ({len(found) - len(read_)} refused)" if len(found) > len(read_) else ""), file=sys.stderr)


def demo(args):
    """The app with the bundled sample statement already read. With --no-open or --html F, or where no browser can be
    opened (over SSH, in a container): read the sample here, print its text, write the static HTML view (to F, or a
    temporary file) and exit."""
    from . import server
    if "--no-open" not in args and "--html" not in args and server.can_open_browser():
        return server.main(["--sample", *args], app=True)
    sample = Path(__file__).resolve().parent / "sample" / "statement.pdf"
    args = [a for a in args if a != "--no-open"]
    html = opt(args, "--html")
    if html:
        i = args.index("--html"); args = args[:i] + args[i + 2:]
    else:
        fd, html = tempfile.mkstemp(prefix="fugu-ocr-demo-", suffix=".html"); os.close(fd)
    status = read_command([str(sample), "--html", html] + args)
    if status == 0:
        print(f"\nThe page with the boxes of every line read: {html}")
    return status


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help", "help"):
        note = " and --text-layer=fast" if weights.RELEASE["text_layer"] else " alone (this build has no --text-layer)"
        print(USAGE.format(quick=note), end=""); return 0
    if args[0] == "--version":
        print(f"fugu-ocr {__version__} (reader {weights.RELEASE['release']})"); return 0
    if args[0] == "--reader-help":
        print(reader_doc()); return 0
    if args[0] == "weights":
        return cmd_weights(args[1:])
    if args[0] == "serve":
        from . import server
        return server.main(args[1:])
    if args[0] == "app":
        from . import server
        return server.main(args[1:], app=True)
    if args[0] == "demo":
        return demo(args[1:])
    quick = args[0] == "quick" or "--quick" in args
    args = [a for a in (args[1:] if args[0] == "quick" else args) if a != "--quick"]
    if quick and not weights.RELEASE["text_layer"]:
        print("fugu-ocr: note: this build has no --text-layer; quick uses the small reader alone", file=sys.stderr)
    modes = {"--file-list", "--submit", "--serve"} & {a.partition("=")[0] for a in args}
    if modes:  # the reader's batch and spool modes, as they are; the spool's client takes no reader options
        if "--charts" in args:
            print("fugu-ocr: --charts applies to one PDF at a time (and to the HTTP service's charts=true); ignored here", file=sys.stderr)
            args = [a for a in args if a != "--charts"]
        if modes != {"--submit"}:
            args = choose(args, quick)
            warn_unknown(args)
        return run_reader(args)[0]
    return read_command(args, quick)


if __name__ == "__main__":
    sys.exit(main())
