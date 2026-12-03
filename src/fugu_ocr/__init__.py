"""Fugu OCR: a command line, a Python function and a small HTTP service around the Fugu OCR reader."""
__version__ = "0.1.2"


def read(path, reader="auto", **options):
    """Read a PDF and return its pages: a list of dicts, the records `fugu-ocr <pdf> --json` writes.
    In a page's "lines", the cells of one table row carry the same "row" number.

    reader: "auto" (the full reader if it is installed and this machine has a GPU, else the quick path), "quick" or
    "full" (needs the extra, fugu-ocr[full]).
    options are the reader's command-line options with underscores for dashes: read(p, pages="1-3", threads=2,
    layout=True) passes --pages 1-3 --threads 2 --layout.
    charts=True adds each page's "charts": the numbers of charts drawn as vectors in the PDF (fugu-ocr --charts).

    Each call starts the reader in a process of its own (the models load every time), so for many documents use the
    HTTP service (`fugu-ocr serve`) or the command's --file-list. Raises RuntimeError if the PDF cannot be read.
    """
    import json, os, subprocess, tempfile
    from . import cli
    if reader not in ("auto", "quick", "full"):
        raise ValueError('reader must be "auto", "quick" or "full"')
    with_charts = options.pop("charts", False)
    args = [os.fspath(path)] + (["--reader", "line"] if reader == "full" else [])
    for name, value in options.items():
        if value is not False and value is not None:
            args += ["--" + name.replace("_", "-")] + ([] if value is True else [str(value)])
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "pages.jsonl")
        try:
            with open(os.devnull, "w") as quiet, cli.stderr_to(quiet):
                command, cwd = cli.reader_command(cli.pdf_first(cli.choose(args + ["--json", out], quick=reader == "quick")))
        except SystemExit as exc:  # the weights are missing and could not be fetched
            raise RuntimeError(str(exc)) from None
        done = subprocess.run(command, cwd=cwd, capture_output=True, text=True)
        if done.returncode or not os.path.exists(out):
            raise RuntimeError(f"fugu-ocr could not read {path}: {done.stderr.strip()[-2000:]}")
        with open(out, "rb") as f:
            lines = f.read().splitlines()
        if with_charts:
            from . import charts
            try:
                lines = charts.add(lines, os.fspath(path))
            except Exception:  # a chart failure never fails the read: the pages come without "charts"
                pass
        return [json.loads(line) for line in lines]
