"""The fugu-ocr command: a thin front for the reader (read_pdf.py), which is run unchanged in its own process."""
import ast, os, re, subprocess, sys
from pathlib import Path

from . import __version__, weights

USAGE = """\
fugu-ocr <file.pdf> [reader options]         read a PDF with the full reader (best on a GPU; slow on a CPU)
fugu-ocr quick <file.pdf> [reader options]   CPU path for clean, born-digital PDFs: the small reader{quick}
fugu-ocr serve [--host H] [--port P] [...]   HTTP service on this machine (fugu-ocr serve --help)
fugu-ocr weights [--reader small|full|all]   download the weights now and check their sha256

Common reader options:
  --json out.jsonl     also write one JSON line per page (text, lines with boxes and confidences)
  --pages A-B          pages to read, counted from 1
  --reader strip       the small reader      --device cuda|mps|cpu      --threads N
  --layout             label blocks (heading, text, table, ...) in reading order (full reader)
fugu-ocr --reader-help prints every reader option. fugu-ocr --version prints the version.

Weights are downloaded on first use to FUGU_OCR_HOME (default ~/.cache/fugu-ocr).
FUGU_OCR_WEIGHTS=<folder> uses a local weights folder instead.
"""
QUICK = ["--reader", "strip", "--device", "cpu"]
PATH_OPTIONS = ("--json", "--file-list", "--output-dir", "--serve", "--submit", "--line-weights", "--strip-finder", "--strip-rec")


def quick_args():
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
        if name.startswith("--") and name not in known:
            print(f"fugu-ocr: warning: the reader does not know {name}; it will be ignored", file=sys.stderr)


def reader_command(args):
    """(argv, cwd) that runs the reader with these options."""
    run = weights.run_dir(weights.needed(args))
    return [sys.executable, str(run / "read_pdf.py"), *absolute(args)], run


def cmd_weights(args):
    reader = args[args.index("--reader") + 1] if "--reader" in args[:-1] else "full"
    if reader not in ("small", "full", "all"):
        sys.exit("fugu-ocr weights [--reader small|full|all]")
    names = sorted(weights.WEIGHTS) if reader == "all" else weights.needed(["--reader", "strip"] if reader == "small" else [])
    paths = weights.fetch(names)
    bad = weights.verify(names)
    for n in names:
        print(f"{'BAD ' if n in bad else 'ok  '} {weights.WEIGHTS[n]['size'] / 1e6:7.1f} MB  {Path(n).name}  {paths[n]}")
    if bad:
        sys.exit(f"fugu-ocr: sha256 mismatch: {', '.join(bad)}")
    return 0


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
    if args[0] == "quick" or "--quick" in args:
        args = [a for a in args[1:] if a != "--quick"] if args[0] == "quick" else [a for a in args if a != "--quick"]
        if not weights.RELEASE["text_layer"]:
            print("fugu-ocr: note: this build has no --text-layer; quick uses the small reader alone", file=sys.stderr)
        args = args + quick_args()  # after the user's options: the reader takes the first of a repeated option
    args = pdf_first(args)
    warn_unknown(args)
    command, cwd = reader_command(args)
    try:
        return subprocess.run(command, cwd=cwd).returncode
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
