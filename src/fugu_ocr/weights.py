"""Where the reader's weights come from, and the folder the reader is run from.

The weights are not in the Python package. They are downloaded once from the Hugging Face model repository, checked against
the sha256 recorded in _reader/release.json, and kept in FUGU_OCR_HOME (default ~/.cache/fugu-ocr). FUGU_OCR_WEIGHTS=<dir>
uses a local weights folder instead and downloads nothing.
"""
import hashlib, json, os, sys, urllib.error, urllib.request
from pathlib import Path

READER_DIR = Path(__file__).resolve().parent / "_reader"
RELEASE = json.loads((READER_DIR / "release.json").read_text())
WEIGHTS = RELEASE["weights"]  # {"weights/<file>": {"sha256", "size"}}

HF_REPO = "fugu-ai/fugu-ocr"
# PLACEHOLDER until the weights are uploaded: replace "main" by the commit hash of the upload, so that a given version
# of this package always fetches the same files. The sha256 check below holds either way.
HF_REVISION = "b66a74a71a91ab3361e4b55984bd5544258f335b"      # the release commit on huggingface.co/fugu-ai/fugu-ocr; the sha256 of every file is checked as well

SMALL_READER = ("weights/tinyfinder_v1.onnx", "weights/striprec_ht16_p2f_masked_fbn.masked.onnx")  # all it needs on a CPU
SMALL_READER_TORCH = ("weights/tinyfinder_v1.pt", "weights/striprec_ht16_p2f_masked_fbn.pt")  # on a GPU, or --cpu-engine torch
EARLIER = ("weights/lbm3.", "weights/striprec_ht16_p2d_ctc_gt.")  # kept in the release for --line-weights / --strip-rec


def needed(reader_args):
    """The weight files a run with these reader options needs: two small graphs for the small reader on a CPU, else all current ones."""
    args = list(reader_args)
    value = lambda name, default: args[args.index(name) + 1] if name in args[:-1] else default
    if value("--reader", "line") != "strip":
        names = {n for n in WEIGHTS if not n.startswith(EARLIER)}
    else:
        on_onnx = value("--device", None) == "cpu" and value("--cpu-engine", "onnx") == "onnx"
        names = {n for n in WEIGHTS if n in SMALL_READER + (() if on_onnx else SMALL_READER_TORCH)}
    return sorted(names | {n for n in WEIGHTS if any(n.split(".")[0] in a for a in args)})  # e.g. --line-weights weights/lbm3.pt


def home():
    return Path(os.environ.get("FUGU_OCR_HOME") or Path.home() / ".cache" / "fugu-ocr")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _download(name, dest):
    """Fetch one file to dest; it only gets that name once its sha256 has matched."""
    base = os.environ.get("FUGU_OCR_WEIGHTS_URL") or f"https://huggingface.co/{HF_REPO}/resolve/{HF_REVISION}"
    url = f"{base.rstrip('/')}/{name}"
    part = dest.with_name(f".{dest.name}.{os.getpid()}.part")
    h = hashlib.sha256()
    print(f"fugu-ocr: downloading {name} ({WEIGHTS[name]['size'] / 1e6:.1f} MB)", file=sys.stderr)
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "fugu-ocr"}), timeout=60) as r, open(part, "wb") as f:
            for block in iter(lambda: r.read(1 << 20), b""):
                h.update(block); f.write(block)
        if h.hexdigest() != WEIGHTS[name]["sha256"]:
            raise SystemExit(f"fugu-ocr: {url}: sha256 is {h.hexdigest()}, expected {WEIGHTS[name]['sha256']}. Refusing to use this file.")
        os.replace(part, dest)
    except (urllib.error.URLError, OSError) as exc:
        raise SystemExit(f"fugu-ocr: could not download {url}: {exc}\n"
                         "Set FUGU_OCR_WEIGHTS=<folder> to use weights you already have.") from None
    finally:
        part.unlink(missing_ok=True)


def fetch(names):
    """Make sure these weight files are present; return {name: path}. Downloads what is missing."""
    local = os.environ.get("FUGU_OCR_WEIGHTS")
    if local:
        root = Path(local).resolve()
        missing = [n for n in names if not (root / Path(n).name).is_file()]
        if missing:
            raise SystemExit(f"fugu-ocr: FUGU_OCR_WEIGHTS={local} lacks: {', '.join(Path(n).name for n in missing)}")
        return {n: root / Path(n).name for n in names}
    blobs = home() / "blobs"  # one file per sha256, so a file that is there has been verified
    blobs.mkdir(parents=True, exist_ok=True)
    paths = {n: blobs / WEIGHTS[n]["sha256"] for n in names}
    for name, path in paths.items():
        if not path.is_file():
            _download(name, path)
    return paths


def verify(names):
    """Hash the files again; return the names whose sha256 is wrong or that are missing (does not download)."""
    local = os.environ.get("FUGU_OCR_WEIGHTS")
    bad = []
    for n in names:
        path = Path(local).resolve() / Path(n).name if local else home() / "blobs" / WEIGHTS[n]["sha256"]
        if not path.is_file() or sha256(path) != WEIGHTS[n]["sha256"]:
            bad.append(n)
    return bad


def _link(target, link):
    if link.is_symlink() and os.readlink(link) == str(target):
        return
    tmp = link.with_name(f".{link.name}.{os.getpid()}.tmp")
    tmp.unlink(missing_ok=True)
    os.symlink(target, tmp); os.replace(tmp, link)


def run_dir(names):
    """A folder that looks like the release folder: links to the reader's code and a weights/ folder.

    The reader looks for weights/ in the working directory and next to read_pdf.py, and may write files next to the
    weights, so it is run from here and the installed package stays untouched.
    """
    paths = fetch(names)
    local = os.environ.get("FUGU_OCR_WEIGHTS")
    key = hashlib.sha256(f"{READER_DIR}|{Path(local).resolve() if local else ''}".encode()).hexdigest()[:12]
    run = home() / "run" / f"{RELEASE['release']}-{key}"
    (run / "weights").mkdir(parents=True, exist_ok=True)
    for entry in READER_DIR.iterdir():
        if entry.name != "__pycache__":
            _link(entry, run / entry.name)
    for name, path in paths.items():
        _link(path, run / name)
    return run
