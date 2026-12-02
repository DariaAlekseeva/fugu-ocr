#!/usr/bin/env python3
"""Copy the reader's code from a Fugu OCR release folder into this package.

    python tools/sync_from_release.py <release_dir>

The release folder holds the reader (read_pdf.py and its modules), weights/, SHA256SUMS and, in newer builds, MANIFEST.json
naming each file "code" or "weights". Every file is checked against SHA256SUMS first; nothing is copied if one differs.
Code goes to src/fugu_ocr/_reader/ byte for byte (never edit it there); the weights stay out of the repository and only
their names, sizes and sha256 are recorded in _reader/release.json, which the downloader verifies against.
The release's model card (README.md, REFERENCE.md, CHANGELOG.md, assets/) is not copied: it lives with the weights.
"""
import hashlib, json, shutil, sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEST = REPO / "src" / "fugu_ocr" / "_reader"
NOT_COPIED = {"README.md", "REFERENCE.md", "CHANGELOG.md", "MANIFEST.json"}  # and assets/: the model card and its pictures
TO_REPO_ROOT = ("LICENSE.md", "THIRD_PARTY_NOTICES.md")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_sums(release):
    sums = {}
    for line in (release / "SHA256SUMS").read_text().splitlines():
        if line.strip():
            digest, name = line.split(None, 1)
            sums[name.strip().lstrip("*").removeprefix("./")] = digest
    return sums


def manifest_kinds(release):
    """{path: "code" | "weights"} from MANIFEST.json, or None if the release has none."""
    path = release / "MANIFEST.json"
    if not path.exists():
        return None
    files = json.loads(path.read_text())
    if isinstance(files, dict) and "files" in files:
        files = files["files"]
    if isinstance(files, list):
        files = {f["path"]: f.get("kind") or f.get("type") or f.get("class") for f in files}
    if not isinstance(files, dict):
        sys.exit(f"{path}: expected a map or list of files, found {type(files).__name__}")
    kinds = {}
    for name, kind in files.items():
        if isinstance(kind, dict):
            kind = kind.get("kind") or kind.get("type") or kind.get("class")
        if kind not in ("code", "weights"):
            sys.exit(f"{path}: {name}: kind {kind!r} is neither 'code' nor 'weights'; update this tool for the new format")
        kinds[name.removeprefix("./")] = kind
    return kinds


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    release = Path(sys.argv[1]).resolve()
    sums = read_sums(release)
    sums.pop("SHA256SUMS", None)
    kinds = manifest_kinds(release) or {n: "weights" if n.startswith("weights/") else "code" for n in sums}
    kinds.pop("SHA256SUMS", None); kinds.pop("MANIFEST.json", None)
    if set(kinds) - set(sums):
        sys.exit(f"no sha256 in SHA256SUMS for: {sorted(set(kinds) - set(sums))}")
    on_disk = {p.relative_to(release).as_posix() for p in release.rglob("*") if p.is_file() and "__pycache__" not in p.parts}
    extra = on_disk - set(sums) - {"SHA256SUMS", "MANIFEST.json"}
    if extra:
        sys.exit(f"files in the release that SHA256SUMS does not list: {sorted(extra)}")
    for name, digest in sorted(sums.items()):
        if not (release / name).is_file():
            sys.exit(f"{name}: listed in SHA256SUMS but missing")
        if sha256(release / name) != digest:
            sys.exit(f"{name}: sha256 differs from SHA256SUMS; nothing copied")

    code = sorted(n for n, k in kinds.items() if k == "code" and n not in NOT_COPIED and not n.startswith("assets/"))
    weights = sorted(n for n, k in kinds.items() if k == "weights")
    if "read_pdf.py" not in code or not weights:
        sys.exit("this does not look like a release folder (no read_pdf.py, or no weights)")
    if DEST.exists():
        shutil.rmtree(DEST)
    for name in code:
        (DEST / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(release / name, DEST / name)
    (DEST / "SHA256SUMS").write_text("".join(f"{sums[n]}  {n}\n" for n in code))
    for name in TO_REPO_ROOT:
        if name in code:
            shutil.copyfile(release / name, REPO / name)
    reader = (release / "read_pdf.py").read_text(encoding="utf-8")
    info = {
        "release": release.name,
        "text_layer": "--text-layer" in reader and "--text-layer option is not included" not in reader,
        "weights": {n: {"sha256": sums[n], "size": (release / n).stat().st_size} for n in weights},
    }
    (DEST / "release.json").write_text(json.dumps(info, indent=1) + "\n")
    total = sum(w["size"] for w in info["weights"].values())
    print(f"{release.name}: {len(code)} code files copied, {len(weights)} weights recorded ({total / 1e6:.0f} MB), "
          f"text layer {'included' if info['text_layer'] else 'not included'}")


if __name__ == "__main__":
    main()
