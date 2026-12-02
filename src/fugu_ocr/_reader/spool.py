import fcntl, glob, json, os, re, shutil, sys, time
from pathlib import Path

DIRS = ("in", "work", "out", "done", "failed")

def layout(root):
    root = Path(root)
    for d in DIRS: (root / d).mkdir(parents=True, exist_ok=True)
    return root

def _is_pdf(name): return name.lower().endswith(".pdf") and not name.startswith(".")

def _write(path, text):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp"); tmp.write_text(text, encoding="utf-8"); os.replace(tmp, path)

class Spool:
    def __init__(s, root):
        s.root = layout(root); s.out = s.root / "out"; name = f"{os.getpid()}-{time.time_ns():x}"
        hidden = s.root / "work" / f".{name}"; hidden.mkdir()
        s.lock = open(hidden / ".lock", "w"); fcntl.flock(s.lock, fcntl.LOCK_EX); s.own = s.root / "work" / name; os.rename(hidden, s.own)
        s.requeued = s.requeue_dead()
    def requeue_dead(s):
        n = 0
        for d in sorted((s.root / "work").iterdir()):
            if d == s.own or d.name.startswith("."): continue
            if d.is_file():
                if _is_pdf(d.name): os.replace(d, s.root / "in" / d.name); n += 1
                continue
            try:
                with open(d / ".lock", "a") as lock:
                    try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except OSError: continue
                    for f in sorted(d.iterdir()):
                        if _is_pdf(f.name): os.replace(f, s.root / "in" / f.name); n += 1
                    shutil.rmtree(d, ignore_errors=True)
            except OSError: continue
        return n
    def waiting(s): return sorted((f for f in os.scandir(s.root / "in") if _is_pdf(f.name)), key=lambda f: (f.stat().st_mtime_ns, f.name))
    def queue_length(s):
        try: return len(s.waiting())
        except OSError: return 0
    def claim(s):
        try: names = [f.name for f in s.waiting()]
        except FileNotFoundError: names = []
        for name in names:
            if (s.own / name).exists(): continue
            try: os.rename(s.root / "in" / name, s.own / name)
            except FileNotFoundError: continue
            return s.own / name
        return None
    def finish(s, work, err):
        stem = work.stem; e = s.root / "failed" / (stem + ".err")
        if err is None: e.unlink(missing_ok=True); os.replace(work, s.root / "done" / work.name)
        else:
            (s.out / (stem + ".jsonl")).unlink(missing_ok=True); m = re.match(r"page (\d+): ", err)
            _write(e, json.dumps({"document": work.name, "page": int(m[1]) if m else None, "error": err}, ensure_ascii=False) + "\n")
            os.replace(work, s.root / "failed" / work.name)
    def status(s, d): _write(s.root / "status.json", json.dumps(d, indent=1) + "\n")
    def release(s):
        for f in sorted(s.own.iterdir()):
            if _is_pdf(f.name): os.replace(f, s.root / "in" / f.name)
        shutil.rmtree(s.own, ignore_errors=True); s.lock.close()

def submit(root, pdf, wait=False, timeout=0.0, poll=0.1):
    root = layout(root); pdf = Path(pdf); name = pdf.name
    if not _is_pdf(name) or not pdf.is_file(): raise ValueError(f"{pdf}: not a PDF file (the name must end in .pdf)")
    target = root / "in" / name; out = root / "out" / (pdf.stem + ".jsonl"); err = root / "failed" / (pdf.stem + ".err")
    if target.exists() or any((root / "work").glob(f"*/{glob.escape(name)}")): raise ValueError(f"{name}: a document of that name is already waiting or being read in {root}")
    out.unlink(missing_ok=True); err.unlink(missing_ok=True)
    tmp = root / "in" / f".{name}.{os.getpid()}.tmp"; shutil.copyfile(pdf, tmp); os.replace(tmp, target)
    t0 = time.monotonic()
    while wait:
        if out.exists(): return out.read_text(encoding="utf-8"), None
        if err.exists(): return None, json.loads(err.read_text(encoding="utf-8"))
        if timeout and time.monotonic() - t0 > timeout: raise TimeoutError(f"{name}: no result within {timeout:g} s (is a daemon running on {root}?)")
        time.sleep(poll)
    return None, None

def submit_main(argv):
    import argparse
    p = argparse.ArgumentParser(prog="read_pdf.py --submit", allow_abbrev=False)
    p.add_argument("--submit", required=True, metavar="SPOOL"); p.add_argument("pdf"); p.add_argument("--wait", action="store_true"); p.add_argument("--timeout", type=float, default=0.0)
    o = p.parse_args(argv)
    try: text, err = submit(o.submit, o.pdf, o.wait, o.timeout)
    except (ValueError, TimeoutError, OSError) as exc: print(exc, file=sys.stderr); return 2
    if err is not None: print(f"{err['document']}: {err['error']}", file=sys.stderr); return 1
    if text is not None: sys.stdout.write(text)
    return 0
