"""Charts drawn as vectors in a PDF: their numbers, read from the page's drawing paths and text (chart_vec.py on
pdfgeom.py, pypdfium2 only). Not charts in pictures or scans: those have no paths to read.

read(pdf, pages) runs the chart reader in a process of its own, so that a page that takes too long can be stopped: that
page gets [{"refused": "took too long"}] and the pages after it go on in a new process. A page the reader fails on gets
a refusal too. Nothing here can fail the reading of the document.

A page's charts: [{"region": [x0, y0, x1, y1], "kind": "bars" | "lines" | "bars and lines" | "pie", ...chart_vec's
reading}] or, for a region that looked like a chart and was not read, {"region", "refused": why}. Boxes are PDF points
from the page's top-left corner, as the reader's line boxes.
"""
import json, os, queue, re, subprocess, sys, threading

LIMIT = float(os.environ.get("FUGU_OCR_CHART_SECONDS", 5))  # seconds a page may take; one pathological page took 17 s
STARTUP = 60.0   # for the process to start (imports), before its first page
RUNNING = set()  # the chart processes alive now, for stop_all()


def read(pdf, pages, limit=LIMIT):
    """{page number (from 1): [chart, ...]} for these pages of the PDF at path pdf."""
    todo, found = sorted(set(pages)), {}
    while todo:
        proc = subprocess.Popen([sys.executable, "-m", "fugu_ocr.charts", str(pdf), *map(str, todo)],
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        RUNNING.add(proc)
        lines = queue.Queue()
        threading.Thread(target=lambda: ([lines.put(l) for l in proc.stdout], lines.put(None)), daemon=True).start()
        ready = False
        try:
            while todo:
                try:
                    line = lines.get(timeout=limit if ready else STARTUP)
                except queue.Empty:
                    found[todo.pop(0)] = [{"refused": "took too long"}]
                    break  # stop this process; the next page starts a new one
                if line is None:  # the process ended: it could not open the PDF, or died on this page
                    why = "the chart reader stopped on this page" if ready else "the chart reader could not open this file"
                    found[todo.pop(0)] = [{"refused": why}]
                    if not ready:
                        found.update((p, [{"refused": why}]) for p in todo); todo = []
                    break
                msg = json.loads(line)
                if "ready" in msg:
                    ready = True
                    continue
                found[msg["page"]] = msg["charts"]
                todo.remove(msg["page"])
        finally:
            proc.kill(); proc.wait(); RUNNING.discard(proc)
    return found


def stop_all():
    for proc in list(RUNNING):
        proc.kill()


def splice(line, charts):
    """A page's JSON record (bytes, one line) with "charts" added at its end; the reader's bytes before it unchanged."""
    line = line.rstrip(b"\r\n")
    assert line.endswith(b"}"), "not a JSON object"
    return line[:-1] + b', "charts": ' + json.dumps(charts).encode() + b"}"


def add(lines, pdf, limit=LIMIT):
    """JSONL records (a list of byte lines) -> the same lines with each page's charts added."""
    pages = [int(re.match(rb'\{"page": (\d+)', line)[1]) for line in lines]
    found = read(pdf, pages, limit)
    return [splice(line, found.get(p, [])) for line, p in zip(lines, pages)]


def page_charts(doc, i):
    """The charts of page i (from 0) of an open pypdfium2 document."""
    from . import chart_vec, pdfgeom
    refused = []
    got = chart_vec.charts(pdfgeom.page(doc, i), refused=refused)
    box = lambda b: [round(float(v), 1) for v in b]
    kind = lambda g: "pie" if "pie" in g else " and ".join(k for k in ("bars", "lines") if k in g)
    return ([{"region": box(r), "kind": kind(g), **g} for r, g in got] +
            [{"region": box(r), "refused": why} for r, why in refused])
