"""Fugu OCR on a Hugging Face Space (CPU): the small reader on the first pages of a PDF or a picture.

Each request runs the fugu-ocr command in a process of its own, in a temporary folder that is removed when the request
ends, together with the uploaded file. Nothing is written to disk to keep, and nothing is shared between visitors; a
visitor's last file stays in that visitor's session memory only, so that it can be read again in the other mode.
"""
import base64, hashlib, io, json, os, subprocess, sys, tempfile, time
from pathlib import Path

import gradio as gr
import pypdfium2 as pdfium
from fugu_ocr.server import picture_to_pdf
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
EXAMPLES = ["scan.pdf", "statement.pdf", "bar_chart.pdf"]
SHIPPED = {hashlib.sha256((HERE / "examples" / f).read_bytes()).digest() for f in EXAMPLES}  # Gradio's copies stay
MAX_PAGES, MAX_MB = 5, 20


def cpus():
    """Cores this container may use: its cgroup quota, else its CPU affinity (os.cpu_count() gives the host's)."""
    try:
        quota, period = open("/sys/fs/cgroup/cpu.max").read().split()[:2]
        if quota != "max": return max(1, int(int(quota) / int(period)))
    except (OSError, ValueError): pass
    try: return len(os.sched_getaffinity(0))
    except AttributeError: return os.cpu_count() or 1


AT_ONCE = 3 if cpus() >= 8 else 1       # free hardware (2 cores): one document at a time; CPU Upgrade (8 cores): three, 2 threads each
CLI = [sys.executable, "-c", "import sys; from fugu_ocr.cli import main; sys.exit(main())"]
MODES = ["Auto", "OCR only"]  # Auto = fugu-ocr quick: the small reader, and the PDF's own text where it checks out
PDF_TEXT, PIXELS, CHART, REFUSED = "#1F7A8C", "#E07A1F", "#0E1B2A", "#C0392B"
WIDTH = 1400  # page pictures are drawn this wide at most, in pixels

subprocess.run(CLI + ["weights", "--reader", "small"], capture_output=True)  # fetch the weights once, at start


def run_reader(pdf, mode, charts, out):
    pages = ["--pages", f"1-{MAX_PAGES}", "--threads", "2", "--json", out] + (["--charts"] if charts else [])
    args = ["quick", pdf] if mode == "Auto" else [pdf, "--reader", "small"]  # the small reader alone: no text layer
    try:
        done = subprocess.run(CLI + args + pages, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, timeout=300)
    except subprocess.TimeoutExpired:
        raise gr.Error("Reading took too long and was stopped. Try a shorter document.")
    if done.returncode or not os.path.exists(out):
        print(done.stderr[-2000:], file=sys.stderr)
        raise gr.Error("The reader could not read this file.")
    with open(out, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def how(record, mode, is_pdf):
    path = record.get("path") or "ocr"
    if not is_pdf:
        return "picture read by OCR"
    if mode == "OCR only" or path == "ocr":
        return "read by OCR" if mode == "OCR only" else "read by OCR (the PDF's own text was not used)"
    return "text from the PDF, pictures read by OCR" if "pixels" in path else "text from the PDF"


def dashed(draw, box, colour, width, dash=10):
    x0, y0, x1, y1 = box
    for a, b, horizontal in (((x0, y0), x1, True), ((x0, y1), x1, True), ((x0, y0), y1, False), ((x1, y0), y1, False)):
        start = a[0] if horizontal else a[1]
        for s in range(int(start), int(b), dash * 2):
            e = min(s + dash, b)
            draw.line([(s, a[1]), (e, a[1])] if horizontal else [(a[0], s), (a[0], e)], fill=colour, width=width)


def chart_values(chart):
    return len(chart.get("bars", [])) + len(chart.get("pie", [])) + sum(len(l["points"]) for l in chart.get("lines", []))


def draw_page(picture, record, scale):
    """The page picture with a box around each line (by where its text came from) and each chart region."""
    page = picture.convert("RGBA")
    layer = Image.new("RGBA", page.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    width = max(2, round(picture.width / 700))
    for line in record.get("lines", []):
        colour = PDF_TEXT if line.get("source") == "pdf" else PIXELS
        box = [v * scale for v in line["box"]]
        draw.rectangle(box, outline=colour, fill=colour + "22", width=width)
    font = ImageFont.load_default(size=max(14, picture.width // 60))
    for chart in record.get("charts", []):
        box = [v * scale for v in chart["region"]]
        if "refused" in chart:
            colour, tag = REFUSED, "chart found, not read"
            dashed(draw, box, colour, width + 1)
        else:
            colour, tag = CHART, f"chart: {chart['kind']}, {chart_values(chart)} values"
            draw.rectangle(box, outline=colour, width=width + 1)
        x, y = box[0] + width, box[1] + width
        tx0, ty0, tx1, ty1 = draw.textbbox((x + 6, y + 4), tag, font=font)
        draw.rectangle([x, y, tx1 + 6, ty1 + 4], fill=colour)
        draw.text((x + 6, y + 4), tag, fill="white", font=font)
    return Image.alpha_composite(page, layer).convert("RGB")


def number(v):
    return "" if v is None else f"{v:,.6g}" if isinstance(v, (int, float)) else str(v)


def chart_table(record):
    """Rows for the Charts tab and the notes, in words."""
    rows, notes = [], []
    tick = {True: "✓", False: "✗", None: "–"}
    for n, chart in enumerate(record.get("charts", []), 1):
        if "refused" in chart:
            notes.append(f"Chart {n}: found but not read: {chart['refused']}.")
            continue
        for bar in chart.get("bars", []):
            rows.append([n, bar.get("label") or "", number(bar.get("value")), bar.get("printed") or "",
                         number(bar.get("measured")), tick[bar.get("agrees")]])
        for k, line in enumerate(chart.get("lines", []), 1):
            for j, p in enumerate(line["points"], 1):
                rows.append([n, p.get("label") or f"line {k}, point {j}", number(p.get("value")), p.get("printed") or "",
                             number(p.get("measured")), tick[p.get("agrees")]])
        for k, part in enumerate(chart.get("pie", []), 1):
            rows.append([n, part.get("label") or f"part {k}", f"{part['share']:.1%}", part.get("printed") or "",
                         f"{part['share']:.1%}", tick[part.get("agrees")]])
        agree, of = chart.get("check", [0, 0])
        notes.append(f"Chart {n} ({chart['kind']}): printed and measured values agree on {agree} of {of} marks."
                     + "".join(f" {note[0].upper()}{note[1:]}." for note in chart.get("notes", [])))
    if not record.get("charts"):
        notes.append("No chart found on this page. Charts are read from the PDF's own drawing (vector charts); "
                     "charts in scans and pictures are not read.")
    return rows, "\n\n".join(notes)


def take(upload, kept):
    """The uploaded file's bytes; the file itself is deleted (Gradio's shared copies of the examples are not).
    kept = (path, bytes) of this visitor's last file, held in memory so that it can be read again in the other mode."""
    if not upload:
        raise gr.Error("Choose a PDF, PNG or JPEG first.")
    upload = Path(upload)
    if not upload.exists():
        if kept and kept[0] == str(upload):
            return kept[1]
        raise gr.Error("This file is no longer here: upload it again.")
    try:
        if upload.stat().st_size > MAX_MB * 1024 * 1024:
            raise gr.Error(f"This file is larger than {MAX_MB} MB.")
        return upload.read_bytes()
    finally:
        if hashlib.sha256(upload.read_bytes()).digest() not in SHIPPED:
            upload.unlink()
            try:
                upload.parent.rmdir()
            except OSError:
                pass


def read_document(upload, mode, kept, progress=gr.Progress()):
    data = take(upload, kept)
    kept = (str(upload), data)
    is_pdf = data.startswith(b"%PDF")
    if not is_pdf:
        if not data.startswith((b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff")):
            raise gr.Error("This is not a PDF, PNG or JPEG file.")
        try:
            data = picture_to_pdf(data)
        except Exception:
            raise gr.Error("This picture could not be opened.")
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="fugu-space-") as tmp:
        pdf = os.path.join(tmp, "document.pdf")
        Path(pdf).write_bytes(data)
        try:
            doc = pdfium.PdfDocument(pdf)
        except pdfium.PdfiumError:
            raise gr.Error("This PDF could not be opened: it is damaged or protected by a password.")
        total = len(doc)
        progress(0.1, desc=f"Reading {min(total, MAX_PAGES)} page(s)")
        records = run_reader(pdf, mode, is_pdf, os.path.join(tmp, "pages.jsonl"))
        progress(0.8, desc="Drawing the pages")
        pages = []
        for record in records:
            page = doc[record["page"] - 1]
            scale = min(3.0, WIDTH / page.get_width())
            pages.append((draw_page(page.render(scale=scale).to_pil(), record, scale), record))
        doc.close()
    seconds = time.monotonic() - started
    ways = {}
    for _, record in pages:
        ways.setdefault(how(record, mode, is_pdf), []).append(str(record["page"]))
    summary = (f"**{len(pages)} page{'s' * (len(pages) != 1)} read in {seconds:.1f} s** ({mode}). "
               + "; ".join(f"{'pages' if len(p) > 1 else 'page'} {', '.join(p)}: {w}" for w, p in ways.items()) + ".")
    if total > MAX_PAGES:
        summary += f" Only the first {MAX_PAGES} of its {total} pages were read."
    slider = gr.Slider(minimum=1, maximum=max(len(pages), 2), value=1, step=1, visible=len(pages) > 1, interactive=True)
    return (pages, kept, summary, slider, *show(pages, 1))


def show(pages, n):
    if not pages:
        return "", "", None, [], ""
    picture, record = pages[int(n) - 1]
    rows, notes = chart_table(record)
    return as_html(picture), record["text"], record, rows, notes


def as_html(picture):
    """The page picture inline, so that no output file is written for it."""
    out = io.BytesIO()
    picture.save(out, "JPEG", quality=90)
    return f'<img class="page" alt="The page with a box around each line read" src="data:image/jpeg;base64,{base64.b64encode(out.getvalue()).decode()}">'


THEME = gr.themes.Soft(
    primary_hue=gr.themes.Color(c50="#E8F4F6", c100="#C9E5EA", c200="#9FD0D9", c300="#6DB5C2", c400="#3F98A8",
                                c500="#1F7A8C", c600="#1A6878", c700="#155563", c800="#10434E", c900="#0C323B",
                                c950="#0E1B2A"),
    neutral_hue="slate", font=[gr.themes.GoogleFont("Inter"), gr.themes.Font("ui-sans-serif"), gr.themes.Font("system-ui"), gr.themes.Font("sans-serif")])
CSS = """
.banner {background: #0E1B2A; color: #E6EEF2; border-radius: 12px; padding: 20px 24px; border-left: 6px solid #1F7A8C}
.banner h1 {color: #FFFFFF; margin: 0 0 6px; font-size: 1.6rem}
.banner p {margin: 4px 0; color: #C9D6DD}
.banner a {color: #6DD3E3}
.banner b, .banner strong {color: #FFFFFF !important}
.banner p {color: #C9D6DD !important}
.banner code {background: #1B2C3F; color: #E6EEF2; padding: 1px 6px; border-radius: 4px}
.page {width: 100%; height: auto; border: 1px solid var(--border-color-primary); border-radius: 8px}
.legend span {display: inline-block; margin-right: 18px; white-space: nowrap}
.legend i {display: inline-block; width: 14px; height: 14px; margin-right: 6px; vertical-align: -2px; border-radius: 2px}
"""
HEADER = f"""<div class="banner">
<h1>Fugu OCR</h1>
<p>OCR for PDFs and scans, built for financial documents: every figure comes back with its place on the page.</p>
<p>This demo runs the <b>small reader on a CPU</b>. The full reader, for scans and exact figures, runs on a GPU: see GitHub.</p>
<p><a href="https://github.com/fugu-ai/fugu-ocr" target="_blank">GitHub</a> · <a href="https://huggingface.co/fugu-ai/fugu-ocr" target="_blank">Model</a> · <code>pip install fugu-ocr</code> · A hosted service is coming soon.</p>
<p>Files are processed for this request only and are not stored. The first {MAX_PAGES} pages are read; {MAX_MB} MB at most.</p>
</div>"""
LEGEND = f"""<div class="legend"><span><i style="background:{PDF_TEXT}"></i>text from the PDF</span>
<span><i style="background:{PIXELS}"></i>read from the pixels (OCR)</span>
<span><i style="border:2px solid {CHART}; background:#fff"></i>chart read</span>
<span><i style="border:2px dashed {REFUSED}; background:#fff"></i>chart found, not read</span></div>"""

with gr.Blocks(title="Fugu OCR", delete_cache=(300, 600)) as demo:
    pages, kept = gr.State([]), gr.State(None)
    gr.HTML(HEADER)
    with gr.Row():
        with gr.Column(scale=1, min_width=280):
            upload = gr.File(label="PDF, PNG or JPEG", file_types=[".pdf", ".png", ".jpg", ".jpeg"], type="filepath")
            mode = gr.Radio(MODES, value="Auto", label="Mode",
                            info="Auto: the PDF's own text where a spot check agrees with the pixels; OCR for pictures "
                                 "and pages without text. OCR only: every page read from its picture.")
            go = gr.Button("Read", variant="primary")
            gr.Examples([[str(HERE / "examples" / f), "Auto"] for f in EXAMPLES],
                        inputs=[upload, mode], label="Examples (invented documents)")
            gr.Markdown("Charts (beta) are read from PDFs' own drawings.")
        with gr.Column(scale=2):
            summary = gr.Markdown()
            page_no = gr.Slider(1, 2, value=1, step=1, label="Page", visible=False)
            picture = gr.HTML()
            gr.HTML(LEGEND)
            with gr.Tabs():
                with gr.Tab("Text"):
                    text = gr.Textbox(show_label=False, lines=18, max_lines=40, buttons=["copy"], interactive=False)
                with gr.Tab("JSON"):
                    record = gr.JSON(show_label=False)
                with gr.Tab("Charts (beta)"):
                    table = gr.Dataframe(headers=["#", "label", "value", "printed", "measured", "agrees"],
                                         interactive=False)
                    notes = gr.Markdown()
    outputs = [picture, text, record, table, notes]
    go.click(read_document, [upload, mode, kept], [pages, kept, summary, page_no, *outputs], api_visibility="private")
    page_no.change(show, [pages, page_no], outputs, api_visibility="private")

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=AT_ONCE, max_size=50).launch(theme=THEME, css=CSS, max_file_size=f"{MAX_MB}mb",
                                                                  run_history=False, footer_links=["gradio", "settings"])     # no "Use via API": the demo is not a free OCR service
