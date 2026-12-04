"""Fugu OCR on a Hugging Face Space: the small reader on the CPU, the full reader on ZeroGPU, on the first pages of a
PDF or a picture.

Auto and OCR only run the fugu-ocr command in a process of its own. The full reader runs in this process: its models
are loaded once, when the Space starts, and only the reading runs in the @spaces.GPU function (ZeroGPU attaches a GPU
to that function alone, in a forked process; whether a subprocess started there sees the GPU is not documented).
Each request works in a temporary folder that is removed when the request ends, together with the uploaded file.
Nothing is written to disk to keep, and nothing is shared between visitors; a visitor's last file stays in that
visitor's session memory only, so that it can be read again in another mode.
"""
import spaces  # first: on ZeroGPU it must be imported before torch (which the full reader imports)

import base64, contextlib, hashlib, io, json, os, subprocess, sys, tempfile, threading, time, traceback
from pathlib import Path

import gradio as gr
import pypdfium2 as pdfium
from fugu_ocr import charts, markdown, weights
from fugu_ocr.server import picture_to_pdf
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
EXAMPLES = {  # real public documents: sources and licences in examples/SOURCES.md
    "nvidia_10q_q1fy2027_statements.pdf": "NVIDIA 10-Q: income statement, balance sheet, cash flows",
    "fed_financial_stability_report_2026_charts.pdf": "Federal Reserve report: three charts read as numbers",
    "fed_household_survey_2025_charts.pdf": "Federal Reserve survey: charts with printed values",
    "fed_h41_1969_scanned_balance_sheet.pdf": "1969 typewritten Federal Reserve balance sheet (scan)",
    "receipt_photo_poland_2020.jpg": "Photo of a supermarket receipt",
}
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
CPU_ONLY = {**os.environ, "FUGU_OCR_GPU": "none"}  # Auto and OCR only stay on the CPU even with PyTorch and a GPU here
FULL = "Full reader (GPU)"
MODES = ["Auto", "OCR only", FULL]  # Auto = fugu-ocr quick: the small reader, and the PDF's own text where it checks out
GPU_SECONDS = 30  # asked of ZeroGPU per document: 5 pages take a few seconds; visitors have 2 (anonymous) or 5 minutes a day
PDF_TEXT, PIXELS, CHART, REFUSED, BLOCK = "#1F7A8C", "#E07A1F", "#0E1B2A", "#C0392B", "#7B61FF"
WIDTH = 1400  # page pictures are drawn this wide at most, in pixels
THUMB = 110   # and the small pictures of the pages, before reading

subprocess.run(CLI + ["weights", "--reader", "small"], capture_output=True, env=CPU_ONLY)  # fetch the weights once, at start


@contextlib.contextmanager
def inside(folder):
    """The reader finds its weights as weights/... from the working directory: work from its folder for a while."""
    saved = os.getcwd()
    os.chdir(folder)
    try:
        yield
    finally:
        os.chdir(saved)


def load_full_reader():
    """The full reader with its layout model, loaded once, in this process, the way its own command loads it.
    On ZeroGPU the models go to "cuda" here, at the module's start, as ZeroGPU asks; elsewhere to this machine's GPU,
    or the CPU (FUGU_OCR_GPU=none keeps it there). -> (the reader module, its folder, the device)."""
    import torch
    off = os.environ.get("FUGU_OCR_GPU", "").lower() == "none"
    device = ("cpu" if off else "cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    args = ["--reader", "line", "--layout", "--device", device]
    folder = weights.run_dir(weights.needed(args))
    sys.path.append(str(folder))
    with inside(folder):
        import read_pdf, layout_n2
        args = ["document.pdf", *args]
        engine = read_pdf.cpu_engine(args, device, True)  # as its main() does: ONNX Runtime on a CPU
        args += ["--cpu-engine", engine] if engine else []
        read_pdf.setup_models(args, chars=True)  # chars: the records' "lines" and "blocks", as with --json
        read_pdf._S["net"].get()  # the cell reader, which the layout step uses: now, not in every GPU call
        layout_n2.load(os.path.abspath(os.path.join("weights", "layout_n2.pt")))
    return read_pdf, folder, device


try:
    READER, READER_DIR, DEVICE = load_full_reader()
    FULL_ERROR = None
except BaseException as exc:  # a failed download or load must not take Auto and OCR only down
    traceback.print_exc()
    READER = READER_DIR = DEVICE = None
    FULL_ERROR = f"{type(exc).__name__}: {exc}"
ONE_AT_A_TIME = threading.Lock()  # the reader keeps its document in a module global; on ZeroGPU each call is a process of its own

try:
    from spaces.zero.errors import ZeroGPUException, ZeroGPUTaskException
except ImportError:  # an older or newer spaces package: every failure is then reported as the reader's
    ZeroGPUException = ZeroGPUTaskException = type("NoSuchError", (Exception,), {})


@spaces.GPU(duration=GPU_SECONDS)
def read_on_gpu(pdf):
    """The first MAX_PAGES pages of the PDF at path pdf, read by the full reader: the records `--json --layout` writes."""
    started = time.monotonic()
    with ONE_AT_A_TIME, inside(READER_DIR):
        state = READER._S
        state["doc"] = pdfium.PdfDocument(pdf)
        try:
            records = [json.loads(READER.page(i)[-1]) for i in range(min(len(state["doc"]), MAX_PAGES))]
        finally:
            state.pop("doc").close()
    print(f"full reader: {len(records)} page(s) in {time.monotonic() - started:.1f} s on {DEVICE}", file=sys.stderr)
    return records


def run_full(pdf, with_charts):
    if FULL_ERROR:
        raise gr.Error(f"The full reader could not be loaded on this Space ({FULL_ERROR}). Auto and OCR only still work.")
    try:
        records = read_on_gpu(pdf)
    except ZeroGPUTaskException as exc:  # the reader itself failed
        print(exc.detail.get("traceback", exc), file=sys.stderr)
        raise gr.Error("The full reader could not read this file. Try Auto, which runs on the CPU.")
    except ZeroGPUException as exc:  # no GPU for this request: quota used up, queue too long, ...
        why = str(exc).strip().rstrip(".")
        raise gr.Error(f"No GPU for this request: {why}. Auto and OCR only run on the CPU and need no GPU quota. "
                       "Signed-in Hugging Face users get more GPU time.",
                       title="GPU not available", print_exception=False)
    except Exception:
        traceback.print_exc()
        raise gr.Error("The full reader could not read this file. Try Auto, which runs on the CPU.")
    if with_charts:  # as --charts does: read from the PDF's drawing, on the CPU, after the GPU is released
        try:
            found = charts.read(pdf, [r["page"] for r in records])
            for r in records:
                r["charts"] = found.get(r["page"], [])
        except Exception:
            traceback.print_exc()
    return records


def run_reader(pdf, mode, with_charts, out):
    if mode == FULL:
        return run_full(pdf, with_charts)
    pages = ["--pages", f"1-{MAX_PAGES}", "--threads", "2", "--json", out] + (["--charts"] if with_charts else [])
    args = ["quick", pdf] if mode == "Auto" else [pdf, "--reader", "small", "--device", "cpu"]  # the small reader alone: no text layer
    try:
        done = subprocess.run(CLI + args + pages, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, timeout=300,
                              env=CPU_ONLY)
    except subprocess.TimeoutExpired:
        raise gr.Error("Reading took too long and was stopped. Try a shorter document.")
    if done.returncode or not os.path.exists(out):
        print(done.stderr[-2000:], file=sys.stderr)
        raise gr.Error("The reader could not read this file.")
    with open(out, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def how(record, mode, is_pdf):
    if mode == FULL:
        return f"read by the full reader ({'GPU' if DEVICE in ('cuda', 'mps') else 'CPU'}), with layout"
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
    small = ImageFont.load_default(size=max(11, picture.width // 90))
    for block in record.get("blocks", []):  # the layout model's blocks (full reader): light, with their label
        box = [v * scale for v in block["box"]]
        box = [box[0] - 3, box[1] - 3, box[2] + 3, box[3] + 3]
        draw.rectangle(box, outline=BLOCK + "AA", width=max(1, width - 1))
        tx0, ty0, tx1, ty1 = draw.textbbox((0, 0), block["label"], font=small)
        x, y = box[0], max(0, box[1] - (ty1 + 2))  # the label above the block, so that it hides none of its text
        draw.rectangle([x, y, x + tx1 + 6, y + ty1 + 2], fill=BLOCK + "CC")
        draw.text((x + 3, y + 1), block["label"], fill="white", font=small)
    for chart in shown(record.get("charts", [])):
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


# Refusals that mean "nothing measurable here": mostly table shading and frames, not charts. Counted, not drawn.
NOTHING_TO_READ = ("no bars, lines or pie found", "bars or lines found, but no value axis and no printed values to fit")


def shown(charts):
    return [c for c in charts if c.get("refused") not in NOTHING_TO_READ]


def number(v):
    return "" if v is None else f"{v:,.6g}" if isinstance(v, (int, float)) else str(v)


def chart_table(record):
    """Rows for the Charts tab and the notes, in words."""
    rows, notes = [], []
    tick = {True: "✓", False: "✗", None: "–"}
    looked = len(record.get("charts", [])) - len(shown(record.get("charts", [])))
    if looked:
        notes.append(f"{looked} other drawn region(s) were looked at: no chart with an axis or printed values to read (often table shading).")
    for n, chart in enumerate(shown(record.get("charts", [])), 1):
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
        check = chart.get("check")  # None: no printed values to check, the values are read against the axis
        notes.append(f"Chart {n} ({chart['kind']}): "
                     + (f"printed and measured values agree on {check[0]} of {check[1]} marks." if check
                        else "read against its value axis; no printed values to check them against.")
                     + "".join(f" {note[0].upper()}{note[1:]}." for note in chart.get("notes", [])))
    if not record.get("charts"):
        notes.append("No chart found on this page. Charts are read from the PDF's own drawing (vector charts); "
                     "charts in scans and pictures are not read.")
    return rows, "\n\n".join(notes)


def resolve(upload):
    """-> (path, shipped). An example is read from the copy shipped with the Space: Gradio's own copy in its cache is
    swept away by delete_cache after ten minutes, and every later click on that example would find nothing.
    A visitor's file that merely has an example's name is theirs (its bytes differ)."""
    p = Path(upload)
    if p.name in EXAMPLES and (not p.exists() or hashlib.sha256(p.read_bytes()).digest() in SHIPPED):
        return HERE / "examples" / p.name, True
    return p, False


def take(upload, kept):
    """The uploaded file's bytes; the file itself is deleted (Gradio's shared copies of the examples are not).
    kept = (path, bytes) of this visitor's last file, held in memory so that it can be read again in the other mode."""
    if not upload:
        raise gr.Error("Choose a PDF, PNG or JPEG first.")
    upload, shipped = resolve(upload)
    if not upload.exists():
        if kept and kept[0] == str(upload):
            return kept[1]
        raise gr.Error("This file is no longer here: upload it again.")
    try:
        if upload.stat().st_size > MAX_MB * 1024 * 1024:
            raise gr.Error(f"This file is larger than {MAX_MB} MB.")
        return upload.read_bytes()
    finally:
        if not shipped:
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
            text = markdown.page(record) if mode == FULL else NO_MARKDOWN
            pages.append((draw_page(page.render(scale=scale).to_pil(), record, scale), record, text))
        doc.close()
    seconds = time.monotonic() - started
    ways = {}
    for _, record, _ in pages:
        ways.setdefault(how(record, mode, is_pdf), []).append(str(record["page"]))
    summary = (f"**{len(pages)} page{'s' * (len(pages) != 1)} read in {seconds:.1f} s** ({mode}). "
               + "; ".join(f"{'pages' if len(p) > 1 else 'page'} {', '.join(p)}: {w}" for w, p in ways.items()) + ".")
    if total > MAX_PAGES:
        summary += f" Only the first {MAX_PAGES} of its {total} pages were read."
    slider = gr.Slider(minimum=1, maximum=max(len(pages), 2), value=1, step=1, visible=len(pages) > 1, interactive=True)
    return (pages, kept, summary, slider, *show(pages, 1))


def read_example(upload, mode, progress=gr.Progress()):
    return read_document(upload, mode, None, progress)


def preview(upload):
    """The chosen file before reading: its first page large, and small pictures of the pages that will be read."""
    cleared = ([], gr.Slider(visible=False), "", None, [], "", "")  # pages, slider, text, JSON, chart rows, notes, Markdown
    if not upload:
        return "", "", "", *cleared
    try:
        data = resolve(upload)[0].read_bytes()
        if data.startswith(b"%PDF"):
            doc = pdfium.PdfDocument(data)
            total, first = len(doc), doc[0]
            big = first.render(scale=min(2.0, WIDTH / first.get_width())).to_pil()
            thumbs = [doc[i].render(scale=THUMB / doc[i].get_width()).to_pil() for i in range(min(total, MAX_PAGES))]
            doc.close()
        else:
            big, total = Image.open(io.BytesIO(data)).convert("RGB"), 1
            thumbs = [big.copy()]
            thumbs[0].thumbnail((THUMB, THUMB * 4))
    except Exception:  # not a file we can show (or already gone): the Read button says why
        return gr.skip(), gr.skip(), gr.skip(), *[gr.skip()] * len(cleared)
    count = (f"{total} pages; the first {MAX_PAGES} will be read" if total > MAX_PAGES
             else f"{total} page{'s' * (total != 1)}")
    strip = "".join(f'<img data-page="{n}" title="Page {n}" alt="Page {n}" src="{as_data_url(t)}">'
                    for n, t in enumerate(thumbs, 1))
    return (as_html(big, "The first page, not read yet"), f'<div class="thumbs">{strip}<span>{count}</span></div>',
            "Preview: press **Read**.", *cleared)


def pick(pages, evt: gr.EventData):
    """A click on a page's small picture selects that page, once the document has been read."""
    n = getattr(evt, "page", None)
    return gr.Slider(value=n) if pages and n and n <= len(pages) else gr.skip()


NO_MARKDOWN = (f"Markdown (headings, paragraphs, tables) comes from the full reader's layout step: choose **{FULL}** "
               "and press **Read**.")


def show(pages, n):
    if not pages:
        return "", "", None, [], "", ""
    picture, record, text = pages[int(n) - 1]
    rows, notes = chart_table(record)
    return as_html(picture), record["text"], record, rows, notes, text


def as_data_url(picture):
    """A picture inline, so that no output file is written for it."""
    out = io.BytesIO()
    picture.save(out, "JPEG", quality=90)
    return f"data:image/jpeg;base64,{base64.b64encode(out.getvalue()).decode()}"


def as_html(picture, alt="The page with a box around each line read"):
    return f'<img class="page" alt="{alt}" src="{as_data_url(picture)}">'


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
.thumbs {display: flex; flex-wrap: wrap; gap: 8px; align-items: flex-end}
.thumbs img {width: 72px; height: auto; border: 1px solid var(--border-color-primary); border-radius: 4px; cursor: pointer}
.thumbs span {color: var(--body-text-color-subdued); font-size: 0.9em}
"""
PICK_PAGE = """element.addEventListener('click', (e) => {
  const img = e.target.closest('img[data-page]');
  if (img) trigger('click', {page: Number(img.dataset.page)});
});"""
HEADER = f"""<div class="banner">
<h1>Fugu OCR</h1>
<p>OCR for PDFs and scans, built for financial documents: every figure comes back with its place on the page.</p>
<p><b>Auto</b> and <b>OCR only</b> run the small reader on a CPU. <b>Full reader (GPU)</b>, for scans and photos,
adds the layout step and Markdown; it runs on a shared GPU (Hugging Face ZeroGPU), which counts against your daily GPU quota.</p>
<p><a href="https://github.com/fugu-ai/fugu-ocr" target="_blank">GitHub</a> · <a href="https://huggingface.co/fugu-ai/fugu-ocr" target="_blank">Model</a> · <code>pip install fugu-ocr</code> · A hosted service is coming soon.</p>
<p>Files are processed for this request only and are not stored. The first {MAX_PAGES} pages are read; {MAX_MB} MB at most.</p>
</div>"""
LEGEND = f"""<div class="legend"><span><i style="background:{PDF_TEXT}"></i>text from the PDF</span>
<span><i style="background:{PIXELS}"></i>read from the pixels (OCR)</span>
<span><i style="border:2px solid {CHART}; background:#fff"></i>chart read</span>
<span><i style="border:2px dashed {REFUSED}; background:#fff"></i>chart found, not read</span>
<span><i style="border:2px solid {BLOCK}; background:#fff"></i>layout block (full reader)</span></div>"""

with gr.Blocks(title="Fugu OCR", delete_cache=(300, 600)) as demo:
    pages, kept = gr.State([]), gr.State(None)
    gr.HTML(HEADER)
    with gr.Row():
        with gr.Column(scale=1, min_width=280) as left:
            upload = gr.File(label="PDF, PNG or JPEG", file_types=[".pdf", ".png", ".jpg", ".jpeg"], type="filepath")
            mode = gr.Radio(MODES, value="Auto", label="Mode",
                            info="Auto: the PDF's own text where a spot check agrees with the pixels; OCR for pictures "
                                 "and pages without text. OCR only: every page read from its picture. Full reader (GPU): "
                                 "every page read by the full reader, with layout and Markdown; uses your GPU quota.")
            go = gr.Button("Read", variant="primary")
        with gr.Column(scale=2):
            summary = gr.Markdown()
            thumbs = gr.HTML(js_on_load=PICK_PAGE)
            page_no = gr.Slider(1, 2, value=1, step=1, label="Page", visible=False)
            picture = gr.HTML()
            gr.HTML(LEGEND)
            with gr.Tabs():
                with gr.Tab("Text"):
                    text = gr.Textbox(show_label=False, lines=18, max_lines=2000, buttons=["copy"], interactive=False)       # grows with the text: some browsers will not scroll a disabled text box
                with gr.Tab("Markdown"):
                    md = gr.Markdown(latex_delimiters=[])  # $ in amounts is not mathematics
                with gr.Tab("JSON"):
                    record = gr.JSON(show_label=False)
                with gr.Tab("Charts (beta)"):
                    table = gr.Dataframe(headers=["#", "label", "value", "printed", "measured", "agrees"],
                                         interactive=False)
                    notes = gr.Markdown()
    outputs = [picture, text, record, table, notes, md]
    with left:  # the examples run as soon as they are clicked, so that Read never meets a file still loading
        gr.Examples([[str(HERE / "examples" / f), "Auto"] for f in EXAMPLES], inputs=[upload, mode],
                    outputs=[pages, kept, summary, page_no, *outputs], fn=read_example, run_on_click=True,
                    cache_examples=False, example_labels=list(EXAMPLES.values()),
                    label="Examples (real public documents)", api_visibility="private")
        gr.Markdown("Charts (beta) are read from PDFs' own drawings. The examples' sources and licences are in "
                    "`examples/SOURCES.md`.")
    go.click(read_document, [upload, mode, kept], [pages, kept, summary, page_no, *outputs], api_visibility="private")
    upload.change(preview, upload, [picture, thumbs, summary, pages, page_no, text, record, table, notes, md],
                  queue=False, show_progress="hidden", api_visibility="private")
    thumbs.click(pick, pages, page_no, queue=False, show_progress="hidden", api_visibility="private")
    page_no.change(show, [pages, page_no], outputs, api_visibility="private")

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=AT_ONCE, max_size=50).launch(theme=THEME, css=CSS, max_file_size=f"{MAX_MB}mb",
                                                                  run_history=False, footer_links=["gradio", "settings"])     # no "Use via API": the demo is not a free OCR service
