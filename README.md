<div align="center">

<img alt="Fugu OCR. OCR for financial documents: statements, reports, filings, receipts." src="https://raw.githubusercontent.com/fugu-ai/fugu-ocr/main/docs/assets/hero.png" width="100%">

**OCR built for financial documents. Every figure comes back with its place on the page.<br>Small enough to run on a laptop: no GPU, no PyTorch, one command.**

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-1F7A8C?style=flat-square&labelColor=0E1B2A)](https://github.com/fugu-ai/fugu-ocr/blob/main/pyproject.toml)
[![No GPU needed](https://img.shields.io/badge/CPU-no%20GPU%20needed-1F7A8C?style=flat-square&labelColor=0E1B2A)](#two-readers)
[![Install about 90 MB](https://img.shields.io/badge/install-about%2090%20MB-1F7A8C?style=flat-square&labelColor=0E1B2A)](#install-size)
[![Runs offline](https://img.shields.io/badge/runs-offline-1F7A8C?style=flat-square&labelColor=0E1B2A)](#offline-and-privacy)
[![Free to self-host in your company](https://img.shields.io/badge/licence-free%20to%20self--host-E0A100?style=flat-square&labelColor=0E1B2A)](#licence)

**[Model card and accuracy](https://huggingface.co/fugu-ai/fugu-ocr) · [Weights](https://huggingface.co/fugu-ai/fugu-ocr/tree/main/weights) · [API description](https://github.com/fugu-ai/fugu-ocr/blob/main/src/fugu_ocr/openapi.yaml) · [Agent skill](https://github.com/fugu-ai/fugu-ocr/blob/main/skills/fugu-ocr/SKILL.md)**

[Quickstart](#quickstart) · [What you get](#what-you-get) · [Two readers](#two-readers) · [Run it your way](#run-it-your-way) · [Limits](#what-it-does-not-do) · [Licence](#licence)

</div>

```bash
uvx fugu-ocr demo
```

<div align="center">

<img alt="A scanned income statement with a box around every piece of text that was read from the picture, beside the command's output: each table row on one line, and the JSON record of one figure with its box." src="https://raw.githubusercontent.com/fugu-ai/fugu-ocr/main/docs/assets/showcase.png" width="100%">

<sub>Real OCR output on <a href="https://raw.githubusercontent.com/fugu-ai/fugu-ocr/main/docs/assets/scan.pdf">an image-only scan</a> of a sample statement (an invented company; the file holds no text). First run, measured in a clean Linux container: about 90 MB downloaded, a result in 4 to 6 seconds.</sub>

</div>

<br>

## Why Fugu OCR

Most OCR hands you a wall of text. For a statement or a filing that is not enough: you need the figure, the label it
belongs to, and a way to check where on the page it came from.

- **Figures you can trace.** Every line comes back with its box in PDF points, and `--html` draws those boxes on the
  page so a person can check a number in seconds.
- **Rows stay together.** A table row's label and its figures come out on one line, not as a column of labels followed
  by a column of numbers.
- **Runs where your documents are.** On your own machine, offline, with nothing sent anywhere. The quick path needs no
  GPU and no PyTorch.
- **Exact on numbers.** On 611 pages of company reports it had not seen, the full reader returned 98.2% of figures
  exactly (sign, brackets and decimal point included) and the small reader 96.6%. How that was measured, and the public
  benchmark scores, are on the [model card](https://huggingface.co/fugu-ai/fugu-ocr).

## Quickstart

You need [uv](https://docs.astral.sh/uv/) and nothing else.

```bash
# 1. See it work: opens a page in your browser with a sample already read; drop your own PDFs on it
uvx fugu-ocr demo        # fugu-ocr app: the same page, without the sample

# 1b. The same statement as a scan (a picture, no text inside): this one is read by OCR
curl -LO https://raw.githubusercontent.com/fugu-ai/fugu-ocr/main/docs/assets/scan.pdf
uvx fugu-ocr scan.pdf --html scan.html

# 2. Your own PDF
uvx fugu-ocr statement.pdf --html statement.html

# 3. Keep it
uv tool install fugu-ocr     # then the command is just: fugu-ocr (or: pip install fugu-ocr)
```

That installs a small package and 4 MB of weights, and runs the **quick path**: a small reader on the CPU. Where a PDF
carries its own text (the demo's sample does), it takes that text after a spot check; every other page is read from the
picture, as in the scan above. The output says which, page by page.

For scans, photographs, and whenever every figure matters, add the **full reader**:

```bash
uvx --from 'fugu-ocr[full]' fugu-ocr statement.pdf --html statement.html
```

On Linux this brings PyTorch with NVIDIA's CUDA libraries, about 3.4 GB. On a Linux machine without an NVIDIA GPU,
take PyTorch's CPU build instead (about 330 MB): add `--index https://download.pytorch.org/whl/cpu` to the `uvx` or `uv tool install`
command, or `--extra-index-url https://download.pytorch.org/whl/cpu` to `pip install`.

With the extra installed, `fugu-ocr` uses the full reader when the machine has a GPU and the quick path when it does
not, and says which in one line. You can always choose: `fugu-ocr quick file.pdf`, `--reader full`, `--reader small`,
`--device cpu`. `fugu-ocr --help` lists the common options and `fugu-ocr --reader-help` all of them.

## What you get

| You ask for | You get |
|---|---|
| nothing extra | The text, in reading order, with table rows on one line each |
| `--json out.jsonl` | One record per page: `text`, and `lines` with text, confidence and box; `path` says whether a page's text came from the PDF or from the picture |
| `--html out.html` | One self-contained file: each page with its boxes drawn on it, the text beside it, linked both ways on hover |
| `--format markdown` | Headings, paragraphs and real tables as Markdown (full reader) |
| `--table-columns` | Tab-separated columns, for pasting into a spreadsheet |
| `--charts` (beta) | With `--json`: each page's `charts`, the values of the charts drawn in the PDF (see below) |

Plain text keeps a row's label and figures together and does not align the columns. `--table-columns` aligns them and
can put a figure in the wrong field on tables with empty or merged cells; check those against the `--html` view.

**Charts (beta):** `--charts` reads the values of charts drawn in the PDF itself (bar, line, pie), in milliseconds on a
CPU: each value measured from the drawing against the axis, checked against the number printed beside it, with the box
of the mark it came from. It refuses rather than guesses (`{"region", "refused": why}`). Charts that are pictures (scans,
screenshots) are not read. Beta: not yet for production use.

## Two readers

| | Small reader (`quick`, or `--reader small`) | Full reader (`--reader full`) |
|---|---|---|
| Use it for | Clean, born-digital pages | Scans, and any page where the figures matter |
| Install | The base package, about 90 MB | The `[full]` extra, which adds PyTorch |
| Hardware | One CPU thread is enough | A GPU. On a CPU it takes about 11 s a page |
| Speed | Under 1 s a page on one CPU thread; about 0.3 s on PDFs that carry their own text | About 9 pages a second on an A10G; 11 as a long-running service |
| Figures returned exactly, company report pages | 96.6% | 98.2% |
| Weights to download | About 4 MB | About 150 MB |

### The small reader on a CPU, against RapidOCR (PaddleOCR)

RapidOCR runs PaddleOCR's models on ONNX Runtime, the usual fast choice for OCR on a CPU. We read 611 pages of company
reports not used in development (91 documents, 31,986 numbers) with each, giving every reader the same page picture and
4 CPU threads and timing the reading only. Measured on 3 December 2026 with fugu-ocr 0.1.0 and RapidOCR 3.10.0.

| Reader | Numbers returned exactly | Words found | Time a page, Apple M1 Pro | Time a page, cloud CPU |
|---|---|---|---|---|
| **Fugu OCR, small reader** | **96.7%** | **98.8%** | **0.50 s** | **0.63 s** |
| PP-OCRv6 small (RapidOCR's default) | 96.2% | 96.0% | 3.02 s | 2.95 s |
| PP-OCRv6 tiny | 94.3% | 96.0% | 0.84 s | 1.01 s |
| PP-OCRv5 mobile | 94.1% | 95.1% | | 2.62 s |
| PP-OCRv5 mobile, English | 95.0% | 94.9% | 2.22 s | 2.26 s |
| PP-OCRv4 mobile, English | 93.5% | 91.2% | | 2.70 s |

- As accurate on numbers as PP-OCRv6 small (+0.5 points, within the margin of error) at about a fifth of its time, and
  ahead of every faster or older setting by 1.7 to 3.2 points (95% intervals over documents exclude zero).
- A number counts only if its sign, brackets and decimal point are all right. Mac times are from 20 of the pages, cloud
  times from all 611.
- These are clean renders of digital PDFs, not scans, and the pages were picked as ones our full reader reads well, which
  leans slightly our way. RapidOCR ran with its own settings apart from the choice of model.

## Run it your way

| | Command | Good for |
|---|---|---|
| Command line | `fugu-ocr statement.pdf` | Trying it, scripts, batch jobs |
| Local app | `fugu-ocr app` | Trying it on your own documents in the browser: boxes of lines or characters, the JSON, charts, layout (full reader) |
| Python | `from fugu_ocr import read` | Calling it from your own code |
| Local HTTP service | `fugu-ocr serve` | Many documents; models stay loaded |
| Docker | `docker build -t fugu-ocr .` | The same service in a container |
| Modal | `modal deploy deploy/modal_app.py` | A GPU endpoint in your own Modal account |
| Hugging Face Jobs | [`deploy/hf_jobs`](https://github.com/fugu-ai/fugu-ocr/tree/main/deploy/hf_jobs) | A large batch of images or PDFs on GPUs or CPUs started for the job, paid by the minute |
| Hugging Face | [`deploy/hf_endpoint`](https://github.com/fugu-ai/fugu-ocr/tree/main/deploy/hf_endpoint), [`deploy/hf_space`](https://github.com/fugu-ai/fugu-ocr/tree/main/deploy/hf_space) | An Inference Endpoint or a demo Space in your account |
| Coding agents | [`skills/fugu-ocr`](https://github.com/fugu-ai/fugu-ocr/blob/main/skills/fugu-ocr/SKILL.md) | Letting an agent read PDFs with it |

<details>
<summary><b>Python</b></summary>

<br>

```python
from fugu_ocr import read

for page in read("statement.pdf"):            # reader="auto" | "quick" | "full" (needs the extra); pages="1-3"
    for line in page["lines"]:
        print(line["text"], line["box"])
```

Each call starts the reader in its own process. For many documents use the service below.

</details>

<details>
<summary><b>Local HTTP service and API</b></summary>

<br>

```bash
fugu-ocr serve
curl -s --data-binary @statement.pdf http://127.0.0.1:8000/v1/read
```

The models load once and stay loaded. It listens on 127.0.0.1 only. To listen elsewhere you must set a token:
`FUGU_OCR_TOKEN=<secret> fugu-ocr serve --host 0.0.0.0`. Open http://127.0.0.1:8000/docs for a page of examples.

```
POST /v1/read             the PDF as the body -> {"id", "status": "done", "pages": [...]}   (waits; for small files)
POST /v1/documents        the PDF as the body -> {"id", "status": "queued"}                 (returns at once)
GET  /v1/documents/{id}   -> {"id", "status": "queued" | "reading" | "done" | "failed", "pages" or "error"}
POST /v1/documents?charts=true   also read the charts drawn in the PDF into each page (beta)
GET  /healthz, /docs, /openapi.yaml
Authorization: Bearer <token> on the /v1 calls, when the service was started with FUGU_OCR_TOKEN set
```

Each page is the record `fugu-ocr <pdf> --json` writes: `page`, `text`, `lines` (text, confidence, box in PDF points from
the top-left corner) and, from the full reader, `chars`. The reader and its options are fixed when the service starts
(`fugu-ocr serve --quick`, or `fugu-ocr serve --reader full` with the extra). Bodies over 50 MB are refused (`--max-mb`), and results, with their PDFs and page pictures, are
kept for 24 hours (`--keep-hours`). The full description is in [`openapi.yaml`](https://github.com/fugu-ai/fugu-ocr/blob/main/src/fugu_ocr/openapi.yaml).

On a CUDA GPU the service compiles the reader when it starts (a minute or two), and its output can then differ slightly
from the single command's; `fugu-ocr serve --no-compile` gives the same bytes.

</details>

<details>
<summary><b>Client examples: Python and JavaScript</b></summary>

<br>

Python, standard library only:

```python
import json, os, urllib.request

def read_pdf(path, base="http://127.0.0.1:8000", token=os.environ.get("FUGU_OCR_TOKEN")):
    headers = {"Content-Type": "application/pdf", **({"Authorization": f"Bearer {token}"} if token else {})}
    with open(path, "rb") as f:
        request = urllib.request.Request(f"{base}/v1/read", data=f.read(), headers=headers)
    with urllib.request.urlopen(request) as response:   # raises HTTPError 422 if the PDF cannot be read
        return json.load(response)["pages"]

for page in read_pdf("statement.pdf"):
    print(page["page"], page["text"][:60])
```

JavaScript (Node 18 or later):

```javascript
import { readFile } from "node:fs/promises";

async function readPdf(path, base = "http://127.0.0.1:8000", token = process.env.FUGU_OCR_TOKEN) {
  const headers = { "Content-Type": "application/pdf", ...(token ? { Authorization: `Bearer ${token}` } : {}) };
  const response = await fetch(`${base}/v1/read`, { method: "POST", headers, body: await readFile(path) });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error ?? `status ${response.status}`);
  return result.pages;
}

for (const page of await readPdf("statement.pdf")) console.log(page.page, page.text.slice(0, 60));
```

</details>

<details>
<summary><b>Docker</b></summary>

<br>

```bash
docker build -t fugu-ocr .
docker run -p 8000:8000 -e FUGU_OCR_TOKEN=change-me -v fugu-ocr-data:/data fugu-ocr
curl -s -H "Authorization: Bearer change-me" --data-binary @statement.pdf http://127.0.0.1:8000/v1/read
```

The CPU image serves the quick path and holds no PyTorch (about 1 GB). For a GPU image with the full reader:

```bash
docker build -t fugu-ocr:gpu --build-arg EXTRA=full --build-arg SERVE_ARGS="--reader full --gpu-mem-cap 4" .
docker run --gpus all -p 8000:8000 -e FUGU_OCR_TOKEN=change-me -v fugu-ocr-data:/data fugu-ocr:gpu
```

The container will not start without `FUGU_OCR_TOKEN`. Each reader process needs about 4 to 5 GiB of GPU memory;
`--gpu-mem-cap 4` holds each to 4 GiB; a page that needs more then fails with a message that says so.
`--build-arg BAKE_WEIGHTS=small` (or `full`) puts the weights into the image.

</details>

<details>
<summary><b>Modal and Hugging Face</b></summary>

<br>

```bash
modal secret create fugu-ocr-token FUGU_OCR_TOKEN=<a long random string>
modal deploy deploy/modal_app.py
```

One GPU container with the same HTTP API. See the notes at the top of [`deploy/modal_app.py`](https://github.com/fugu-ai/fugu-ocr/blob/main/deploy/modal_app.py).

- [`deploy/hf_endpoint/`](https://github.com/fugu-ai/fugu-ocr/tree/main/deploy/hf_endpoint): a custom handler for Inference Endpoints. Send `{"inputs": "<PDF as base64>"}`, get the pages back.
- [`deploy/hf_space/`](https://github.com/fugu-ai/fugu-ocr/tree/main/deploy/hf_space): a Gradio demo: the quick path on the CPU, and the full reader with layout and Markdown on ZeroGPU.

The Modal and Hugging Face files are provided as starting points and have not been run against those services by us yet.

</details>

## Offline and privacy

Fugu OCR runs on your machine and sends nothing anywhere: no telemetry, no calls to a service. The only network use is
the download of the weights, once, each file checked against its sha256. To run air-gapped, fetch everything first with
`fugu-ocr weights --reader all`, or copy a weights folder over and set `FUGU_OCR_WEIGHTS=<folder>`.

## What it does not do

Better to know now than after an afternoon:

- **Handwriting** is not read.
- **Scripts:** printed Latin, Cyrillic, Japanese and Korean. Not Arabic, Hebrew, Chinese or Indic scripts.
- **Columns in plain text are not aligned**, and on charts the tick labels of an axis can be paired like a table row.
- **Crooked scans:** table rows are joined up to a tilt of about a third of a degree. Beyond that the figures are still
  read, but labels and amounts can come out on separate lines.
- **The small reader does not turn sideways or upside-down scans**; the full reader does.
- **Windows** is untested. Linux and macOS.

The full list, with numbers, is on the [model card](https://huggingface.co/fugu-ai/fugu-ocr).

## Install size

Measured in a clean `python:3.12-slim` container, first run with uv:

| | Download | uv cache afterwards | Time |
|---|---|---|---|
| Base package, first `fugu-ocr demo` | about 90 MB | about 0.55 GB | 4 to 6 s |
| `[full]` on Linux with `--index https://download.pytorch.org/whl/cpu` (PyTorch's CPU build) | about 330 MB | about 2.3 GB | 14 s |
| `[full]` on Linux, default (PyTorch with the CUDA libraries) | about 3.4 GB | about 11.6 GB | 64 s |

On Linux, `[full]` takes PyTorch with the CUDA libraries, which an NVIDIA GPU needs. **Without an NVIDIA GPU, use the CPU
build**: `uv tool install --index https://download.pytorch.org/whl/cpu 'fugu-ocr[full]'`, or
`pip install 'fugu-ocr[full]' --extra-index-url https://download.pytorch.org/whl/cpu`.
The Docker GPU image and the Modal app below already use the CUDA build. On macOS there is one build and nothing to choose.

## Licence

You may run Fugu OCR inside your own organisation, for commercial work too, or for non-commercial purposes
(PolyForm Internal Use 1.0.0 or PolyForm Noncommercial 1.0.0, at your choice; see [LICENSE.md](https://github.com/fugu-ai/fugu-ocr/blob/main/LICENSE.md)).
You may not offer it to others as a hosted service or redistribute it; demos published by Fugu AI are the exception.

**A hosted service from Fugu AI is coming soon.** For other licences, reach us on GitHub, Hugging Face or X ([@ai_fugu](https://x.com/ai_fugu)).

## Development

```bash
uv venv && uv pip install -e '.[full]' pytest       # or -e . for the base package; full-reader tests then skip
FUGU_OCR_WEIGHTS=<release folder>/weights .venv/bin/python -m pytest    # runs the real command and the real server
python tools/sync_from_release.py <release folder>     # update the reader's code; never edit src/fugu_ocr/_reader by hand
python tools/make_sample.py                            # rewrite the demo's sample statement
```

Linux and macOS. The files under `src/fugu_ocr/_reader/` are the reader as released, byte for byte.
