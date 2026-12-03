# Fugu OCR

Fugu OCR reads PDFs and scans into text, with a box for every line, and is built for financial documents: statements,
reports, filings, invoices and receipts. It is small enough to run on your own machine, with or without a GPU.

```console
$ fugu-ocr demo
--- page 1: 49 lines [text_layer: fast;ink_ok;reader_12/12;order_reading_order] | render 0 ms, read 261 ms ---
Larkspur & Vane Holdings plc
Consolidated income statement
For the year ended 31 December 2025. In thousands of pounds, except per share amounts.
2025  2024
Revenue  48,216.4  44,903.7
Cost of sales  (29,871.0)  (28,140.2)
Gross profit  18,345.4  16,763.5
...
```

Every line also comes back with its place on the page (`--json`), for example
`{"text": "(29,871.0)", "conf": 1.0, "box": [394.42, 164.95, 440.0, 176.11]}`, and `--html` writes one file that shows
each page with those boxes drawn on it.

Accuracy numbers, what it reads and what it does not: see the [model card on Hugging Face](https://huggingface.co/fugu-ai/fugu-ocr).

## Try it

You need [uv](https://docs.astral.sh/uv/) and nothing else. First the demo: it reads a sample statement that comes with
the package (an invented company), prints the text and opens the page with its boxes in your browser.

```bash
uvx --from git+https://github.com/fugu-ai/fugu-ocr fugu-ocr demo
```

Then your own PDF:

```bash
uvx --from git+https://github.com/fugu-ai/fugu-ocr fugu-ocr statement.pdf --html statement.html
```

That first command installs a small package: about 90 MB of downloads, no PyTorch, and 4 MB of weights. It runs the
**quick path**: the small reader on the CPU, plus `--text-layer=fast`. On a page that carries its own text it takes that
text after a spot check; every other page is read from the picture.

The **full reader**, for scans and whenever the figures matter, is one extra away:

```bash
uvx --from 'git+https://github.com/fugu-ai/fugu-ocr[full]' fugu-ocr statement.pdf --html statement.html
```

With the extra installed, `fugu-ocr` uses the full reader when the machine has a GPU (CUDA or Apple) and the quick path
when it does not, and says which in one line. You can always choose yourself: `fugu-ocr quick file.pdf`, `--reader full`,
`--reader small`, `--device cpu`. Install for good with `uv tool install git+https://github.com/fugu-ai/fugu-ocr` (add
`[full]` as above for the full reader); then the command is just `fugu-ocr`.

Output: the text on standard output; `--json out.jsonl` for one record per page (its `path` field says which way a page
was read); `--html out.html` for the visual check; `--format markdown` for headings, paragraphs and tables as Markdown
(full reader only). `fugu-ocr --help` lists the common options and `fugu-ocr --reader-help` all of them.

Plain text keeps a table row's label and figures on one line and does not align the columns. `--table-columns` gives
tab-separated columns (it can misplace a figure on tables with empty or merged cells), and `--format markdown` (full
reader) gives real tables.

## Two readers

| | Small reader (`quick`, or `--reader small`) | Full reader (`--reader full`) |
|---|---|---|
| Use it for | Clean, born-digital pages | Scans, and any page where the figures matter |
| Install | The base package | The `[full]` extra, which adds PyTorch |
| Hardware | One CPU thread is enough | A GPU. On a CPU it takes about 11 s a page |
| Speed | Under 1 s a page on one CPU thread on clean report pages; about 0.3 s with `--text-layer=fast` on PDFs that carry their own text | About 9 pages a second on an A10G with 4 worker processes; 11 as a long-running compiled service |
| Numbers | About 1.5 points less exact than the full reader | The more exact one |
| Weights to download | About 4 MB | About 150 MB (about 215 MB with the earlier weights the release also holds) |

`--text-layer=fast` is used only by the quick path or when you ask for it, and the output says per page which path was taken.

## Offline and privacy

Fugu OCR runs on your machine and sends nothing anywhere: no telemetry, no calls to a service. The only network use is the
download of the weights, once. To run air-gapped, fetch everything first with `fugu-ocr weights --reader all` (or copy a
weights folder over and set `FUGU_OCR_WEIGHTS=<folder>`); after that no network is needed.

The weights go to `~/.cache/fugu-ocr` (set `FUGU_OCR_HOME` to move them) and are checked against their sha256.

## Install size

Measured in a clean `python:3.12-slim` container, first run from this repository with uv:

| | Download | uv cache afterwards | Time |
|---|---|---|---|
| Base package, first `fugu-ocr demo` | about 90 MB | about 0.55 GB | 4 to 6 s |
| `[full]` on Linux (PyTorch's CPU build) | about 330 MB | about 2.3 GB | 14 s |
| `[full]` with `--no-sources` (PyTorch from PyPI, with the CUDA libraries) | about 3.4 GB | about 11.6 GB | 64 s |

When uv installs the `[full]` extra from this repository on Linux, PyTorch comes from its CPU index. **To use an NVIDIA
GPU on Linux, add `--no-sources`**: `uv tool install --no-sources 'git+https://github.com/fugu-ai/fugu-ocr[full]'`.
The Docker GPU image and the Modal app below already use the CUDA build. On macOS there is one build and nothing to choose.

## From Python

```python
from fugu_ocr import read

for page in read("statement.pdf"):            # reader="auto" | "quick" | "full" (needs the extra); pages="1-3"
    for line in page["lines"]:
        print(line["text"], line["box"])
```

Each call starts the reader in its own process. For many documents use the service below.

## A local HTTP service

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
GET  /healthz, /docs, /openapi.yaml
Authorization: Bearer <token> on the /v1 calls, when the service was started with FUGU_OCR_TOKEN set
```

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

Each page is the record `fugu-ocr <pdf> --json` writes: `page`, `text`, `lines` (text, confidence, box in PDF points from
the top-left corner) and, from the full reader, `chars`. The reader and its options are fixed when the service starts
(`fugu-ocr serve --quick`, or `fugu-ocr serve --reader full` with the extra). Bodies over 50 MB are refused (`--max-mb`), and results are
kept for 24 hours (`--keep-hours`). The full description is in [`openapi.yaml`](src/fugu_ocr/openapi.yaml).

On a CUDA GPU the service compiles the reader when it starts (a minute or two), and its output can then differ slightly
from the single command's; `fugu-ocr serve --no-compile` gives the same bytes.

## Docker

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

## Modal

```bash
modal secret create fugu-ocr-token FUGU_OCR_TOKEN=<a long random string>
modal deploy deploy/modal_app.py
```

One GPU container with the same HTTP API. See the notes at the top of [`deploy/modal_app.py`](deploy/modal_app.py).

## Hugging Face

- [`deploy/hf_endpoint/`](deploy/hf_endpoint): a custom handler for Inference Endpoints. Send `{"inputs": "<PDF as base64>"}`, get the pages back.
- [`deploy/hf_space/`](deploy/hf_space): a small Gradio demo of the quick path for a CPU Space (base package, no PyTorch).

## Agent skill

[`skills/fugu-ocr/SKILL.md`](skills/fugu-ocr/SKILL.md) teaches a coding agent to read PDFs with Fugu OCR. Copy the folder
into the folder where your agent looks for skills.

## Licence

You may run Fugu OCR inside your own organisation, for commercial work too, or for non-commercial purposes
(PolyForm Internal Use 1.0.0 or PolyForm Noncommercial 1.0.0, at your choice; see [LICENSE.md](LICENSE.md)).
You may not offer it to others as a hosted service or redistribute it; demos published by Fugu AI are the exception.

## Development

```bash
uv venv && uv pip install -e '.[full]' pytest       # or -e . for the base package; full-reader tests then skip
FUGU_OCR_WEIGHTS=<release folder>/weights .venv/bin/python -m pytest    # runs the real command and the real server
python tools/sync_from_release.py <release folder>     # update the reader's code; never edit src/fugu_ocr/_reader by hand
python tools/make_sample.py                            # rewrite the demo's sample statement
```

Linux and macOS. The files under `src/fugu_ocr/_reader/` are the reader as released, byte for byte.
