# Fugu OCR

Fugu OCR reads PDFs and scans into text, with a box for every line, and is built for financial documents: statements,
reports, filings, invoices and receipts. It is small enough to run on your own machine, with or without a GPU.

Accuracy numbers, what it reads and what it does not: see the [model card on Hugging Face](https://huggingface.co/fugu-ai/fugu-ocr).

## Try it in one command

You need [uv](https://docs.astral.sh/uv/) and nothing else. The first run downloads the weights (about 8 MB for this path).

```bash
uvx --from git+https://github.com/fugu-ai/fugu-ocr fugu-ocr quick statement.pdf
```

`quick` is the fast path for clean PDFs on a CPU: the small reader plus `--text-layer=fast`. On a page that carries its own
text it takes that text after a spot check; every other page is read from the picture. It prints the text.
Add `--json out.jsonl` for one JSON record per page; its `path` field says which way each page was read.

For scans, and when the figures matter, use the full reader (the default). It wants a GPU:

```bash
uvx --from git+https://github.com/fugu-ai/fugu-ocr fugu-ocr statement.pdf --json out.jsonl
```

Install it for good with `uv tool install git+https://github.com/fugu-ai/fugu-ocr`; then the command is just `fugu-ocr`.
`fugu-ocr --help` lists the common options and `fugu-ocr --reader-help` lists all of them.

## Two readers

| | Small reader (`quick`, or `--reader strip`) | Full reader (default) |
|---|---|---|
| Use it for | Clean, born-digital pages | Scans, and any page where the figures matter |
| Hardware | One CPU thread is enough | A GPU. On a CPU it takes about 11 s a page |
| Speed | Under 1 s a page on one CPU thread on clean report pages; about 0.3 s with `--text-layer=fast` on PDFs that carry their own text | About 9 pages a second on an A10G with 4 worker processes; 11 as a long-running compiled service |
| Numbers | About 1.5 points less exact than the full reader | The more exact one |
| Weights to download | About 8 MB | About 150 MB (about 215 MB with the earlier weights the release also holds) |

`--text-layer=fast` is never on by default. You choose it (or `quick`, which includes it), and the output says per page
which path was taken.

## The ladder

### 1. Command line

See above. The weights go to `~/.cache/fugu-ocr` (set `FUGU_OCR_HOME` to move them) and are checked against their sha256.
`fugu-ocr weights` downloads and checks them ahead of time. `FUGU_OCR_WEIGHTS=<folder>` uses a weights folder you already have.

### 2. A local HTTP service

```bash
fugu-ocr serve --quick              # CPU; or plain `fugu-ocr serve` for the full reader
curl -s --data-binary @statement.pdf http://127.0.0.1:8000/v1/read
```

The models load once and stay loaded. It listens on 127.0.0.1 only. To listen elsewhere you must set a token:
`FUGU_OCR_TOKEN=<secret> fugu-ocr serve --host 0.0.0.0`.

### 3. Docker

```bash
docker build -t fugu-ocr .
docker run -p 8000:8000 -e FUGU_OCR_TOKEN=change-me -v fugu-ocr-data:/data fugu-ocr
curl -s -H "Authorization: Bearer change-me" --data-binary @statement.pdf http://127.0.0.1:8000/v1/read
```

The CPU image serves the quick path. For a GPU image with the full reader:

```bash
docker build -t fugu-ocr:gpu --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu124 --build-arg SERVE_ARGS="--gpu-mem-cap 4" .
docker run --gpus all -p 8000:8000 -e FUGU_OCR_TOKEN=change-me -v fugu-ocr-data:/data fugu-ocr:gpu
```

The container will not start without `FUGU_OCR_TOKEN`. Each reader process needs about 4 to 5 GiB of GPU memory;
`--gpu-mem-cap 4` holds each to 4 GiB; a page that needs more then fails with a message that says so. `--build-arg BAKE_WEIGHTS=small` (or `full`) puts the weights into the image.

### 4. Modal

```bash
modal secret create fugu-ocr-token FUGU_OCR_TOKEN=<a long random string>
modal deploy deploy/modal_app.py
```

One GPU container with the same HTTP API. See the notes at the top of [`deploy/modal_app.py`](deploy/modal_app.py).

### 5. Hugging Face

- [`deploy/hf_endpoint/`](deploy/hf_endpoint): a custom handler for Inference Endpoints. Send `{"inputs": "<PDF as base64>"}`, get the pages back.
- [`deploy/hf_space/`](deploy/hf_space): a small Gradio demo of the quick path for a CPU Space.

### 6. Agent skill

[`skills/fugu-ocr/SKILL.md`](skills/fugu-ocr/SKILL.md) teaches a coding agent to read PDFs with Fugu OCR. Copy the folder
into the folder where your agent looks for skills.

## API

```
POST /v1/read             the PDF as the body -> {"id", "status": "done", "pages": [...]}   (waits; for small files)
POST /v1/documents        the PDF as the body -> {"id", "status": "queued"}                 (returns at once)
GET  /v1/documents/{id}   -> {"id", "status": "queued" | "done" | "failed", "pages" or "error"}
GET  /healthz             -> {"status": "ok"}
Authorization: Bearer <token> on all but /healthz, when the service was started with FUGU_OCR_TOKEN set
```

```bash
id=$(curl -s -H "Authorization: Bearer $FUGU_OCR_TOKEN" -F file=@statement.pdf http://127.0.0.1:8000/v1/documents | python3 -c "import json,sys; print(json.load(sys.stdin)['id'])")
curl -s -H "Authorization: Bearer $FUGU_OCR_TOKEN" http://127.0.0.1:8000/v1/documents/$id
```

Each page is the record `fugu-ocr <pdf> --json` writes: `page`, `text`, `lines` (text, confidence, box in PDF points from
the top-left corner) and, from the full reader, `chars`. The reader and its options are fixed when the service starts.
Bodies over 50 MB are refused (`--max-mb`), and results are kept for 24 hours (`--keep-hours`). The full description is
in [`openapi.yaml`](openapi.yaml).

On a CUDA GPU the service compiles the reader when it starts (a minute or two), and its output can then differ slightly
from the single command's; `fugu-ocr serve --no-compile` gives the same bytes.

## Licence

You may run Fugu OCR inside your own organisation, for commercial work too, or for non-commercial purposes
(PolyForm Internal Use 1.0.0 or PolyForm Noncommercial 1.0.0, at your choice; see [LICENSE.md](LICENSE.md)).
You may not offer it to others as a hosted service or redistribute it; demos published by Fugu AI are the exception.

## Development

```bash
uv venv && uv pip install -e . pytest
FUGU_OCR_WEIGHTS=<release folder>/weights .venv/bin/python -m pytest    # runs the real command and the real server
python tools/sync_from_release.py <release folder>     # update the reader's code; never edit src/fugu_ocr/_reader by hand
```

Linux and macOS. The files under `src/fugu_ocr/_reader/` are the reader as released, byte for byte.
