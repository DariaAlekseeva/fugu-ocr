---
name: fugu-ocr
description: Read PDFs and scans into text with line boxes using Fugu OCR, a small OCR built for financial documents (statements, reports, invoices, receipts). Use when you need the text or the figures of a PDF, when a PDF has no usable text layer, or when a number must be traced to its place on the page.
---

# Fugu OCR

Fugu OCR turns each page of a PDF into text in reading order, with a box and a confidence for every line. It runs on
this machine; no document leaves it.

## When to use it

- A PDF (or a scan saved as PDF) whose text you need, especially financial pages with amounts.
- You need to know where on the page a line or number is.
- Not for: formulas, or images that are not PDFs (convert an image to a one-page PDF first).

## Commands

It needs `uv`. If `fugu-ocr` is not installed, put `uvx` in front of each command (`uvx fugu-ocr ...`).
That base package is small and has the quick path only. The full reader needs the extra:
`uvx --from 'fugu-ocr[full]' fugu-ocr ...` (on Linux without an NVIDIA GPU add `--index https://download.pytorch.org/whl/cpu`). Without it, `--reader full`, `--layout` and
`--format markdown` stop with one line that says so.

Use the command or the HTTP service (`fugu-ocr serve`), not `fugu-ocr app` or `fugu-ocr demo`: those open a page in a browser, for people.

Start here. With no reader named, it uses the full reader if the extra is installed and the machine has a GPU, and the
quick path if not, and says which on standard error:

```bash
fugu-ocr report.pdf --json out.jsonl
```

Clean, born-digital PDF, on a CPU whatever the machine has (under a second a page):

```bash
fugu-ocr quick report.pdf --json out.jsonl
```

Scans, photographs of pages, receipts, or any page where the exact figures matter (full reader; fast on a GPU, about
11 s a page on a CPU, so limit the pages there):

```bash
fugu-ocr report.pdf --reader full --pages 1-5 --json out.jsonl
```

Useful options: `--pages A-B` (counted from 1), `--threads N`, `--device cuda|mps|cpu`, `--layout` (full reader only:
adds `blocks` labelled heading, text, table, ... in reading order), `--format markdown` (full reader only: headings,
paragraphs and tables as Markdown on standard output), `--html out.html` (one file showing each page with the boxes
of the lines read, for a person to check), `--charts` with `--json` (beta: adds `charts`, the values of bar, line and pie
charts drawn in the PDF, each with its mark's box and whether it agrees with the printed number; refuses rather than
guesses; charts that are pictures are not read). Put the PDF before or after the options.
`fugu-ocr --reader-help` prints every option. The first run downloads weights (about 4 MB for `quick`, about 150 MB for the
full reader).

Many documents: start `fugu-ocr serve` once (`--quick` or `--reader full` to choose the reader) and POST each PDF, so the
models load once:

```bash
curl -s --data-binary @report.pdf http://127.0.0.1:8000/v1/read
```

## Reading the output

Standard output has a header line per page and then the page's text. Notes go to standard error. For anything beyond
plain text, use `--json out.jsonl`: one JSON object per line, one line per page. In the plain text a table row is one line, its
label and figures joined by two blanks, columns not aligned; in the JSON the cells of one row are separate `lines`
that share a `row` number. `--table-columns` gives tab-separated columns (it can misplace a figure where cells are
empty or merged); `--format markdown` (full reader) gives real tables.
From Python, `from fugu_ocr import read; pages = read("report.pdf")` returns the same records as a list.

```python
import json
for page in map(json.loads, open("out.jsonl")):
    page["page"]            # page number, from 1
    page["text"]            # the page's text, lines separated by "\n"
    for line in page["lines"]:
        line["text"], line["conf"], line["box"]   # box: [x0, y0, x1, y1] in PDF points from the top-left corner
    page.get("path")        # quick only: "text_layer", "text_layer+pixels" or "ocr"
    page.get("chars")       # full reader only: one entry per character, boxes are estimates
```

- `path` says how `quick` got a page: `text_layer` means the PDF's own text was taken after a spot check;
  `ocr` means the page was read from the picture. `path_reason` says why.
- `conf` is between 0 and 1. Treat lines with low confidence as doubtful, and say so when you report figures from them.
- Characters marked `"guess": true` were corrected by a rule, and `"dropped": true` marks words left out of `text` for
  low confidence.
- The HTTP service returns the same page objects as `{"id", "status", "pages": [...]}`; a document that cannot be read
  has `"status": "failed"` and an `"error"`.

## Quick path or full reader

| | `fugu-ocr quick` | `fugu-ocr --reader full` |
|---|---|---|
| Pages | Clean, born-digital | Scans, and pages whose figures must be exact |
| Hardware | CPU | GPU (slow on a CPU) |
| Numbers | About 1.5 points less exact | The more exact one |

The small reader does not turn pages that are scanned sideways or upside down; the full reader does.
If `quick` returns little text, many low-confidence lines, or `path` is `ocr` on pages that look scanned, read those
pages again with the full reader (`--pages`).

## Limits

- The text-layer shortcut trusts the PDF's own text after a spot check. It is not proof against a PDF made to deceive;
  for documents you do not trust, use the full reader without `quick`.
- The reader ignores an option it does not know; `fugu-ocr` prints a warning for those. Check standard error.
- Licence: use inside your own organisation or for non-commercial purposes. Do not offer it to others as a hosted service
  and do not redistribute it.
- Accuracy figures and supported scripts: https://huggingface.co/fugu-ai/fugu-ocr
