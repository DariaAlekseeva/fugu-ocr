# Fugu OCR on Hugging Face Jobs

Read a large batch of page images or PDFs on rented machines that start when you run the command and stop when the work is
done. You pay by the minute; there is no service to keep running. Two scripts, the same apart from the reader:

| Script | Reader | Machine (default) | Pages a second per job | A million pages |
|---|---|---|---|---|
| [`fugu-ocr.py`](fugu-ocr.py) | Full reader: scans, and wherever every figure matters | `l4x1`: L4 GPU, 8 cores, $0.80 an hour | 6.1 | about $36 |
| [`fugu-ocr-cpu.py`](fugu-ocr-cpu.py) | Small reader, no PyTorch: clean, born-digital pages | `cpu-upgrade`: 8 cores, $0.03 an hour | 2 to 3 on reports, laws and papers; 5 to 6.5 on manuals | about $3 to $4 on reports; $1.30 to $1.70 on light pages |

Measured on Hugging Face Jobs on 3 December 2026: the 4,999 page images of DocLayNet v1.2's test split
(`docling-project/DocLayNet-v1.2`, about 1,000 pixels a side), 0 errors on every run. The small reader's time grows with the
text on a page; the dataset's files hold one kind of document each, which is how the spread showed. Other GPU machines, on
the same 3,000 pages:

| `--flavor` | Cores | Price | Pages a second | A million pages |
|---|---|---|---|---|
| `l4x1` (default) | 8 | $0.80 an hour | 6.1 | about $36 |
| `a10g-small` | 4 | $1.00 an hour | 5.6 | about $50 |
| `a10g-large` | 12 | $1.50 an hour | 7.9 | about $53, the fastest |

Each output part's log line gives its fetch, wait, read and upload times; on every run above the reader never waited for
pages after the first part.

Hugging Face Jobs needs pay-as-you-go credit on your account and the `hf` CLI (1.32 or later reads the machine and token
from the script itself). A smoke test on the demo dataset the other OCR recipes use:

```bash
hf jobs uv run --flavor l4x1 --secrets HF_TOKEN \
    https://raw.githubusercontent.com/fugu-ai/fugu-ocr/main/deploy/hf_jobs/fugu-ocr.py \
    uv-scripts/ocr-demo <your-name>/fugu-ocr-demo --max-samples 20
```

**Input:** a Hub dataset of page images (`--image-column`, default `image`), a Hub dataset repo of PDF files (`--pdfs`;
each PDF is read whole), or, on your own machine with `uv run`, a local folder of images or PDFs.

**PDFs are read page by page as they need:** a page's own text is taken where a spot check against its picture agrees,
and only its pictures (and pages without usable text, such as scans) are OCR'd. Each line's `source` in `fugu_ocr` says
`pdf` or `pixels`. `--ocr-only` reads every page from its picture. The speeds above are for page images, all OCR; digital
PDFs go faster.

**Output:** parquet parts under `data/` in the output dataset, one row per page: `id`, `page`, `markdown` (the text; rename
with `--output-column`), `fugu_ocr` (the page's full record as JSON: lines with boxes in PDF points, confidences, table
rows; with `--charts`, the values of charts drawn in PDFs, beta) and `error`. Load it with
`datasets.load_dataset("<your-name>/fugu-ocr-demo", data_dir="data")`. Running the same command again skips the parts
already written, so a stopped job can be restarted.

**A million pages:** start N jobs side by side, each with `--shard i/N`; Hugging Face has no built-in way to spread one
job over machines. Each job streams only its own files of the dataset (with fewer files than jobs it falls back to every
N-th row and says so). Jobs bill by the minute and each pays about a minute of start-up, so give every job at least
20 to 30 minutes of work. On GPUs, 20 jobs read a million pages in about 2.5 hours for about $36:

```bash
for i in $(seq 0 19); do
  hf jobs uv run --detach --flavor l4x1 --secrets HF_TOKEN --timeout 4h \
      https://raw.githubusercontent.com/fugu-ai/fugu-ocr/main/deploy/hf_jobs/fugu-ocr.py \
      <input-dataset> <your-name>/<output-dataset> --shard $i/20
done
```

On CPUs, 100 jobs (`--shard $i/100`, `fugu-ocr-cpu.py`, `--flavor cpu-upgrade`) read a million clean report pages in about
an hour for about $3 to $4.

Each job spends about a minute starting: installing, then the weights and models. The GPU script sizes its reader workers
to the machine's memory and GPU memory, and the CPU script runs one reader per two of the container's cores.
