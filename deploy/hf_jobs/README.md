# Fugu OCR on Hugging Face Jobs

Read a large batch of page images or PDFs on rented machines that start when you run the command and stop when the work is
done. You pay by the minute; there is no service to keep running. Two scripts, the same apart from the reader:

| Script | Reader | Machine (default) | Speed, measured |
|---|---|---|---|
| [`fugu-ocr.py`](fugu-ocr.py) | Full reader: scans, and wherever every figure matters | `a10g-small` GPU ($1.00 an hour) | 9.2 pages a second on report PDFs, start-up included (1,309 pages in 142 s) |
| [`fugu-ocr-cpu.py`](fugu-ocr-cpu.py) | Small reader, no PyTorch: clean, born-digital pages | `cpu-upgrade` | about 0.5 s a page per core |

Hugging Face Jobs needs pay-as-you-go credit on your account and the `hf` CLI (1.32 or later reads the machine and token
from the script itself). A smoke test on the demo dataset the other OCR recipes use:

```bash
hf jobs uv run --flavor a10g-small --secrets HF_TOKEN \
    https://raw.githubusercontent.com/fugu-ai/fugu-ocr/main/deploy/hf_jobs/fugu-ocr.py \
    uv-scripts/ocr-demo <your-name>/fugu-ocr-demo --max-samples 20
```

**Input:** a Hub dataset of page images (`--image-column`, default `image`), a Hub dataset repo of PDF files (`--pdfs`;
each PDF is read whole), or, on your own machine with `uv run`, a local folder of images or PDFs.

**Output:** parquet parts under `data/` in the output dataset, one row per page: `id`, `page`, `markdown` (the text; rename
with `--output-column`), `fugu_ocr` (the page's full record as JSON: lines with boxes in PDF points, confidences, table
rows; with `--charts`, the values of charts drawn in PDFs, beta) and `error`. Load it with
`datasets.load_dataset("<your-name>/fugu-ocr-demo", data_dir="data")`. Running the same command again skips the parts
already written, so a stopped job can be restarted.

**A million pages:** start N jobs side by side, each with `--shard i/N`. Each job streams only its own files of the
dataset (with fewer files than jobs it falls back to every N-th row and says so). At about 9-11 pages a second per A10G,
a million pages are about 30 GPU-hours, roughly $30 at `a10g-small` prices, and 20 jobs finish in about 1.5 hours:

```bash
for i in $(seq 0 19); do
  hf jobs uv run --detach --flavor a10g-small --secrets HF_TOKEN --timeout 4h \
      https://raw.githubusercontent.com/fugu-ai/fugu-ocr/main/deploy/hf_jobs/fugu-ocr.py \
      <input-dataset> <your-name>/<output-dataset> --shard $i/20
done
```

Each job spends about a minute starting: installing (about 20 s on a GPU machine), then the weights and models (about
30 s). Measured on an A10G with the same script under `uv run`; Hugging Face's own start-up time comes on top.
