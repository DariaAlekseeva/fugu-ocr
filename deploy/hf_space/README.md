---
title: Fugu OCR
emoji: 🐡
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 6.32.0
python_version: "3.12"
app_file: app.py
license: other
license_name: polyform-internal-use-1.0.0-or-noncommercial-1.0.0
models:
  - fugu-ai/fugu-ocr
short_description: OCR for PDFs and scans, built for financial documents
---

# Fugu OCR

OCR for PDFs and scans, built for financial documents: every figure comes back with its place on the page.

This Space reads the first 5 pages of a PDF, PNG or JPEG. In **Auto** it takes a page's own text where a spot check
against the pixels agrees and reads pictures and pages without text by OCR, with the small reader on the CPU; **OCR only**
reads every page from its picture with the same reader. **Full reader (GPU)** reads every page with the full reader on a
shared GPU (ZeroGPU), better on scans and photos, and adds the layout step: blocks drawn on the page and a **Markdown**
tab (headings, paragraphs, pipe tables). It counts against the visitor's daily ZeroGPU quota; when there is none left,
Auto and OCR only still work. Charts drawn in a PDF (beta) come back as numbers.

The Space's hardware must be ZeroGPU for the full reader to run on a GPU; on CPU hardware that mode runs on the CPU,
about 10 s a page.

Files are processed for one request only and are not stored.

The examples are real public documents; their sources and licences are listed in [examples/SOURCES.md](examples/SOURCES.md).

- Code and instructions: https://github.com/fugu-ai/fugu-ocr
- Model card: https://huggingface.co/fugu-ai/fugu-ocr
- Install: `pip install fugu-ocr`
