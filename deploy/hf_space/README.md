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

This Space runs the small reader on a CPU, on the first 10 pages of a PDF, PNG or JPEG. In **Auto** it takes a page's
own text where a spot check against the pixels agrees and reads pictures and pages without text by OCR; **OCR only**
reads every page from its picture. Charts drawn in a PDF (beta) come back as numbers. The full reader, for scans and
exact figures, runs on a GPU.

Files are processed for one request only and are not stored.

The examples are real public documents; their sources and licences are listed in [examples/SOURCES.md](examples/SOURCES.md).

- Code and instructions: https://github.com/fugu-ai/fugu-ocr
- Model card: https://huggingface.co/fugu-ai/fugu-ocr
- Install: `pip install fugu-ocr`
