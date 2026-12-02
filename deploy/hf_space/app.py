"""A small Gradio demo for a Hugging Face Space (CPU): the quick path on the first pages of a PDF.

Untested against the Hub. Hosting this demo for others is reserved to Fugu AI by the licence; run it for yourself or
inside your organisation.
"""
import json, subprocess, tempfile

import gradio as gr

MAX_PAGES = 5


def read(pdf):
    if not pdf:
        return ""
    with tempfile.TemporaryDirectory() as tmp:
        out = f"{tmp}/out.jsonl"
        done = subprocess.run(["fugu-ocr", "quick", pdf, "--threads", "2", "--pages", f"1-{MAX_PAGES}", "--json", out],
                              capture_output=True, text=True)
        if done.returncode:
            raise gr.Error(done.stderr.strip()[-500:] or "the PDF could not be read")
        pages = [json.loads(line) for line in open(out, encoding="utf-8")]
    return "\n\n".join(f"--- page {p['page']} (read by: {p.get('path', 'ocr')}) ---\n{p['text']}" for p in pages)


demo = gr.Interface(
    fn=read,
    inputs=gr.File(label="PDF", file_types=[".pdf"], type="filepath"),
    outputs=gr.Textbox(label=f"Text of the first {MAX_PAGES} pages", lines=30),
    title="Fugu OCR, quick path",
    description="The small CPU reader. On pages that carry their own text it takes that text after a spot check "
                "(text_layer); other pages are read from the picture (ocr). For scans and exact figures use the full reader.",
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
