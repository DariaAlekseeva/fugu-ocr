"""Hugging Face Inference Endpoints custom handler: a PDF in, its pages out.

Put this file and requirements.txt at the top of the model repository the endpoint is created from. Request body:
{"inputs": "<the PDF, base64>"} (raw PDF bytes are taken too). Answer: {"id", "status", "pages": [...]}, the same
document object as the HTTP API in the GitHub repository. Untested against the Hub.
"""
import base64, json, os
from pathlib import Path


class EndpointHandler:
    def __init__(self, path=""):
        if (Path(path) / "weights").is_dir():  # the model repository holds the weights: use them, download nothing
            os.environ.setdefault("FUGU_OCR_WEIGHTS", str(Path(path) / "weights"))
        from fugu_ocr.server import Service
        self.service = Service()  # the full reader; Service(["--reader", "strip", "--device", "cpu"]) for a CPU endpoint

    def __call__(self, data):
        pdf = data.get("inputs", data) if isinstance(data, dict) else data
        if isinstance(pdf, str):
            pdf = base64.b64decode(pdf)
        doc = self.service.submit(bytes(pdf))
        return json.loads(self.service.wait(doc, timeout=600))
