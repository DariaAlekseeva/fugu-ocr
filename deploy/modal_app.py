"""Fugu OCR on Modal: one GPU container running `fugu-ocr serve` behind a web endpoint.

    modal secret create fugu-ocr-token FUGU_OCR_TOKEN=<a long random string>
    modal deploy deploy/modal_app.py

The API is the one in openapi.yaml; every request needs `Authorization: Bearer <token>`. Weights are downloaded once into
the Volume "fugu-ocr-weights". Queued documents and their results live on the container's own disk, so the app is kept to
one container: with more, a GET for a result could reach a container that never saw the document.
"""
import subprocess

import modal

app = modal.App("fugu-ocr")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("g++", "git")  # g++: the reader builds two small C++ helpers at first run
    .pip_install("fugu-ocr[full] @ git+https://github.com/fugu-ai/fugu-ocr")  # full: PyTorch with CUDA
    .env({"FUGU_OCR_HOME": "/cache"})
)
weights = modal.Volume.from_name("fugu-ocr-weights", create_if_missing=True)


@app.function(
    image=image,
    gpu="A10G",
    volumes={"/cache/blobs": weights},  # only the downloaded weight files; the rest of /cache stays on local disk
    secrets=[modal.Secret.from_name("fugu-ocr-token")],
    max_containers=1,
    scaledown_window=300,
    timeout=3600,
)
@modal.concurrent(max_inputs=64)
@modal.web_server(8000, startup_timeout=600)
def api():
    # --gpu-mem-cap 4: each reader process may hold at most 4 GiB of GPU memory; a page that needs more fails with a
    # message that names the option. Drop it if you see that.
    # On a GPU the daemon compiles the reader at start (a minute or two); add "--no-compile" to skip that.
    subprocess.Popen(["fugu-ocr", "serve", "--host", "0.0.0.0", "--port", "8000", "--reader", "full", "--gpu-mem-cap", "4"])
