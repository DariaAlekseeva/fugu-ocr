"""The two Hugging Face Jobs scripts are one script with two headers: a fix made in one must not be missing from the other."""
from pathlib import Path

D = Path(__file__).resolve().parent.parent / "deploy" / "hf_jobs"


def body(name):
    lines = (D / name).read_text().splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith("import argparse"))
    return [l for l in lines[start:] if not l.startswith("READER = ")]


def test_gpu_and_cpu_scripts_differ_only_in_the_reader():
    assert body("fugu-ocr.py") == body("fugu-ocr-cpu.py")
