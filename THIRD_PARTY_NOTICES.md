# Third-party notices

## lexicon_en.txt

`lexicon_en.txt` (an 80,000-word English list with counts) comes from `paperweight/tinyfix`
(https://huggingface.co/paperweight/tinyfix), under the MIT License:

```
MIT License

Copyright (c) 2026 Caleb Fahlgren

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Runtime dependencies (installed separately, not included in this repository)

`read_pdf.py` needs the Python packages below. They are not part of this repository: `uv` or `pip` installs them from PyPI.
Each is under its own licence. The licence texts and third-party notices ship inside each installed distribution (the paths
are relative to the Python environment's `site-packages` folder) and at the project's home. The labels are those the packages
declared in the versions named at the end; other versions and platforms can bundle different components.

| Package (import name) | Licence as declared by the package | Licence files in the installed distribution | Project |
|---|---|---|---|
| torch (`torch`) | Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND ISC AND MIT AND Zlib | `torch-<version>.dist-info/licenses/LICENSE` and `licenses/third_party/` | https://pytorch.org |
| numpy (`numpy`) | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | `numpy-<version>.dist-info/licenses/LICENSE.txt` and the files beside it | https://numpy.org |
| pillow (`PIL`) | MIT-CMU | `pillow-<version>.dist-info/licenses/LICENSE` | https://pillow.readthedocs.io |
| numba (`numba`) | BSD (as declared); it installs llvmlite: BSD-2-Clause AND Apache-2.0 WITH LLVM-exception | `numba-<version>.dist-info/licenses/LICENSE` and `LICENSES.third-party`; `llvmlite-<version>.dist-info/licenses/` | https://numba.pydata.org |
| scipy (`scipy`) | BSD License (as declared), with separate licences for bundled components | `scipy-<version>.dist-info/LICENSE.txt` | https://scipy.org |
| onnxruntime (`onnxruntime`) | MIT License | `onnxruntime/LICENSE` and `onnxruntime/ThirdPartyNotices.txt` | https://onnxruntime.ai |
| pypdfium2 (`pypdfium2`), which carries the PDFium library | "BSD-3-Clause, Apache-2.0, dependency licenses" (as declared). The wrapper, the PDFium library and PDFium's bundled components each have their own notices | `pypdfium2-<version>.dist-info/licenses/`, including `BUILD_LICENSES/` for PDFium and its components | https://github.com/pypdfium2-team/pypdfium2 |

Optional, only when an ONNX graph is exported again (the shipped graphs do not need it): `onnx`, Apache-2.0 as declared by the
package, with its `LICENSE` and `NOTICE` in the installed distribution.

Versions the labels were read from: torch 2.15.0, numpy 2.5.5, pillow 13.0.0, numba 0.68.1 (llvmlite 0.50.0), pypdfium2 5.15.2,
scipy 1.18.1, onnxruntime 1.32.0.
