"""python -m fugu_ocr.charts file.pdf N [N ...]: the process charts.read() runs. Prints {"ready": true} once the PDF is
open, then one JSON line per page (numbers from 1): {"page": N, "charts": [...]}."""
import json, sys

import pypdfium2

from . import page_charts

doc = pypdfium2.PdfDocument(sys.argv[1])
print('{"ready": true}', flush=True)
for n in map(int, sys.argv[2:]):
    try:
        body = json.dumps({"page": n, "charts": page_charts(doc, n - 1)}, allow_nan=False)  # NaN is not JSON
    except Exception as e:
        body = json.dumps({"page": n, "charts": [{"refused": f"the chart reader failed ({type(e).__name__})"}]})
    print(body, flush=True)
