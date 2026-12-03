"""--html: one self-contained HTML file that shows each page with the boxes of the lines that were read.

The page pictures are rendered here with PDFium and embedded as JPEG data; there are no external scripts, styles or fonts.
"""
import base64, html, io, json

DPI = 100      # of the embedded page pictures: legible, and a 20-page document stays a few MB
QUALITY = 60

# where the reader says a page's text came from; the full reader's records do not say, and then the view says nothing
PATHS = {"text_layer": "text from the PDF", "text_layer+pixels": "text from the PDF, parts read from the picture", "ocr": "read from the picture"}

CSS = """
:root { color-scheme: light dark; --bg: #f6f6f4; --fg: #1b1b1b; --dim: #666; --card: #fff; --edge: #d8d8d4; --box: #0a66c2; --hot: #e8590c; }
@media (prefers-color-scheme: dark) { :root { --bg: #161616; --fg: #e6e6e6; --dim: #999; --card: #1f1f1f; --edge: #3a3a3a; --box: #6cb2ff; --hot: #ffa94d; } }
* { box-sizing: border-box; }
body { margin: 0; padding: 16px; background: var(--bg); color: var(--fg); font: 14px/1.45 system-ui, sans-serif; }
h1 { font-size: 16px; margin: 0 0 4px; } p.sub { margin: 0 0 16px; color: var(--dim); }
section { display: grid; grid-template-columns: minmax(0, 1.2fr) minmax(0, 1fr); gap: 16px; margin-bottom: 24px; align-items: start; }
@media (max-width: 800px) { section { grid-template-columns: 1fr; } }
h2 { grid-column: 1 / -1; font-size: 13px; font-weight: 600; margin: 0; }
h2 span { font-weight: 400; color: var(--dim); border: 1px solid var(--edge); border-radius: 10px; padding: 1px 8px; margin-left: 8px; }
.pic { position: relative; border: 1px solid var(--edge); background: #fff; line-height: 0; }
.pic img { width: 100%; height: auto; }
.pic svg { position: absolute; inset: 0; width: 100%; height: 100%; }
rect.l { fill: transparent; stroke: var(--box); stroke-width: 0.6; vector-effect: non-scaling-stroke; cursor: pointer; }
rect.l.on { stroke: var(--hot); stroke-width: 2; fill: color-mix(in srgb, var(--hot) 15%, transparent); }
rect.c { fill: none; stroke: var(--hot); stroke-width: 0.5; vector-effect: non-scaling-stroke; pointer-events: none; }
.txt { background: var(--card); border: 1px solid var(--edge); padding: 8px; font: 12.5px/1.5 ui-monospace, Menlo, Consolas, monospace; min-width: 0; }
/* a long line wraps inside the pane, its continuation indented so that it still reads as one line */
.txt div { white-space: pre-wrap; overflow-wrap: anywhere; padding: 0 4px 0 2.5ch; text-indent: -2ch; border-radius: 3px; cursor: default; min-height: 1.5em; }
.txt span + span { padding-left: 1ch; border-left: 1px solid var(--edge); }  /* the cells of a table row */
nav { position: sticky; top: 0; z-index: 1; background: var(--bg); padding: 6px 0; margin-bottom: 12px; border-bottom: 1px solid var(--edge);
  display: flex; flex-wrap: wrap; gap: 4px; align-items: center; font-size: 12.5px; }
nav a { color: var(--fg); text-decoration: none; border: 1px solid var(--edge); border-radius: 6px; padding: 1px 7px; background: var(--card); }
nav a:hover, nav a:focus-visible { border-color: var(--box); }
section { scroll-margin-top: 48px; }
.txt div.on { background: color-mix(in srgb, var(--hot) 25%, transparent); }
.txt span.on { background: color-mix(in srgb, var(--hot) 45%, transparent); border-radius: 3px; }
.txt span.low { color: var(--dim); }
"""

JS = """
const NS = "http://www.w3.org/2000/svg";
for (const sec of document.querySelectorAll("section")) {
  const page = JSON.parse(sec.querySelector("script").textContent);
  const svg = sec.querySelector("svg"), txt = sec.querySelector(".txt");
  const rect = (b, cls) => { const r = document.createElementNS(NS, "rect");
    r.setAttribute("x", b[0]); r.setAttribute("y", b[1]); r.setAttribute("width", b[2] - b[0]); r.setAttribute("height", b[3] - b[1]);
    r.setAttribute("class", cls); svg.appendChild(r); return r; };
  let row = null, last;  // the lines of one table row share a line of text, as in the reader's plain text
  page.lines.forEach((line, i) => {
    const r = rect(line.box, "l"), cell = document.createElement("span");
    if (line.row == null || line.row !== last) { row = document.createElement("div"); row.boxes = []; txt.appendChild(row); }
    else row.appendChild(document.createTextNode("  "));  // copied text keeps the cells apart, as in the reader's plain text
    last = line.row == null ? null : line.row;
    cell.textContent = line.text; cell.title = "confidence " + line.conf; if (line.conf < 0.8) cell.className = "low";
    row.appendChild(cell); row.boxes.push(r);
    const mine = row;
    let chars = [];
    const on = () => { r.classList.add("on"); cell.classList.add("on"); mine.classList.add("on"); chars = (page.chars[i] || []).map(b => rect(b, "c")); };
    const off = () => { r.classList.remove("on"); cell.classList.remove("on"); mine.classList.remove("on"); chars.forEach(c => c.remove()); };
    for (const el of [r, cell]) { el.addEventListener("mouseenter", on); el.addEventListener("mouseleave", off); }
    r.addEventListener("click", () => mine.scrollIntoView({block: "nearest"}));
  });
  for (const d of txt.children) {  // pointing at a row's line shows every box of the row
    d.addEventListener("mouseenter", () => { d.classList.add("on"); d.boxes.forEach(r => r.classList.add("on")); });
    d.addEventListener("mouseleave", () => { d.classList.remove("on"); d.boxes.forEach(r => r.classList.remove("on")); });
  }
}
"""


def page_data(record):
    """What the page's script needs: the lines that have text and a box, and each one's character boxes (full reader)."""
    lines = [(i, l) for i, l in enumerate(record.get("lines") or []) if l.get("box") and l.get("text")]
    chars = {}
    for c in record.get("chars") or []:
        if c.get("box") and not c.get("dropped") and "line" in c:
            chars.setdefault(c["line"], []).append(c["box"])
    if not lines and record.get("text"):  # a reader that gives no line boxes: the text alone
        return {"lines": [], "chars": [], "text": record["text"]}
    return {"lines": [{"text": l["text"], "conf": l.get("conf", 1), "box": l["box"], "row": l.get("row")} for _, l in lines],
            "chars": [chars.get(i, []) for i, _ in lines]}


def write(pdf, records, out, name=None):
    """Write the view of these page records (as --json gives them) of this PDF to the file `out`."""
    import pypdfium2
    doc = pypdfium2.PdfDocument(pdf)
    parts = []
    for record in records:
        page = doc[record["page"] - 1]
        width, height = page.get_size()
        buf = io.BytesIO()
        page.render(scale=DPI / 72).to_pil().convert("RGB").save(buf, "JPEG", quality=QUALITY)
        data = page_data(record)
        embedded = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")  # no "</script>" inside the script element
        label = PATHS.get(record.get("path"))
        plain = f"<div>{html.escape(data['text'])}</div>" if "text" in data else ""
        parts.append(
            f'<section id="page-{record["page"]}"><h2>Page {record["page"]}{f"<span>{label}</span>" if label else ""}</h2>'
            f'<div class="pic"><img alt="page {record["page"]}" loading="lazy" src="data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode()}">'
            f'<svg viewBox="0 0 {width:.2f} {height:.2f}" preserveAspectRatio="none"></svg></div>'
            f'<div class="txt">{plain}</div>'
            f'<script type="application/json">{embedded}</script></section>')
    doc.close()
    index = ("<nav aria-label=\"Pages\">Pages " + "".join(f'<a href="#page-{r["page"]}">{r["page"]}</a>' for r in records) + "</nav>"
             if len(records) > 1 else "")
    name = html.escape(name or str(pdf).replace("\\", "/").rsplit("/", 1)[-1])
    with open(out, "w", encoding="utf-8") as f:
        f.write(f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
                f"<title>{name}: Fugu OCR</title><style>{CSS}</style></head><body><h1>{name}</h1>"
                f'<p class="sub">Read by Fugu OCR. Each box is a piece of text that was read; point at a line or a box to see the other. A table row is one line.</p>'
                f"{index}{''.join(parts)}<script>{JS}</script></body></html>")
