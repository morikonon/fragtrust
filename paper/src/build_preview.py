"""Page-count preview: draft.rendered.md -> LNCS-sized HTML -> PDF via headless Chrome.

Geometry follows the Springer LNCS template (page 155x235 mm, text block 122x193 mm, Times 10 pt,
abstract and references 9 pt). It approximates Word layout closely enough to measure length.
Usage: python build_preview.py [--reserve-case-study]
Tables wider than the 122 mm text block are listed after the page count.
"""
import argparse
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

import markdown

PAPER = Path(__file__).resolve().parents[1]
OUT = PAPER / "preview"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
CHROME_TIMEOUT = 120
FIG_WIDTH_MM = {"reliability": 122, "risk_coverage": 90, "entropy": 122, "disk_map": 122}

CSS = """
@page { size: 155mm 235mm; margin: 21mm 16.5mm 21mm 16.5mm; }
body { font-family: "Times New Roman", Times, serif; font-size: 10pt; line-height: 1.2;
       text-align: justify; hyphens: auto; margin: 0; }
h1 { font-size: 14pt; text-align: center; margin: 12mm 0 10mm; font-weight: bold; line-height: 1.25; }
h2 { font-size: 12pt; margin: 6mm 0 3mm; }
h3 { font-size: 10pt; margin: 4mm 0 2mm; }
p { margin: 0; text-indent: 4mm; }
h1 + p, h2 + p, h3 + p, .cap, .abstract p, li p { text-indent: 0; }
.abstract { font-size: 9pt; margin: 0 8mm 6mm; }
.abstract p { margin-bottom: 2mm; }
.authors { text-align: center; margin-bottom: 8mm; }
.cap { font-size: 9pt; margin: 3mm 0 2mm; text-align: center; }
table { border-collapse: collapse; margin: 0 auto 4mm; font-size: 8pt; line-height: 1.1; }
th, td { padding: 0.4mm 1.2mm; text-align: left; hyphens: manual; }
th { font-weight: normal; vertical-align: bottom; }
td { white-space: nowrap; vertical-align: top; }
td:first-child { white-space: normal; }
.sd { display: block; font-size: 6.5pt; }
@media screen { body { width: 122mm; } }
thead tr { border-top: 1px solid #000; border-bottom: 0.5px solid #000; }
tbody tr:last-child { border-bottom: 1px solid #000; }
figure { margin: 3mm 0; text-align: center; break-inside: avoid; }
.float { break-inside: avoid; }
.refs { font-size: 9pt; }
.refs p { text-indent: 0; margin-bottom: 0.6mm; }
.reserve { height: 150mm; border: 1px dashed #888; color: #888; font-size: 9pt;
           display: flex; align-items: center; justify-content: center; margin: 3mm 0; }
"""

MEASURE = """for (const d of document.querySelectorAll('[data-table]'))
  if (d.querySelector('table').offsetWidth > document.body.clientWidth) d.dataset.wide = '1';"""


def table_md(name: str) -> str:
    path = PAPER / "tables" / f"{name}.md"
    rows = [line for line in path.read_text().splitlines() if line.startswith("|")]
    return "\n".join(rows)


def table_html(name: str) -> str:
    """Markdown table to HTML; the std of a "mean±std" cell goes on a small second line to keep columns narrow."""
    html = markdown.markdown(table_md(name), extensions=["tables"])
    return re.sub(r"<td>([^<±]*)±([^<]*)</td>", r'<td>\1<span class="sd">±\2</span></td>', html)


def build(reserve: bool) -> Path:
    text = (PAPER / "draft.rendered.md").read_text()
    out = []
    for block in re.split(r"\n\s*\n", text):
        block = block.strip()
        tables = re.findall(r"TABLE \d+: paper/tables/(\w+)\.md", block)
        figure = re.search(r"FIGURE \d+: paper/figures/(\w+)\.png(?! \(not)", block)
        block = re.sub(r"<!--.*?-->", "", block, flags=re.S).strip()
        if tables:
            out.append(("tables", tables))
        if figure:
            out.append(("figure", figure.group(1)))
        if block:
            out.append(("md", block))

    html, i = [], 0
    while i < len(out):
        kind, val = out[i]
        if kind == "tables":
            # LNCS: table caption above the table; the caption is the next markdown block.
            nxt = out[i + 1] if i + 1 < len(out) and out[i + 1][0] == "md" else None
            cap = markdown.markdown(nxt[1]) if nxt and nxt[1].startswith("**Table") else ""
            body = "".join(f'<div data-table="{t}">{table_html(t)}</div>' for t in val if (PAPER / "tables" / f"{t}.md").exists())
            html.append(f'<div class="float"><div class="cap">{cap}</div>{body}</div>')
            i += 2 if cap else 1
            continue
        if kind == "figure":
            nxt = out[i + 1] if i + 1 < len(out) and out[i + 1][0] == "md" else None
            cap = markdown.markdown(nxt[1]) if nxt and nxt[1].startswith("**Fig") else ""
            w = FIG_WIDTH_MM.get(val, 122)
            html.append(f'<figure><img src="../figures/{val}.png" style="width:{w}mm">'
                        f'<div class="cap">{cap}</div></figure>')
            i += 2 if cap else 1
            continue
        html.append(markdown.markdown(val, extensions=["tables"]))
        i += 1

    doc = "\n".join(html)
    doc = re.sub(r"(<h1>.*?</h1>)", r'\1<div class="authors">Anonymous Authors</div>', doc, count=1)
    doc = re.sub(r"(<p><strong>Abstract\.</strong>.*?</p>\s*<p><strong>Keywords.*?</p>)",
                 r'<div class="abstract">\1</div>', doc, count=1, flags=re.S)
    doc = re.sub(r"(<h2>References</h2>)(.*)$", r'\1<div class="refs">\2</div>', doc, flags=re.S)
    if reserve:
        doc = re.sub(r"(<h3>6\.4 RQ4.*?</h3>)", r'\1<div class="reserve">case study: Tables 4–5, Fig. 2'
                     ' (reserved)</div>', doc, count=1)
    OUT.mkdir(exist_ok=True)
    stem = "preview_reserved" if reserve else "preview"
    html_path = OUT / f"{stem}.html"
    html_path.write_text(f"<!doctype html><html><head><meta charset='utf-8'><style>{CSS}</style>"
                         f"</head><body>{doc}<script>{MEASURE}</script></body></html>")
    pdf = OUT / f"{stem}.pdf"
    chrome(["--no-pdf-header-footer", f"--print-to-pdf={pdf}", html_path.as_uri()], pdf, b"%%EOF")
    return pdf


def chrome(args: list[str], out: Path, done: bytes, stdout: bool = False) -> None:
    """Headless Chrome in a fresh profile, writing `out` (its stdout if `stdout`). Chrome sometimes does
    not exit after writing, so it is killed once `out` ends with `done`, or after CHROME_TIMEOUT seconds."""
    out.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile, open(out if stdout else os.devnull, "wb") as sink:
        proc = subprocess.Popen([CHROME, "--headless", "--disable-gpu", f"--user-data-dir={profile}", *args],
                                stdout=sink, stderr=subprocess.DEVNULL)
        deadline = time.monotonic() + CHROME_TIMEOUT
        while proc.poll() is None and not (out.exists() and out.read_bytes().rstrip().endswith(done)):
            if time.monotonic() > deadline:
                proc.kill()
                raise TimeoutError(f"Chrome did not finish {out.name} in {CHROME_TIMEOUT} s")
            time.sleep(0.2)
        proc.kill()
        proc.wait()


def wide_tables(html_path: Path) -> list[str]:
    """Tables wider than the text block, measured by the same Chrome on a 122 mm wide page body."""
    dom = html_path.with_suffix(".dom.html")
    chrome(["--dump-dom", html_path.as_uri()], dom, b"</html>", stdout=True)
    return re.findall(r'data-table="(\w+)"[^>]*data-wide="1"', dom.read_text())


def pages(pdf: Path) -> int:
    return len(re.findall(rb"/Type\s*/Page[^s]", pdf.read_bytes()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reserve-case-study", action="store_true")
    pdf = build(ap.parse_args().reserve_case_study)
    print(pdf, pages(pdf), "pages")
    wide = wide_tables(pdf.with_suffix(".html"))
    print("tables wider than 122 mm:", ", ".join(wide) if wide else "none")
