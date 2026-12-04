"""Approximate PDF of a .docx for checking layout and length: WordprocessingML -> HTML -> headless Chrome.

Reads the document, its styles (with inheritance), numbering, tables, inline images and page setup, and
maps them to CSS. textutil's docx -> html conversion drops styles, images and table rules, so it is not
used. Word breaks lines and pages differently, so the page count is an estimate to be confirmed in Word.
Usage: python docx_preview.py file.docx  (writes file.pdf next to it)
"""
import base64
import re
import sys
import tempfile
import zipfile
import xml.etree.ElementTree as ET
from html import escape
from pathlib import Path

from build_preview import chrome, pages

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
R_EMBED = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed"
A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
WP = "{http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing}"
PKG_REL = "{http://schemas.openxmlformats.org/package/2006/relationships}Relationship"
# Single line spacing of Times relative to the font size, used for "atLeast" and "auto" spacing.
SINGLE = 1.15
# Chrome keeps a whole following paragraph with a keep-with-next heading, Word only its first lines, so the
# keep is applied only when a heading, caption, table or figure follows.
TEXT_STYLES = {"Normal", "p1a", "Heading3", "numitem"}


def val(el, tag: str, attr: str = "val"):
    child = el.find(W + tag) if el is not None else None
    return None if child is None else child.get(W + attr, "1")


def pt(twips) -> float:
    return int(twips) / 20


class Docx:
    def __init__(self, path: Path):
        self.zip = zipfile.ZipFile(path)
        self.doc = ET.fromstring(self.zip.read("word/document.xml"))
        styles = ET.fromstring(self.zip.read("word/styles.xml"))
        self.styles = {s.get(W + "styleId"): s for s in styles.iter(W + "style")}
        self.default_rpr = styles.find(f"{W}docDefaults/{W}rPrDefault/{W}rPr")
        numbering = ET.fromstring(self.zip.read("word/numbering.xml"))
        self.levels = {int(a.get(W + "abstractNumId")): a.findall(W + "lvl") for a in numbering.iter(W + "abstractNum")}
        rels = ET.fromstring(self.zip.read("word/_rels/document.xml.rels"))
        self.rels = {r.get("Id"): "word/" + r.get("Target") for r in rels.iter(PKG_REL)}
        self.counters: dict[int, list[int]] = {}

    def chain(self, style_id: str | None) -> list:
        """Style elements from the base to `style_id`, so later ones override earlier ones."""
        out = []
        while style_id in self.styles:
            out.insert(0, self.styles[style_id])
            style_id = val(self.styles[style_id], "basedOn")
        return out

    def layers(self, style_id: str | None, kind: str) -> list:
        return [s.find(W + kind) for s in self.chain(style_id)]


def merge(layers: list) -> dict:
    """Effective properties of pPr/rPr elements applied in order; spacing, ind and numPr merge per attribute."""
    out: dict = {}
    for layer in layers:
        if layer is None:
            continue
        for child in layer:
            tag = child.tag[len(W):]
            if tag in ("spacing", "ind", "numPr"):
                sub = out.setdefault(tag, {})
                sub.update({k[len(W):]: v for k, v in child.attrib.items()})
                sub.update({g.tag[len(W):]: g.get(W + "val") for g in child})
            else:
                out[tag] = child.get(W + "val", "1")
    return out


def on(p: dict, key: str) -> bool:
    return p.get(key, "0") not in ("0", "false")


def run_css(p: dict) -> str:
    css = [f"font-size:{int(p.get('sz', 20)) / 2}pt"]
    if on(p, "b"):
        css.append("font-weight:bold")
    if on(p, "i"):
        css.append("font-style:italic")
    if "color" in p:
        css.append(f"color:#{p['color']}")
    return ";".join(css)


def runs_html(d: Docx, par, style_id: str) -> str:
    out = []
    for r in par.iter(W + "r"):
        direct = r.find(W + "rPr")
        rp = merge([d.default_rpr, *d.layers(style_id, "rPr"), *d.layers(val(direct, "rStyle"), "rPr"), direct])
        html = ""
        for child in r:
            tag = child.tag[len(W):]
            if tag == "t":
                html += escape(child.text or "")
            elif tag == "tab":
                html += "&emsp;"
            elif tag == "br":
                html += "<br>"
            elif tag == "drawing":
                ext = child.find(f".//{WP}extent")
                data = base64.b64encode(d.zip.read(d.rels[child.find(f".//{A}blip").get(R_EMBED)])).decode()
                html += f'<img src="data:image/png;base64,{data}" style="width:{int(ext.get("cx")) / 36000}mm">'
            elif tag == "instrText":
                return ""
        if rp.get("vertAlign") == "subscript":
            html = f"<sub>{html}</sub>"
        out.append(f'<span style="{run_css(rp)}">{html}</span>')
    return "".join(out)


def number_label(d: Docx, num: dict):
    """Label text and level element of a numbered paragraph, advancing the list counters; None if unnumbered."""
    num_id, ilvl = int(num.get("numId", 0)), int(num.get("ilvl") or 0)
    if num_id not in d.levels:
        return None
    counts = d.counters.setdefault(num_id, [])
    del counts[ilvl + 1:]
    counts += [0] * (ilvl + 1 - len(counts))
    counts[ilvl] += 1
    lvl = d.levels[num_id][ilvl]
    text = re.sub(r"%(\d)", lambda m: str(counts[int(m.group(1)) - 1]), val(lvl, "lvlText"))
    return text, lvl


def para_html(d: Docx, par, prev_style: str | None = None, next_style: str | None = None) -> str:
    """One paragraph; contextual spacing drops the space between neighbours of the same style."""
    ppr = par.find(W + "pPr")
    style_id = val(ppr, "pStyle") or "Normal"
    styled = d.layers(style_id, "pPr")
    label = number_label(d, merge([*styled, ppr]).get("numPr", {}))
    p = merge([*styled, label[1].find(W + "pPr") if label else None, ppr])
    rp = merge([d.default_rpr, *d.layers(style_id, "rPr")])
    size = int(rp.get("sz", 20)) / 2
    sp, ind = p.get("spacing", {}), p.get("ind", {})
    contextual = on(p, "contextualSpacing")
    before = 0 if contextual and prev_style == style_id else pt(sp.get("before", 0))
    after = 0 if contextual and next_style == style_id else pt(sp.get("after", 0))
    line = pt(sp["line"]) if sp.get("lineRule") == "atLeast" else SINGLE * size
    left = pt(ind.get("left", 0))
    first = -pt(ind["hanging"]) if "hanging" in ind else pt(ind.get("firstLine", 0))
    jc = {"both": "justify", "center": "center", "right": "right"}.get(p.get("jc"), "left")
    css = [f"padding:{before}pt {pt(ind.get('right', 0))}pt {after}pt {left}pt", f"text-indent:{first}pt",
           f"text-align:{jc}", f"line-height:{max(line, SINGLE * size)}pt", f"font-size:{size}pt"]
    if "keepNext" in p and next_style not in TEXT_STYLES:
        css.append("break-after:avoid")
    if "keepLines" in p:
        css.append("break-inside:avoid")
    if on(p, "suppressAutoHyphens"):
        css.append("hyphens:manual")
    prefix = ""
    if label:
        text, lvl = label
        start = left + first
        if val(lvl, "lvlJc") == "right":
            prefix = (f'<span style="display:inline-block;text-indent:0;width:{start}pt;margin-left:{-start}pt;'
                      f'text-align:right">{text}</span><span style="display:inline-block;width:{-first}pt"></span>')
        else:
            prefix = f'<span style="display:inline-block;text-indent:0;width:{-first}pt">{text}</span>'
        prefix = f'<span style="{run_css(rp)}">{prefix}</span>'
    return f'<p style="{";".join(css)}">{prefix}{runs_html(d, par, style_id) or "&nbsp;"}</p>'


def table_html(d: Docx, tbl) -> str:
    centre = val(tbl.find(W + "tblPr"), "jc") == "center"
    border_all = tbl.find(f"{W}tblPr/{W}tblBorders") is not None
    mar = tbl.find(f"{W}tblPr/{W}tblCellMar/{W}left")
    pad = pt(mar.get(W + "w")) if mar is not None else 5.4
    rows = []
    for tr in tbl.iter(W + "tr"):
        cells = []
        for tc in tr.findall(W + "tc"):
            width = pt(tc.find(f"{W}tcPr/{W}tcW").get(W + "w"))
            borders = tc.find(f"{W}tcPr/{W}tcBorders")
            css = [f"width:{width - 2 * pad}pt", f"padding:0 {pad}pt",
                   f"vertical-align:{val(tc.find(W + 'tcPr'), 'vAlign') or 'top'}"]
            if border_all:
                css.append("border:0.5pt solid #000")
            for b in (borders if borders is not None else []):
                css.append(f"border-{b.tag[len(W):]}:{int(b.get(W + 'sz')) / 8}pt solid #000")
            inner = "".join(para_html(d, p) for p in tc.findall(W + "p"))
            cells.append(f'<td style="{";".join(css)}">{inner}</td>')
        rows.append(f"<tr>{''.join(cells)}</tr>")
    margin = "margin:0 auto" if centre else "margin:0"
    return f'<table style="border-collapse:collapse;table-layout:fixed;{margin};break-inside:avoid">{"".join(rows)}</table>'


def to_html(d: Docx) -> str:
    sect = d.doc.find(f"{W}body/{W}sectPr")
    size, mar = sect.find(W + "pgSz"), sect.find(W + "pgMar")
    m = {k: pt(mar.get(W + k)) for k in ("top", "right", "bottom", "left", "header")}
    header = f"font-size:9pt;font-family:'Times New Roman',Times,serif;vertical-align:top;padding-top:{m['header']}pt"
    css = (f"@page {{ size:{pt(size.get(W + 'w'))}pt {pt(size.get(W + 'h'))}pt; "
           f"margin:{m['top']}pt {m['right']}pt {m['bottom']}pt {m['left']}pt; }}"
           f"@page :right {{ @top-right {{ content:counter(page); {header} }} }}"
           f"@page :left {{ @top-left {{ content:counter(page); {header} }} }}"
           "@page :first { @top-right { content:none } }"
           "body { margin:0; font-family:'Times New Roman',Times,serif; hyphens:auto; widows:2; orphans:2; }"
           "p { margin:0; } sub { font-size:70%; line-height:0; }")
    body = [el for el in d.doc.find(W + "body") if el.tag in (W + "p", W + "tbl")]
    styles = [val(el.find(W + "pPr"), "pStyle") or "Normal" if el.tag == W + "p" else None for el in body]
    out = []
    for i, el in enumerate(body):
        if el.tag == W + "tbl":
            out.append(table_html(d, el))
            continue
        neighbours = (styles[i - 1] if i else None, styles[i + 1] if i + 1 < len(styles) else None)
        out.append(para_html(d, el, *neighbours))
    return f'<!doctype html><html lang="en"><head><meta charset="utf-8"><style>{css}</style></head><body>{"".join(out)}</body></html>'


def to_pdf(docx: Path) -> Path:
    pdf = docx.with_suffix(".pdf")
    print(f"rendering {docx.name} to HTML")
    with tempfile.TemporaryDirectory() as tmp:
        html = Path(tmp) / f"{docx.stem}.html"
        html.write_text(to_html(Docx(docx)))
        print(f"printing {pdf} with headless Chrome")
        chrome(["--no-pdf-header-footer", f"--print-to-pdf={pdf}", html.as_uri()], pdf, b"%%EOF")
    print(f"wrote {pdf}: {pages(pdf)} pages (approximate; confirm in Word)")
    return pdf


if __name__ == "__main__":
    to_pdf(Path(sys.argv[1]))
