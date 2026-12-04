"""Submission build: draft.rendered.md -> submission/submission.docx in the Springer LNCS Word template.

python-docx, pandoc and LibreOffice are not available, so the WordprocessingML is written directly.
textutil's .doc -> .docx conversion keeps neither styles, tables nor the page setup, so the styles,
numbering lists, page geometry and document options below are transcribed from the binary
stylesheet, list tables, section and document properties of template/template.doc (Word 97 STSH,
PlfLst, SEPX, DOP); style names, inheritance and values (twips, half-points) are the template's.

Usage: python build_docx.py [--pdf]
--pdf also writes submission.pdf for checking (docx_preview.py: the docx rendered as HTML and printed by
headless Chrome on the template's page). That is an approximation; only Word gives the final page count.
"""
import argparse
import re
import struct
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

from build_preview import PAPER, table_md
from docx_preview import to_pdf

OUT = PAPER / "submission"
TEMPLATE = PAPER.parents[1] / "template" / "template.doc"
AUTHORS = "Anonymous Authors"
ADDRESS = "Affiliation withheld for double-blind review"

# Template section: A4, margins left/right 2494, top/bottom 2948, header 2381, footer 2324 twips.
PAGE_W, PAGE_H, MARGIN_X, MARGIN_Y = 11906, 16838, 2494, 2948
TEXT_W = PAGE_W - 2 * MARGIN_X
FIG_MAX_MM = 122
EMU_PER_MM = 36000
CELL_MARGIN = 70
TABLE_PT = (9, 8)

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
NS = (f'xmlns:w="{W_NS}" xmlns:r="{R_NS}" '
      'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
      'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
      'xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"')
XML = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'

# (id, name, type, basedOn, next, pPr, rPr) as in the template's stylesheet.
STYLES = [
    ("Normal", "Normal", "paragraph", None, None,
     '<w:widowControl/><w:spacing w:line="240" w:lineRule="atLeast"/><w:ind w:firstLine="227"/><w:jc w:val="both"/>', ""),
    ("papertitle", "papertitle", "paragraph", "Normal", "author",
     '<w:keepNext/><w:keepLines/><w:suppressAutoHyphens/><w:spacing w:after="480" w:line="360" w:lineRule="atLeast"/>'
     '<w:ind w:firstLine="0"/><w:jc w:val="center"/>', '<w:b/><w:sz w:val="28"/>'),
    ("author", "author", "paragraph", "Normal", "address",
     '<w:spacing w:after="200" w:line="220" w:lineRule="atLeast"/><w:ind w:firstLine="0"/><w:jc w:val="center"/>', ""),
    ("address", "address", "paragraph", "Normal", "address",
     '<w:spacing w:after="200" w:line="220" w:lineRule="atLeast"/><w:contextualSpacing/><w:ind w:firstLine="0"/>'
     '<w:jc w:val="center"/>', '<w:sz w:val="18"/>'),
    ("abstract", "abstract", "paragraph", "Normal", "abstract",
     '<w:spacing w:before="600" w:after="360" w:line="220" w:lineRule="atLeast"/><w:contextualSpacing/>'
     '<w:ind w:left="567" w:right="567"/>', '<w:sz w:val="18"/>'),
    ("keywords", "keywords", "paragraph", "abstract", "heading1",
     '<w:spacing w:before="220"/><w:contextualSpacing w:val="0"/><w:ind w:firstLine="0"/><w:jc w:val="left"/>', ""),
    ("heading1", "heading1", "paragraph", "Normal", "p1a",
     '<w:keepNext/><w:keepLines/><w:numPr><w:numId w:val="1"/></w:numPr><w:suppressAutoHyphens/>'
     '<w:spacing w:before="360" w:after="240" w:line="300" w:lineRule="atLeast"/><w:jc w:val="left"/>'
     '<w:outlineLvl w:val="0"/>', '<w:b/><w:sz w:val="24"/>'),
    ("heading2", "heading2", "paragraph", "Normal", "p1a",
     '<w:keepNext/><w:keepLines/><w:numPr><w:ilvl w:val="1"/><w:numId w:val="1"/></w:numPr><w:suppressAutoHyphens/>'
     '<w:spacing w:before="360" w:after="160"/><w:jc w:val="left"/><w:outlineLvl w:val="1"/>', '<w:b/>'),
    ("Heading3", "heading 3", "paragraph", "Normal", "Normal",
     '<w:spacing w:before="360"/><w:ind w:firstLine="0"/><w:outlineLvl w:val="2"/>', ""),
    ("heading3c", "heading3", "character", None, None, "", "<w:b/>"),
    ("p1a", "p1a", "paragraph", "Normal", "Normal", '<w:ind w:firstLine="0"/>', ""),
    ("numitem", "numitem", "paragraph", "Normal", "numitem",
     '<w:numPr><w:numId w:val="3"/></w:numPr><w:spacing w:before="160" w:after="160"/><w:contextualSpacing/>', ""),
    ("image", "image", "paragraph", "Normal", "Normal",
     '<w:spacing w:before="240" w:after="120"/><w:ind w:firstLine="0"/><w:jc w:val="center"/>', ""),
    ("figurecaption", "figurecaption", "paragraph", "Normal", "Normal",
     '<w:keepLines/><w:spacing w:before="120" w:after="240" w:line="220" w:lineRule="atLeast"/><w:ind w:firstLine="0"/>'
     '<w:jc w:val="center"/>', '<w:sz w:val="18"/>'),
    ("tablecaption", "tablecaption", "paragraph", "Normal", "Normal",
     '<w:keepNext/><w:keepLines/><w:spacing w:before="240" w:after="120" w:line="220" w:lineRule="atLeast"/>'
     '<w:ind w:firstLine="0"/><w:jc w:val="center"/>', '<w:sz w:val="18"/>'),
    ("referenceitem", "referenceitem", "paragraph", "Normal", "referenceitem",
     '<w:numPr><w:numId w:val="2"/></w:numPr><w:spacing w:line="220" w:lineRule="atLeast"/>', '<w:sz w:val="18"/>'),
    ("Header", "header", "paragraph", "Normal", "Header",
     '<w:tabs><w:tab w:val="center" w:pos="4536"/><w:tab w:val="right" w:pos="9072"/></w:tabs><w:ind w:firstLine="0"/>',
     '<w:sz w:val="18"/>'),
]

# Template lists: headings (lfo 7) "1", "1.1" with a 567-twip hanging indent; references (lfo 9) and
# numitem (lfo 6) "1." right-aligned, decimal.
LISTS = {
    1: [("%1", "left", 567, 567), ("%1.%2", "left", 567, 567)],
    2: [("%1.", "right", 341, 114)],
    3: [("%1.", "right", 227, 57)],
}


def run(text: str, rpr: str = "", style: str = "") -> str:
    props = (f'<w:rStyle w:val="{style}"/>' if style else "") + rpr
    parts = text.split("\t")
    body = "<w:tab/>".join(f'<w:t xml:space="preserve">{escape(p)}</w:t>' for p in parts)
    return f"<w:r>{f'<w:rPr>{props}</w:rPr>' if props else ''}{body}</w:r>"


def inline(text: str, rpr: str = "", lead_style: str = "") -> str:
    """Markdown **bold** / *italic* and x_y subscripts as runs; the leading bold run takes `lead_style`."""
    out = []
    for i, tok in enumerate(re.split(r"(\*\*.+?\*\*|\*[^*\s][^*]*?\*)", text)):
        if not tok:
            continue
        if tok.startswith("**"):
            out.append(run(tok[2:-2], rpr, lead_style) if i == 1 and lead_style else run(tok[2:-2], "<w:b/>" + rpr))
        elif tok.startswith("*"):
            out.append(subscripts(tok[1:-1], "<w:i/>" + rpr))
        else:
            out.append(subscripts(tok, rpr))
    return "".join(out)


SPLIT_NAMES = {"val_a", "val_b"}


def subscripts(text: str, rpr: str) -> str:
    """Math tokens such as λ_k or m_min get a subscript; the split names val_a and val_b stay literal."""
    out, pos = [], 0
    for m in re.finditer(r"(?<![\w/])([A-Za-zλΣ]\w{0,3}?)_([A-Za-z0-9]+)", text):
        if m.group(0) in SPLIT_NAMES:
            continue
        out.append(run(text[pos:m.start(2) - 1], rpr))
        out.append(run(m.group(2), rpr + '<w:vertAlign w:val="subscript"/>'))
        pos = m.end()
    out.append(run(text[pos:], rpr))
    return "".join(r for r in out if "<w:t xml:space=\"preserve\"></w:t>" not in r)


def para(style: str, content: str, ppr: str = "") -> str:
    return f'<w:p><w:pPr><w:pStyle w:val="{style}"/>{ppr}</w:pPr>{content}</w:p>'


# Approximate Times widths in em, enough to size table columns and to tell short from long captions.
def text_width_pt(text: str, pt: float) -> float:
    def em(c: str) -> float:
        if c in " .,:;'|":
            return 0.25
        if c in "()[]-–":
            return 0.36
        if c in "%MW":
            return 0.9
        if c.isupper():
            return 0.68
        if c in "ijlrt":
            return 0.3
        if c in "fs":
            return 0.38
        if c in "mw":
            return 0.75
        return 0.5
    return sum(em(c) for c in text) * pt


def caption(style: str, text: str) -> str:
    """Bold label ("Table 1." / "Fig. 1."), centred when short and justified when long, as the template asks."""
    label, rest = re.match(r"\*\*(.+?)\*\*\s*(.*)", text, re.S).groups()
    short = text_width_pt(f"{label} {rest}", 9) < TEXT_W / 20
    jc = "" if short else '<w:jc w:val="both"/>'
    return para(style, run(label, "<w:b/>") + run(" ") + inline(rest), jc)


def split_sd(cell: str) -> tuple[str, str]:
    mean, _, sd = cell.partition("±")
    return mean, f"±{sd}" if sd else ""


def table_layout(rows: list[list[str]]) -> tuple[int, list[int]]:
    """Font size and column widths (twips): every data cell on one line (std on a second line), headers and
    the first column wrap at words; the largest template-like size that fits the text width is used.
    Spare width goes to the first column, so that row labels stay on one line if they can."""
    pad = 2 * CELL_MARGIN
    for pt in TABLE_PT:
        widths = []
        for j in range(len(rows[0])):
            words = [w for r in rows for w in (r[j].split() if r is rows[0] or j == 0 else split_sd(r[j]))]
            widths.append(round(max(text_width_pt(w, pt) for w in words if w) * 20) + pad)
        if sum(widths) <= TEXT_W:
            labels = round(max(text_width_pt(r[0], pt) for r in rows[1:]) * 20) + pad
            widths[0] = max(widths[0], min(labels, TEXT_W - sum(widths[1:])))
            return pt, widths
    raise ValueError(f"table wider than the text block at {TABLE_PT[-1]} pt: {rows[0]}")


def table(name: str) -> str:
    rows = [[c.strip() for c in line.strip("|").split("|")] for line in table_md(name).splitlines()]
    rows = [rows[0]] + rows[2:]
    pt, widths = table_layout(rows)
    print(f"  table {name}: {len(rows) - 1} rows, {pt} pt, {sum(widths) / 56.7:.0f} mm wide")
    size = f'<w:sz w:val="{2 * pt}"/>'
    sd_size = f'<w:sz w:val="{2 * pt - 3}"/>'
    rule = '<w:{0} w:val="single" w:sz="{1}" w:space="0" w:color="000000"/>'
    out = []
    for i, row in enumerate(rows):
        header, last = i == 0, i == len(rows) - 1
        borders = (rule.format("top", 8) + rule.format("bottom", 4)) if header else (rule.format("bottom", 8) if last else "")
        cells = []
        for w, text in zip(widths, row):
            mean, sd = (text, "") if header else split_sd(text)
            content = run(mean, size) + (f"<w:r><w:br/></w:r>{run(sd, sd_size)}" if sd else "")
            keep = "" if last else "<w:keepNext/>"
            cells.append(f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/><w:tcBorders>{borders}</w:tcBorders>'
                         f'<w:vAlign w:val="{"bottom" if header else "top"}"/></w:tcPr>'
                         f'<w:p><w:pPr><w:pStyle w:val="p1a"/>{keep}<w:spacing w:line="240" w:lineRule="auto"/>'
                         f'<w:jc w:val="left"/></w:pPr>{content}</w:p></w:tc>')
        trpr = "<w:cantSplit/>" + ("<w:tblHeader/>" if header else "")
        out.append(f"<w:tr><w:trPr>{trpr}</w:trPr>{''.join(cells)}</w:tr>")
    grid = "".join(f'<w:gridCol w:w="{w}"/>' for w in widths)
    return (f'<w:tbl><w:tblPr><w:tblW w:w="{sum(widths)}" w:type="dxa"/><w:jc w:val="center"/>'
            f'<w:tblLayout w:type="fixed"/><w:tblCellMar><w:left w:w="{CELL_MARGIN}" w:type="dxa"/>'
            f'<w:right w:w="{CELL_MARGIN}" w:type="dxa"/></w:tblCellMar></w:tblPr><w:tblGrid>{grid}</w:tblGrid>'
            + "".join(out) + "</w:tbl>")


def png_size(path: Path) -> tuple[int, int]:
    data = path.read_bytes()[:24]
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"{path} is not a PNG")
    return struct.unpack(">II", data[16:24])


def figure(rid: str, n: int, path: Path) -> str:
    w_px, h_px = png_size(path)
    cx = FIG_MAX_MM * EMU_PER_MM
    cy = round(cx * h_px / w_px)
    print(f"  figure {n}: {path.name}, {FIG_MAX_MM} x {cy / EMU_PER_MM:.1f} mm")
    pic = (f'<pic:pic><pic:nvPicPr><pic:cNvPr id="{n}" name="{path.name}"/><pic:cNvPicPr/></pic:nvPicPr>'
           f'<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
           f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
           '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic>')
    drawing = (f'<w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{cx}" cy="{cy}"/>'
               f'<wp:docPr id="{n}" name="Figure {n}"/><a:graphic><a:graphicData '
               f'uri="http://schemas.openxmlformats.org/drawingml/2006/picture">{pic}</a:graphicData></a:graphic>'
               '</wp:inline></w:drawing>')
    # keepNext holds the figure on the page of its caption below it.
    return para("image", f"<w:r>{drawing}</w:r>", "<w:keepNext/>")


def blocks(text: str) -> list[str]:
    text = re.sub(r"<!--(.*?)-->", lambda m: "\n\n@@" + m.group(1).strip() + "\n\n", text, flags=re.S)
    return [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]


def check_heading(numbers: list[int], level: int, label: str) -> None:
    """Word numbers the headings; the number written in the draft must be the one Word will show."""
    del numbers[level + 1:]
    numbers += [0] * (level + 1 - len(numbers))
    numbers[level] += 1
    if ".".join(map(str, numbers)) != label:
        raise ValueError(f"heading {label} would be numbered {'.'.join(map(str, numbers))} by Word")


def body(text: str, images: list[Path]) -> str:
    out, numbers, after_break, pending, in_refs = [], [], True, None, False
    for block in blocks(text):
        if block.startswith("@@"):
            m = re.match(r"@@(TABLE|FIGURE) \d+: paper/(?:tables|figures)/(\w+)\.(?:md|png)", block)
            if not m:
                raise ValueError(f"unknown marker: {block}")
            pending = m.groups()
            continue
        if pending and pending[0] == "TABLE":
            out += [caption("tablecaption", block), table(pending[1])]
            pending, after_break = None, True
            continue
        if pending:
            images.append(PAPER / "figures" / f"{pending[1]}.png")
            out += [figure(f"rIdImg{len(images)}", len(images), images[-1]), caption("figurecaption", block)]
            pending, after_break = None, True
            continue
        if block.startswith("# "):
            out += [para("papertitle", inline(block[2:])), para("author", run(AUTHORS)), para("address", run(ADDRESS))]
        elif block.startswith("**Abstract.**"):
            # The template's sample abstract has no first-line indent, which its style inherits from Normal.
            out.append(para("abstract", inline(block), '<w:ind w:firstLine="0"/>'))
        elif block.startswith("**Keywords:**"):
            out.append(para("keywords", inline(block.replace(" · ", ", "))))
        elif block.startswith("#"):
            hashes, title = block.split(" ", 1)
            label, _, name = title.partition(" ")
            if title == "References":
                out.append(para("heading1", run(title), '<w:numPr><w:numId w:val="0"/></w:numPr>'))
                in_refs = True
            else:
                check_heading(numbers, len(hashes) - 2, label)
                out.append(para("heading1" if hashes == "##" else "heading2", run(name)))
            after_break = True
            continue
        elif re.match(r"\d+\. ", block):
            style = "referenceitem" if in_refs else "numitem"
            out += [para(style, inline(re.sub(r"^\d+\. ", "", line))) for line in block.splitlines()]
        elif re.match(r"\*\*[^*]+\.\*\*", block):
            out.append(para("Heading3", inline(block, lead_style="heading3c")))
        else:
            out.append(para("p1a" if after_break else "Normal", inline(block)))
        after_break = False
    if pending:
        raise ValueError(f"marker without caption: {pending}")
    return "".join(out)


def authors_background() -> str:
    """The template's organiser form after the references, kept with empty rows for the double-blind review."""
    widths, cols = [1474, 1249, 2205, 2098], ["Your Name", "Title*", "Research Field", "Personal website"]
    rpr = '<w:sz w:val="22"/>'
    border = "".join(f'<w:{s} w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
                     for s in ("top", "left", "bottom", "right", "insideH", "insideV"))

    def row(texts: list[str]) -> str:
        return "<w:tr>" + "".join(f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/></w:tcPr>'
                                  f'{para("p1a", run(t, rpr) if t else "")}</w:tc>'
                                  for w, t in zip(widths, texts)) + "</w:tr>"

    grid = "".join(f'<w:gridCol w:w="{w}"/>' for w in widths)
    note = '<w:color w:val="FF0000"/><w:sz w:val="22"/>'
    return (para("p1a", run("Authors’ background", '<w:b/><w:sz w:val="24"/>'),
                  '<w:keepNext/><w:spacing w:before="360" w:after="120"/>')
            + f'<w:tbl><w:tblPr><w:tblW w:w="{sum(widths)}" w:type="dxa"/><w:tblBorders>{border}</w:tblBorders>'
              f'<w:tblLayout w:type="fixed"/></w:tblPr><w:tblGrid>{grid}</w:tblGrid>'
            + row(cols) + "".join(row([""] * 4) for _ in range(4)) + "</w:tbl>"
            + para("p1a", run("*The authors’ background form helps organizers understand your paper better, "
                              "but the form itself will not be published.", note))
            + para("p1a", run("*Title can be chosen from: master student, Ph.D candidate, assistant professor, "
                              "lecture, senior lecture, associate professor, full professor", note)))


def page_field(jc: str) -> str:
    field = ('<w:r><w:fldChar w:fldCharType="begin"/></w:r><w:r><w:instrText xml:space="preserve"> PAGE </w:instrText>'
             '</w:r><w:r><w:fldChar w:fldCharType="separate"/></w:r><w:r><w:t>1</w:t></w:r>'
             '<w:r><w:fldChar w:fldCharType="end"/></w:r>')
    align = f'<w:jc w:val="{jc}"/>'
    return f'<w:hdr {NS}>{para("Header", field, align)}</w:hdr>'


def styles_xml() -> str:
    out = []
    for sid, name, kind, based, nxt, ppr, rpr in STYLES:
        default = ' w:default="1"' if sid == "Normal" else ""
        out.append(f'<w:style w:type="{kind}" w:styleId="{sid}"{default}><w:name w:val="{name}"/>'
                   + (f'<w:basedOn w:val="{based}"/>' if based else "") + (f'<w:next w:val="{nxt}"/>' if nxt else "")
                   + '<w:qFormat/>' + (f"<w:pPr>{ppr}</w:pPr>" if ppr else "") + (f"<w:rPr>{rpr}</w:rPr>" if rpr else "")
                   + "</w:style>")
    defaults = ('<w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" '
                'w:eastAsia="Times New Roman" w:cs="Times New Roman"/><w:sz w:val="20"/><w:szCs w:val="20"/>'
                '<w:lang w:val="en-US" w:eastAsia="en-US" w:bidi="ar-SA"/></w:rPr></w:rPrDefault>'
                '<w:pPrDefault><w:pPr/></w:pPrDefault></w:docDefaults>')
    return f'{XML}<w:styles xmlns:w="{W_NS}">{defaults}{"".join(out)}</w:styles>'


def numbering_xml() -> str:
    abstract, nums = [], []
    for num_id, levels in LISTS.items():
        lvls = "".join(f'<w:lvl w:ilvl="{i}"><w:start w:val="1"/><w:numFmt w:val="decimal"/><w:suff w:val="tab"/>'
                       f'<w:lvlText w:val="{text}"/><w:lvlJc w:val="{jc}"/><w:pPr>'
                       f'<w:ind w:left="{left}" w:hanging="{hanging}"/></w:pPr></w:lvl>'
                       for i, (text, jc, left, hanging) in enumerate(levels))
        abstract.append(f'<w:abstractNum w:abstractNumId="{num_id}"><w:multiLevelType w:val="multilevel"/>{lvls}'
                        "</w:abstractNum>")
        nums.append(f'<w:num w:numId="{num_id}"><w:abstractNumId w:val="{num_id}"/></w:num>')
    return f'{XML}<w:numbering xmlns:w="{W_NS}">{"".join(abstract)}{"".join(nums)}</w:numbering>'


# Template DOP: facing pages, automatic hyphenation without capitals, default tab 227 twips.
SETTINGS = (f'{XML}<w:settings xmlns:w="{W_NS}"><w:defaultTabStop w:val="227"/><w:autoHyphenation/>'
            '<w:doNotHyphenateCaps/><w:evenAndOddHeaders/><w:characterSpacingControl w:val="doNotCompress"/>'
            '<w:compat><w:compatSetting w:name="compatibilityMode" w:uri="http://schemas.microsoft.com/office/word" '
            'w:val="15"/></w:compat></w:settings>')

# Neutral metadata: no creator, editor, company or dates (the template's carry its authors' names).
CORE = (f'{XML}<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
        'xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" '
        'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"><dc:title></dc:title><dc:subject></dc:subject>'
        '<dc:creator></dc:creator><cp:keywords></cp:keywords><dc:description></dc:description>'
        '<cp:lastModifiedBy></cp:lastModifiedBy></cp:coreProperties>')
APP = (f'{XML}<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties">'
       "<Company></Company><Manager></Manager></Properties>")


def package(document: str, images: list[Path]) -> dict[str, str | bytes]:
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    doc_rels = [("rIdStyles", "styles", "styles.xml"), ("rIdNumbering", "numbering", "numbering.xml"),
                ("rIdSettings", "settings", "settings.xml"), ("rIdHdrOdd", "header", "header1.xml"),
                ("rIdHdrEven", "header", "header2.xml")]
    doc_rels += [(f"rIdImg{i}", "image", f"media/image{i}.png") for i in range(1, len(images) + 1)]
    ct = "application/vnd.openxmlformats-officedocument.wordprocessingml"
    overrides = {"/word/document.xml": f"{ct}.document.main+xml", "/word/styles.xml": f"{ct}.styles+xml",
                 "/word/numbering.xml": f"{ct}.numbering+xml", "/word/settings.xml": f"{ct}.settings+xml",
                 "/word/header1.xml": f"{ct}.header+xml", "/word/header2.xml": f"{ct}.header+xml",
                 "/docProps/core.xml": "application/vnd.openxmlformats-package.core-properties+xml",
                 "/docProps/app.xml": "application/vnd.openxmlformats-officedocument.extended-properties+xml"}
    types = (f'{XML}<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
             '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
             '<Default Extension="xml" ContentType="application/xml"/><Default Extension="png" ContentType="image/png"/>'
             + "".join(f'<Override PartName="{p}" ContentType="{c}"/>' for p, c in overrides.items()) + "</Types>")
    root_rels = (f'{XML}<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                 f'<Relationship Id="rId1" Type="{rel}/officeDocument" Target="word/document.xml"/>'
                 '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/'
                 'core-properties" Target="docProps/core.xml"/>'
                 f'<Relationship Id="rId3" Type="{rel}/extended-properties" Target="docProps/app.xml"/></Relationships>')
    word_rels = (f'{XML}<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                 + "".join(f'<Relationship Id="{i}" Type="{rel}/{t}" Target="{target}"/>' for i, t, target in doc_rels)
                 + "</Relationships>")
    parts = {"[Content_Types].xml": types, "_rels/.rels": root_rels, "word/_rels/document.xml.rels": word_rels,
             "word/document.xml": document, "word/styles.xml": styles_xml(), "word/numbering.xml": numbering_xml(),
             "word/settings.xml": SETTINGS, "word/header1.xml": page_field("right"),
             "word/header2.xml": page_field("left"), "docProps/core.xml": CORE, "docProps/app.xml": APP}
    parts.update({f"word/media/image{i}.png": p.read_bytes() for i, p in enumerate(images, 1)})
    return parts


def build(source: Path, out: Path) -> Path:
    print(f"reading {source}")
    text = source.read_text()
    images: list[Path] = []
    content = body(text, images) + authors_background()
    sect = (f'<w:sectPr><w:headerReference w:type="default" r:id="rIdHdrOdd"/>'
            f'<w:headerReference w:type="even" r:id="rIdHdrEven"/><w:pgSz w:w="{PAGE_W}" w:h="{PAGE_H}"/>'
            f'<w:pgMar w:top="{MARGIN_Y}" w:right="{MARGIN_X}" w:bottom="{MARGIN_Y}" w:left="{MARGIN_X}" '
            'w:header="2381" w:footer="2324" w:gutter="0"/><w:titlePg/></w:sectPr>')
    document = f"{XML}<w:document {NS}><w:body>{content}{sect}</w:body></w:document>"
    if "<!--" in document or "PENDING" in document:
        raise ValueError("HTML comment or PENDING left in the document")
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in package(document, images).items():
            z.writestr(zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0)), data, zipfile.ZIP_DEFLATED)
    print(f"wrote {out}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", action="store_true", help="also write an approximate PDF for checking")
    docx = build(PAPER / "draft.rendered.md", OUT / "submission.docx")
    if ap.parse_args().pdf:
        to_pdf(docx)
