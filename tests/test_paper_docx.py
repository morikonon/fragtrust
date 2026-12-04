"""The Word submission build (paper/src/build_docx.py) and its HTML preview (paper/src/docx_preview.py)."""

import re
import struct
import sys
import zipfile
import zlib
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

pytest.importorskip("markdown")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "paper" / "src"))
import build_docx  # noqa: E402
import build_preview  # noqa: E402
import docx_preview  # noqa: E402

DRAFT = """# A Title

**Abstract.** We study λ_k on val_a.

**Keywords:** One · Two

## 1 Introduction

First paragraph.

1. A contribution.
2. Another one.

## 2 Methods

### 2.1 Models

**Run-in.** Text with *emphasis*.

<!-- TABLE 1: paper/tables/t.md -->
**Table 1.** A caption.

<!-- FIGURE 1: paper/figures/f.png (.svg) -->
**Fig. 1.** A figure caption.

## References

1. Author, A.: Title. Journal (2020)
2. Author, B.: Title. Journal (2021)
"""


def png(width: int, height: int) -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    raw = b"".join(b"\x00" + b"\xff" * width for _ in range(height))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


@pytest.fixture
def paper(tmp_path, monkeypatch):
    (tmp_path / "tables").mkdir()
    (tmp_path / "figures").mkdir()
    (tmp_path / "tables" / "t.md").write_text("| Model | Acc. (%) |\n|---|---|\n| CNN-M | 78.72±0.11 |\n")
    (tmp_path / "figures" / "f.png").write_bytes(png(20, 10))
    (tmp_path / "draft.rendered.md").write_text(DRAFT)
    monkeypatch.setattr(build_docx, "PAPER", tmp_path)
    monkeypatch.setattr(build_preview, "PAPER", tmp_path)
    return tmp_path


def parts(docx: Path) -> dict[str, str]:
    with zipfile.ZipFile(docx) as z:
        return {n: z.read(n).decode() for n in z.namelist() if n.endswith((".xml", ".rels"))}


def test_build_writes_template_styles_and_anonymous_metadata(paper):
    docx = build_docx.build(paper / "draft.rendered.md", paper / "out" / "submission.docx")
    xml = parts(docx)
    for text in xml.values():
        ET.fromstring(text)
    doc = xml["word/document.xml"]
    assert "<!--" not in doc and "TABLE 1" not in doc
    styles = set(re.findall(r'<w:pStyle w:val="(\w+)"/>', doc))
    for style in ("papertitle", "author", "abstract", "keywords", "heading1", "heading2", "p1a", "Heading3",
                  "numitem", "tablecaption", "image", "figurecaption", "referenceitem"):
        assert style in styles
    assert doc.index("Table 1.") < doc.index("<w:tbl>") < doc.index("<w:drawing>") < doc.index("Fig. 1.")
    assert ">Introduction<" in doc and ">1 Introduction<" not in doc
    assert '<w:vertAlign w:val="subscript"/></w:rPr><w:t xml:space="preserve">k</w:t>' in doc
    assert "val_a" in doc and "One, Two" in doc
    assert "<w:br/>" in doc and ">±0.11<" in doc
    core = ET.fromstring(xml["docProps/core.xml"])
    assert all(not (el.text or "").strip() for el in core)
    assert "Company></Company" in xml["docProps/app.xml"]


def test_heading_number_must_match_word_numbering(paper):
    (paper / "draft.rendered.md").write_text(DRAFT.replace("## 2 Methods", "## 3 Methods"))
    with pytest.raises(ValueError, match="heading 3 would be numbered 2"):
        build_docx.build(paper / "draft.rendered.md", paper / "out" / "submission.docx")


def test_preview_numbers_headings_and_references(paper):
    docx = build_docx.build(paper / "draft.rendered.md", paper / "out" / "submission.docx")
    html = docx_preview.to_html(docx_preview.Docx(docx))
    for label in (">1<", ">2<", ">2.1<", ">1.<", ">2.<"):
        assert label in html
    assert "data:image/png;base64," in html and "<table" in html


def test_table_layout_fits_text_width():
    rows = [["Model", "Method", "Viol. 95% [CI]"], ["ByteResNet (pretrained)", "LTT", "1.0 [0.5, 1.8]"]]
    size, widths = build_docx.table_layout(rows)
    assert size == build_docx.TABLE_PT[0] and sum(widths) <= build_docx.TEXT_W
    with pytest.raises(ValueError, match="wider than the text block"):
        build_docx.table_layout([["w" * 400], ["y"]])
