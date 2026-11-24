"""Extract plain text from .docx/.doc verdict documents in ml/data/raw/.

Usage:
    python extract_docx.py

Writes one .txt file per verdict into ml/data/extracted/.
"""

import subprocess
from pathlib import Path

from docx import Document
from docx.document import Document as _DocumentObj
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "extracted"


def _iter_block_items(parent):
    """Yield paragraphs and tables in true document order.

    doc.paragraphs alone skips anything inside a table — and several real
    verdicts here put the case number, court name and date in a one-column
    letterhead table rather than a plain paragraph, so that number never
    made it into the extracted text at all (confirmed on one example: the
    only case number in the plain-paragraph text was the prosecutor's KT
    reference, never the court's own number from the table)."""
    parent_elm = parent.element.body if isinstance(parent, _DocumentObj) else parent._tc
    for child in parent_elm.iterchildren():
        if child.tag == qn("w:p"):
            yield Paragraph(child, parent)
        elif child.tag == qn("w:tbl"):
            yield Table(child, parent)


def _table_text(table: Table) -> str:
    lines = []
    for row in table.rows:
        # A merged cell repeats the same text across every column it
        # spans — collapse consecutive duplicates so it isn't repeated.
        cells = [c.text.strip() for c in row.cells]
        deduped = [c for i, c in enumerate(cells) if c and (i == 0 or c != cells[i - 1])]
        if deduped:
            lines.append(" ".join(deduped))
    return "\n".join(lines)


def extract_text(path: Path) -> str:
    doc = Document(path)
    parts = []
    for block in _iter_block_items(doc):
        if isinstance(block, Paragraph):
            parts.append(block.text)
        else:
            parts.append(_table_text(block))
    return "\n".join(parts)


def extract_legacy_doc(path: Path, out_path: Path) -> None:
    # python-docx can't open the old binary .doc format at all. macOS ships
    # `textutil`, which can convert it directly — no extra dependency needed.
    # (This step is macOS-only.)
    subprocess.run(
        ["textutil", "-convert", "txt", str(path), "-output", str(out_path)],
        check=True,
    )


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    failed = []

    for docx_path in sorted(RAW_DIR.glob("*.docx")):
        try:
            text = extract_text(docx_path)
            out_path = OUT_DIR / (docx_path.stem + ".txt")
            out_path.write_text(text, encoding="utf-8")
            print(f"{docx_path.name} -> {out_path.name} ({len(text)} chars)")
        except Exception as e:
            print(f"FAILED: {docx_path.name} ({e})")
            failed.append(docx_path.name)

    for doc_path in sorted(RAW_DIR.glob("*.doc")):
        try:
            out_path = OUT_DIR / (doc_path.stem + ".txt")
            extract_legacy_doc(doc_path, out_path)
            print(f"{doc_path.name} -> {out_path.name} ({out_path.stat().st_size} bytes)")
        except Exception as e:
            print(f"FAILED: {doc_path.name} ({e})")
            failed.append(doc_path.name)

    if failed:
        print(f"\n{len(failed)} file(s) failed to extract:")
        for name in failed:
            print(f"  - {name}")


if __name__ == "__main__":
    main()
