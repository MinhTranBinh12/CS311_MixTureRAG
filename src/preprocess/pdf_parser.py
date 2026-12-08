import html
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


TICKER_RE = re.compile(r"\b([A-Z]{3})\b")
YEAR_RE = re.compile(r"\b(20\d{2})\b")
QUARTER_RE = re.compile(r"\b(Q[1-4]|Quý\s*[1-4]|6T|6\s*tháng)\b", re.IGNORECASE)


def _rows_to_html_table(rows: List[List[Optional[str]]]) -> str:
    """Convert a 2D table matrix extracted by pdfplumber into an HTML <table> preserving structure."""
    clean_rows = [
        [(cell or "").replace("\n", " ").strip() for cell in row]
        for row in rows
        if row and any((cell or "").strip() for cell in row)
    ]
    if not clean_rows:
        return ""

    num_cols = max(len(r) for r in clean_rows)
    html_lines = ["<table>"]
    for r_idx, row in enumerate(clean_rows):
        padded = row + [""] * (num_cols - len(row))
        tag = "th" if r_idx == 0 else "td"
        cells_html = "".join(f"<{tag}>{html.escape(val)}</{tag}>" for val in padded)
        html_lines.append(f"  <tr>{cells_html}</tr>")
    html_lines.append("</table>")
    return "\n".join(html_lines)


def infer_metadata(filename: str, sample_text: str = "") -> Dict[str, str]:
    """Extract FinTech metadata (ticker, year, quarter, source_file) from filename and header text."""
    stem = Path(filename).stem
    combined = f"{stem} {sample_text[:800]}"

    # Common VN30 / stock tickers appear as 3 uppercase letters (ignore common acronyms)
    ignored = {"PDF", "BCT", "CTC", "VND", "USD", "BTT", "BCT", "QTR", "HNH", "HCM", "CNTT", "LNT", "KQK", "LCD"}
    ticker = ""
    for match in TICKER_RE.findall(stem.upper()):
        if match not in ignored:
            ticker = match
            break
    if not ticker:
        for match in TICKER_RE.findall(sample_text[:500]):
            if match not in ignored:
                ticker = match
                break

    year_match = YEAR_RE.search(combined)
    quarter_match = QUARTER_RE.search(combined)
    return {
        "ticker": ticker,
        "year": year_match.group(1) if year_match else "",
        "quarter": quarter_match.group(1).upper() if quarter_match else "",
        "source_file": Path(filename).name,
    }


def parse_pdf_to_document(
    pdf_path: str,
    uid: Optional[str] = None,
    ticker: Optional[str] = None,
    year: Optional[str] = None,
    company: Optional[str] = None,
    max_pages: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Bước 0 (Blueprint): Parse a Vietnamese/English financial PDF report using pdfplumber
    into the DocLibRAG document schema: {"uid", "paragraphs", "tables", "metadata"}.
    """
    import pdfplumber

    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy file PDF: {pdf_path}")

    paragraphs: List[str] = []
    tables_html: List[str] = []
    full_header_sample = ""

    with pdfplumber.open(str(path)) as pdf:
        pages = pdf.pages[:max_pages] if max_pages else pdf.pages
        for page_idx, page in enumerate(pages, start=1):
            found_tables = page.find_tables()
            table_bboxes: List[Tuple[float, float, float, float]] = [t.bbox for t in found_tables]

            for t in found_tables:
                raw_rows = t.extract()
                tbl_html = _rows_to_html_table(raw_rows)
                if tbl_html:
                    tables_html.append(tbl_html)

            # Extract text outside table bounding boxes to avoid duplicating table numbers in paragraphs
            filtered_page = page
            if table_bboxes:
                def _not_inside_table(obj, bboxes=table_bboxes):
                    if "x0" not in obj or "top" not in obj:
                        return True
                    cx = (obj["x0"] + obj["x1"]) / 2.0
                    cy = (obj["top"] + obj["bottom"]) / 2.0
                    for x0, top, x1, bottom in bboxes:
                        if x0 <= cx <= x1 and top <= cy <= bottom:
                            return False
                    return True
                filtered_page = page.filter(_not_inside_table)

            page_text = (filtered_page.extract_text() or "").strip()
            if page_idx <= 2:
                full_header_sample += " " + page_text

            if page_text:
                # Merge wrapped lines into paragraph blocks split by blank lines or section headers
                blocks = re.split(r"\n\s*\n+", page_text)
                for blk in blocks:
                    cleaned = " ".join(ln.strip() for ln in blk.splitlines() if ln.strip())
                    if cleaned:
                        paragraphs.append(f"[Trang {page_idx}] {cleaned}")

    meta = infer_metadata(path.name, full_header_sample)
    if ticker:
        meta["ticker"] = ticker.strip().upper()
    if year:
        meta["year"] = str(year).strip()
    if company:
        meta["company"] = company.strip()
    else:
        meta["company"] = meta["ticker"] or path.stem

    doc_uid = uid or f"{meta['ticker'] or path.stem}_{meta['year'] or 'doc'}".replace(" ", "_")
    return {
        "uid": doc_uid,
        "paragraphs": paragraphs,
        "tables": tables_html,
        "metadata": meta,
    }
