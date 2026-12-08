import ast
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from bs4 import BeautifulSoup

SRC_DIR = Path(__file__).resolve().parent.parent
PREPROCESS_DIR = str(Path(__file__).resolve().parent)
# Ensure src/ precedes src/preprocess/ so `import utils` resolves to src/utils.py, not this file.
sys.path = [p for p in sys.path if p != PREPROCESS_DIR]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import CONFIG, PROMPT_DIR
from utils import get_embedding, read_json_file  # re-exported for callers

VIETNAMESE_CHAR_RE = re.compile(r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]", re.IGNORECASE)


def _is_vietnamese(text: str) -> bool:
    return bool(VIETNAMESE_CHAR_RE.search(text or ""))


def _parse_llm_list(raw_output: str) -> List[str]:
    """Parse a JSON or Python list returned by an LLM, tolerating markdown code fences."""
    cleaned = (raw_output or "").strip()
    cleaned = re.sub(r"^```(?:json|python)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()

    start = cleaned.find("[")
    end = cleaned.rfind("]")
    candidate = cleaned[start : end + 1] if (start != -1 and end > start) else cleaned

    for parser in (json.loads, ast.literal_eval):
        try:
            parsed = parser(candidate)
            if isinstance(parsed, list):
                return [str(item).strip() for item in parsed if str(item).strip()]
        except Exception:
            pass

    lines = [re.sub(r"^[-*•\d.\s]+", "", ln).strip(" \"',") for ln in cleaned.splitlines()]
    return [ln for ln in lines if len(ln) > 10]


def unmerge_html_table(table_html: str) -> List[List[str]]:
    """Expand HTML rowspan/colspan cells into a full 2D grid for hierarchical path extraction."""
    soup = BeautifulSoup(table_html, "html.parser")
    table = soup.find("table")
    if not table:
        return []

    grid: List[List[Optional[str]]] = []
    for r_idx, row in enumerate(table.find_all("tr")):
        while len(grid) <= r_idx:
            grid.append([])
        c_idx = 0
        for cell in row.find_all(["th", "td"]):
            while c_idx < len(grid[r_idx]) and grid[r_idx][c_idx] is not None:
                c_idx += 1
            text = cell.get_text(" ", strip=True)
            rowspan = max(1, int(cell.get("rowspan", 1) or 1))
            colspan = max(1, int(cell.get("colspan", 1) or 1))
            for dr in range(rowspan):
                while len(grid) <= r_idx + dr:
                    grid.append([])
                target_row = grid[r_idx + dr]
                while len(target_row) < c_idx + colspan:
                    target_row.append(None)
                for dc in range(colspan):
                    if target_row[c_idx + dc] is None:
                        target_row[c_idx + dc] = text
            c_idx += colspan

    max_cols = max((len(r) for r in grid), default=0)
    return [[(cell or "") for cell in row] + [""] * (max_cols - len(row)) for row in grid]


def build_path(header_levels: List[List[str]], idx: int) -> str:
    """Build a deduplicated root-to-leaf header path (Paper Eq. 4)."""
    path: List[str] = []
    for level in header_levels:
        if idx < len(level):
            val = level[idx].strip()
            if val and (not path or path[-1] != val):
                path.append(val)
    return " -> ".join(path)


def extract_left_header(table_html: str) -> List[str]:
    """Extract the left (first column) header from an HTML table."""
    soup = BeautifulSoup(table_html, "html.parser")
    table = soup.find("table")
    if not table:
        return []
    left_header = []
    for row in table.find_all("tr"):
        first_cell = row.find(["th", "td"])
        if first_cell:
            cell_text = first_cell.get_text(" ", strip=True)
            if cell_text:
                left_header.append(cell_text)
    return left_header


def extract_top_header(table_html: str) -> List[List[str]]:
    """Extract the top header rows until reaching a row without merged cells."""
    soup = BeautifulSoup(table_html, "html.parser")
    table = soup.find("table")
    if not table:
        return []
    top_header = []
    for row in table.find_all("tr"):
        row_header = []
        merge_found = False
        for cell in row.find_all(["th", "td"]):
            cell_text = cell.get_text(" ", strip=True)
            if cell_text:
                row_header.append(cell_text)
            if cell.has_attr("rowspan") or cell.has_attr("colspan"):
                merge_found = True
        if row_header:
            top_header.append(row_header)
        if not merge_found:
            break
    return top_header


def extract_relational_left_header(table_html: str) -> List[str]:
    return extract_left_header(table_html)


def extract_relational_top_header(table_html: str) -> List[str]:
    """Extract the lowest-level header row (no merged cells)."""
    soup = BeautifulSoup(table_html, "html.parser")
    table = soup.find("table")
    if not table:
        return []
    for row in table.find_all("tr"):
        row_header = []
        merge_found = False
        for cell in row.find_all(["th", "td"]):
            cell_text = cell.get_text(" ", strip=True)
            if cell_text:
                row_header.append(cell_text)
            if cell.has_attr("rowspan") or cell.has_attr("colspan"):
                merge_found = True
        if not merge_found and row_header:
            return row_header
    return []


def split_and_filter_passages(
    paragraphs: List[str],
    min_words: int = 5,
    client=None,
    resolve_coref: bool = False,
    model: Optional[str] = None,
    doc_context: str = "",
) -> List[str]:
    """
    Paper Section 4.1.3 Passage Processing:
    - Optional lightweight LLM coreference resolution (especially useful for Vietnamese pronouns like 'Nó', 'Công ty').
    - Sentence-level segmentation (ignoring '## Table N ##' markers).
    - Drop short noisy sentences (< min_words words).
    """
    cleaned_paras = [
        p.strip() for p in (paragraphs or [])
        if p and p.strip() and not re.fullmatch(r"##\s*Table\s*\d+\s*##", p.strip(), flags=re.IGNORECASE)
    ]
    if not cleaned_paras:
        return []

    if resolve_coref and client is not None:
        joined = "\n".join(cleaned_paras)
        llm_model = model or CONFIG.get("model_summary", "gemini-2.5-flash")
        lang_hint = "tiếng Việt" if _is_vietnamese(joined) else "the same language as the input"
        prompt = (
            f"Rewrite the following financial text in {lang_hint} by resolving pronouns and vague references "
            "(e.g., 'Nó', 'Công ty này', 'Tập đoàn', 'It', 'The company') to explicit entity names so each sentence "
            "is self-contained. Keep all numbers and facts exact. Output only the rewritten sentences.\n"
            f"Context: {doc_context}\n\nText:\n{joined}"
        )
        try:
            resp = client.chat.completions.create(
                model=llm_model,
                temperature=0,
                messages=[{"role": "user", "content": prompt}],
            )
            rewritten = (resp.choices[0].message.content or "").strip()
            if rewritten:
                cleaned_paras = [ln.strip() for ln in rewritten.splitlines() if ln.strip()]
        except Exception as exc:
            print(f"[PassageProcessing] Coreference skipped due to error: {exc}")

    sentences: List[str] = []
    for para in cleaned_paras:
        # Split on sentence-ending punctuation followed by whitespace (preserves decimals like 14.573 or 16.5%)
        parts = re.split(r"(?<=[.!?])\s+(?=[A-ZÀ-Ỹ0-9\"'“])", para)
        for sent in parts:
            s = sent.strip()
            # Exclude page-citation prefix like "[Trang 5]" when counting content words
            content_only = re.sub(r"^\[(?:Trang|Page)\s+\d+\]\s*", "", s, flags=re.IGNORECASE)
            if len(content_only.split()) >= min_words:
                sentences.append(s)
    return sentences


def _chat_with_retry(client, model: str, system_msg: str, user_msg: str, retry_count: int = 5) -> str:
    delay = 3.0
    last_err: Optional[Exception] = None
    for attempt in range(retry_count):
        try:
            resp = client.chat.completions.create(
                model=model,
                temperature=0,
                messages=[
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": user_msg},
                ],
            )
            return (resp.choices[0].message.content or "").strip()
        except Exception as exc:
            last_err = exc
            if attempt < retry_count - 1:
                time.sleep(delay)
                delay = min(delay * 2, 30.0)
    raise RuntimeError(f"LLM call failed after {retry_count} attempts: {last_err}")


def table_row_column_general_summary(
    client,
    table_html: str,
    table_id: int,
    retry_count: int = 5,
    model: Optional[str] = None,
) -> List[str]:
    """Generate flat row-column summaries (General RCL) for baseline ablation."""
    prompt_template = (PROMPT_DIR / "row_col_general_summary.md").read_text(encoding="utf-8")
    left_header = extract_relational_left_header(table_html)
    top_header = extract_relational_top_header(table_html)

    prompt = (
        prompt_template
        .replace("{{Table Information}}", table_html)
        .replace("{{Left_Header}}", str(left_header))
        .replace("{{Top_Header}}", str(top_header))
    )

    llm_model = model or CONFIG.get("model_summary", "gemini-2.5-flash")
    output = _chat_with_retry(
        client,
        llm_model,
        "You are a professional table reader. Output a valid JSON list of strings only.",
        prompt,
        retry_count=retry_count,
    )
    return _parse_llm_list(output)


def table_row_column_summary(
    client,
    table_html: str,
    table_id: int,
    retry_count: int = 5,
    model: Optional[str] = None,
    doc_context: str = "",
) -> List[str]:
    """Generate Hierarchy Row-and-Column-Level (H-RCL) summaries preserving multi-level paths."""
    prompt_template = (PROMPT_DIR / "row_col_summary.md").read_text(encoding="utf-8")
    hi_left_header = extract_left_header(table_html)
    hi_top_header = extract_top_header(table_html)

    table_block = f"Document Context: {doc_context}\n{table_html}" if doc_context else table_html
    prompt = (
        prompt_template
        .replace("{{Table Information}}", table_block)
        .replace("{{Left_Header}}", str(hi_left_header))
        .replace("{{Top_Header}}", str(hi_top_header))
    )

    if _is_vietnamese(table_block):
        prompt += (
            "\n\n### Language Requirement\n"
            "The table is in Vietnamese. Generate all row and column hierarchical summaries in clear Vietnamese, "
            "preserving full parent->child header paths (e.g., Khối/Khu vực -> Chỉ tiêu, Năm/Kỳ -> Doanh thu/LNTT) "
            "and entity/company name. Return ONLY a valid JSON list of strings."
        )

    llm_model = model or CONFIG.get("model_summary", "gemini-2.5-flash")
    output = _chat_with_retry(
        client,
        llm_model,
        "You are a professional financial table analyst. Output ONLY a valid JSON list of strings.",
        prompt,
        retry_count=retry_count,
    )
    parsed = _parse_llm_list(output)
    if parsed:
        return parsed
    # Safe fallback so pipeline never crashes on a malformed table
    return [f"Table {table_id} ({doc_context}): top={hi_top_header}, left={hi_left_header}"]


def table_summary(
    client,
    table_html: str,
    table_id: int,
    model: Optional[str] = None,
    doc_context: str = "",
) -> str:
    """Generate a single Table-Level Summary for BM25 Corpus (preserves IDF per paper Section 4.2)."""
    left_headers = extract_left_header(table_html)
    top_headers = extract_top_header(table_html)
    is_vi = _is_vietnamese(f"{doc_context} {top_headers} {left_headers}")

    if is_vi:
        prompt = (
            f"Hãy tóm tắt ngắn gọn (1–2 câu tiếng Việt) nội dung tổng quan của Bảng {table_id} "
            f"thuộc tài liệu '{doc_context}' dựa trên cấu trúc tiêu đề sau:\n"
            f"- Tiêu đề trên (cột): {top_headers}\n"
            f"- Tiêu đề trái (hàng): {left_headers}\n"
            "Nêu rõ tên doanh nghiệp (nếu có), kỳ báo cáo, các nhóm chỉ tiêu chính và đơn vị tính. "
            "Chỉ trả về câu tóm tắt, không thêm giải thích."
        )
    else:
        prompt = (
            f"Summarize the information in hierarchical Table {table_id} ({doc_context}) with the following headers:\n"
            f"Top_headers: {top_headers}\nLeft_headers: {left_headers}\n"
            "Give a concise one-sentence summary mentioning entity, time periods, and key metrics. "
            "Output ONLY this one-sentence summary."
        )

    llm_model = model or CONFIG.get("model_summary", "gemini-2.5-flash")
    return _chat_with_retry(
        client,
        llm_model,
        "You are a concise financial document summarizer.",
        prompt,
    )
