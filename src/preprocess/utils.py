import ast
import json
import re
import sys
import time
from pathlib import Path
from typing import List, Optional

from bs4 import BeautifulSoup

SRC_DIR = Path(__file__).resolve().parent.parent
PREPROCESS_DIR = str(Path(__file__).resolve().parent)
# Ensure src/ precedes src/preprocess/ so `import utils` resolves to src/utils.py, not this file.
sys.path = [p for p in sys.path if p != PREPROCESS_DIR]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import CONFIG, PROMPT_DIR
from utils import get_embedding, read_json_file  # re-exported for callers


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


def _safe_span(val) -> int:
    """Safely parse HTML rowspan/colspan attributes into a positive integer."""
    if val is None:
        return 1
    match = re.search(r"\d+", str(val))
    return max(1, int(match.group())) if match else 1


def extract_table_caption(table_html: str) -> str:
    """Extract optional <caption> text from an HTML table."""
    soup = BeautifulSoup(table_html, "html.parser")
    caption = soup.find("caption")
    return caption.get_text(" ", strip=True) if caption else ""


def unmerge_html_table(table_html: str) -> List[List[str]]:
    """Expand HTML rowspan/colspan cells into a full 2D grid for hierarchical path extraction.

    Uses ``recursive=False`` on ``<tr>`` child lookup to guard against malformed HTML tables
    with unclosed ``<tr>`` tags (present in ~24% of DocLibRAG tables) that html.parser nests.
    """
    soup = BeautifulSoup(table_html, "html.parser")
    table = soup.find("table")
    if not table:
        return []

    grid: List[List[Optional[str]]] = []
    for r_idx, row in enumerate(table.find_all("tr")):
        direct_cells = row.find_all(["th", "td"], recursive=False)
        if not direct_cells:
            continue
        while len(grid) <= r_idx:
            grid.append([])
        c_idx = 0
        for cell in direct_cells:
            while c_idx < len(grid[r_idx]) and grid[r_idx][c_idx] is not None:
                c_idx += 1
            text = cell.get_text(" ", strip=True)
            rowspan = _safe_span(cell.get("rowspan", 1))
            colspan = _safe_span(cell.get("colspan", 1))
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
        first_cell = row.find(["th", "td"], recursive=False)
        if first_cell:
            cell_text = first_cell.get_text(" ", strip=True)
            if cell_text:
                left_header.append(cell_text)
    return left_header


def extract_top_header(table_html: str) -> List[List[str]]:
    """Extract top header rows, preferring <thead> when present and guarding against nested <tr>."""
    soup = BeautifulSoup(table_html, "html.parser")
    table = soup.find("table")
    if not table:
        return []

    thead = table.find("thead")
    if thead is not None:
        thead_rows = []
        for row in thead.find_all("tr"):
            cells = [
                c.get_text(" ", strip=True)
                for c in row.find_all(["th", "td"], recursive=False)
                if c.get_text(" ", strip=True)
            ]
            if cells:
                thead_rows.append(cells)
        if thead_rows:
            return thead_rows

    top_header = []
    for row in table.find_all("tr"):
        direct_cells = row.find_all(["th", "td"], recursive=False)
        if not direct_cells:
            continue
        row_header = []
        merge_found = False
        for cell in direct_cells:
            cell_text = cell.get_text(" ", strip=True)
            if cell_text:
                row_header.append(cell_text)
            if _safe_span(cell.get("rowspan", 1)) > 1 or _safe_span(cell.get("colspan", 1)) > 1:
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
        direct_cells = row.find_all(["th", "td"], recursive=False)
        if not direct_cells:
            continue
        row_header = []
        merge_found = False
        for cell in direct_cells:
            cell_text = cell.get_text(" ", strip=True)
            if cell_text:
                row_header.append(cell_text)
            if _safe_span(cell.get("rowspan", 1)) > 1 or _safe_span(cell.get("colspan", 1)) > 1:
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
    - Optional coreference resolution (LLM-assisted) to replace vague pronouns with explicit entities.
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
        llm_model = model or CONFIG.get("model_summary", "openai/gpt-oss-120b")
        prompt = (
            "Rewrite the following financial text by resolving pronouns and vague references "
            "(e.g., 'It', 'They', 'The company') to explicit entity names so each sentence is self-contained. "
            "Keep all numbers and facts exact. Output only the rewritten sentences.\n"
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
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'“])", para)
        for sent in parts:
            s = sent.strip()
            if len(s.split()) >= min_words:
                sentences.append(s)
    return sentences


def extract_table_structure(table_html: str) -> dict:
    """Extract caption and deduplicated hierarchical paths P_t (top) & P_l (left) per Paper Eq. 4."""
    cap = extract_table_caption(table_html)
    grid = unmerge_html_table(table_html)
    if not grid:
        return {"caption": cap, "top_paths": [], "left_paths": []}

    top_raw = extract_top_header(table_html)
    n_top = min(len(top_raw), len(grid)) or 1
    top_levels = grid[:n_top]
    n_cols = len(grid[0])

    top_paths: List[str] = []
    for c in range(n_cols):
        p = build_path(top_levels, c)
        if p and p not in top_paths:
            top_paths.append(p)

    num_re = re.compile(r"^[\$\-\(\)\d,.\s%]+$")
    left_paths: List[str] = []
    cur_section = ""
    for row in grid[n_top:]:
        non_empty = [x.strip() for x in row if x.strip()]
        if not non_empty:
            continue
        c0 = row[0].strip()
        rest = [x.strip() for x in row[1:] if x.strip()]
        c0_is_num = bool(c0) and bool(num_re.match(c0))
        if c0 and not rest and not c0_is_num:
            cur_section = c0
            if cur_section not in left_paths:
                left_paths.append(cur_section)
            continue
        c1 = row[1].strip() if len(row) > 1 else ""
        c1_is_label = bool(c1) and not bool(num_re.match(c1))
        if c0 and not c0_is_num and c1_is_label and c1 != c0:
            lbl = f"{c0} -> {c1}"
        elif c0_is_num and c1_is_label:
            lbl = f"{cur_section} -> {c1}" if cur_section else c1
        elif c0 and not c0_is_num:
            lbl = f"{cur_section} -> {c0}" if (cur_section and cur_section != c0) else c0
        elif c0:
            lbl = f"{cur_section} -> {c0}" if cur_section else c0
        else:
            continue
        if lbl not in left_paths:
            left_paths.append(lbl)

    return {"caption": cap, "top_paths": top_paths, "left_paths": left_paths}


def _parse_reset_seconds(val: Optional[str]) -> float:
    """Parse Groq x-ratelimit-reset-* duration strings such as '45.307s' or '1m12.4s'."""
    if not val:
        return 0.0
    s = str(val).strip()
    total = 0.0
    m_h = re.search(r"(\d+)h", s)
    m_m = re.search(r"(\d+)m(?!s)", s)
    m_s = re.search(r"([\d.]+)s", s)
    m_ms = re.search(r"([\d.]+)ms", s)
    if m_h:
        total += int(m_h.group(1)) * 3600.0
    if m_m:
        total += int(m_m.group(1)) * 60.0
    if m_ms:
        total += float(m_ms.group(1)) / 1000.0
    elif m_s:
        total += float(m_s.group(1))
    return total


def _parse_retry_after(exc: Exception) -> Optional[float]:
    """Extract wait duration in seconds from HTTP 429 / Groq rate-limit error messages or headers."""
    resp = getattr(exc, "response", None)
    if resp is not None:
        hdr = resp.headers.get("retry-after") if hasattr(resp, "headers") else None
        if hdr:
            try:
                return float(hdr)
            except ValueError:
                pass
    msg = str(exc)
    # Match patterns like "Please try again in 14.32s" or "try again in 2m15s"
    m_min_sec = re.search(r"try again in\s+(\d+)m([\d.]+)s", msg, flags=re.IGNORECASE)
    if m_min_sec:
        return int(m_min_sec.group(1)) * 60.0 + float(m_min_sec.group(2))
    m_sec = re.search(r"try again in\s+([\d.]+)s", msg, flags=re.IGNORECASE)
    if m_sec:
        return float(m_sec.group(1))
    m_ms = re.search(r"try again in\s+([\d.]+)ms", msg, flags=re.IGNORECASE)
    if m_ms:
        return float(m_ms.group(1)) / 1000.0
    return None


def _chat_with_retry(
    client,
    model: str,
    system_msg: str,
    user_msg: str,
    retry_count: int = 8,
    max_tokens: Optional[int] = None,
    reasoning_effort: Optional[str] = None,
) -> str:
    delay = 3.0
    last_err: Optional[Exception] = None
    kwargs = {
        "model": model,
        "temperature": 0,
        "messages": [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ],
    }
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    if reasoning_effort and "gpt-oss" in (model or "").lower():
        kwargs["reasoning_effort"] = reasoning_effort

    use_raw = hasattr(client.chat.completions, "with_raw_response")
    for attempt in range(retry_count):
        try:
            if use_raw:
                raw = client.chat.completions.with_raw_response.create(**kwargs)
                resp = raw.parse()
                rem_tok = raw.headers.get("x-ratelimit-remaining-tokens")
                rst_tok = raw.headers.get("x-ratelimit-reset-tokens")
                if rem_tok is not None:
                    try:
                        rem_int = int(rem_tok)
                        if rem_int < 1800:
                            wait_s = min(_parse_reset_seconds(rst_tok) + 0.5, 62.0)
                            if wait_s > 0.5:
                                time.sleep(wait_s)
                    except ValueError:
                        pass
            else:
                resp = client.chat.completions.create(**kwargs)
            return (resp.choices[0].message.content or "").strip()
        except Exception as exc:
            last_err = exc
            err_str = str(exc)
            # If reasoning_effort is rejected by a non-reasoning endpoint, retry once without it
            if "reasoning_effort" in kwargs and "reasoning_effort" in err_str.lower():
                kwargs.pop("reasoning_effort", None)
                continue
            # Fail fast on daily token/request quota exhaustion so checkpoint preserves progress cleanly
            if "tokens per day" in err_str.lower() or "requests per day" in err_str.lower():
                raise RuntimeError(f"Daily quota reached on {model}: {exc}") from exc
            if attempt < retry_count - 1:
                hint = _parse_retry_after(exc)
                if hint is not None and hint > 120.0:
                    raise RuntimeError(f"Long rate-limit wait ({hint:.1f}s) required on {model}: {exc}") from exc
                sleep_sec = (hint + 1.5) if hint is not None else delay
                print(
                    f"[LLM Retry {attempt + 1}/{retry_count - 1}] {type(exc).__name__}: waiting {sleep_sec:.1f}s...",
                    flush=True,
                )
                time.sleep(sleep_sec)
                delay = min(delay * 2, 45.0)
    raise RuntimeError(f"LLM call failed after {retry_count} attempts: {last_err}")


def table_row_column_general_summary(
    client,
    table_html: str,
    table_id: int,
    retry_count: int = 8,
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

    llm_model = model or CONFIG.get("model_summary", "openai/gpt-oss-120b")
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
    retry_count: int = 8,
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

    llm_model = model or CONFIG.get("model_summary", "openai/gpt-oss-120b")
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
    return [f"Table {table_id} ({doc_context}): top={hi_top_header}, left={hi_left_header}"]


def table_summary(
    client,
    table_html: str,
    table_id: int,
    model: Optional[str] = None,
    doc_context: str = "",
) -> str:
    """Generate a single Table-Level Summary for BM25 Corpus (preserves IDF per paper Section 4.2)."""
    caption = extract_table_caption(table_html)
    left_headers = extract_left_header(table_html)
    top_headers = extract_top_header(table_html)

    caption_line = f"Caption: {caption}\n" if caption else ""
    prompt = (
        f"Summarize the information in hierarchical Table {table_id} ({doc_context}) with the following headers:\n"
        f"{caption_line}"
        f"Top_headers: {top_headers}\nLeft_headers: {left_headers}\n"
        "Give a concise one-sentence summary mentioning entity, time periods, and key metrics. "
        "Output ONLY this one-sentence summary."
    )

    llm_model = model or CONFIG.get("model_summary", "openai/gpt-oss-120b")
    return _chat_with_retry(
        client,
        llm_model,
        "You are a concise financial document summarizer.",
        prompt,
    )


def _parse_json_object(raw_output: str) -> dict:
    """Parse a JSON object returned by an LLM, tolerating markdown fences."""
    cleaned = (raw_output or "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    candidate = cleaned[start : end + 1] if (start != -1 and end > start) else cleaned
    for parser in (json.loads, ast.literal_eval):
        try:
            obj = parser(candidate)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return {}


def _fallback_hrcl_and_summary(struct: dict, table_id: int, doc_context: str = "") -> tuple:
    """Deterministic Eq. 4-8 structural fallback if an LLM batch omits a table entry."""
    cap = struct.get("caption", "")
    top_p = struct.get("top_paths", [])
    left_p = struct.get("left_paths", [])
    topic = cap or doc_context or f"Table {table_id}"
    top_desc = ", ".join(top_p[:6]) if top_p else "reported columns"
    hrcl = [f"Table shows {lp} across {top_desc} ({topic})." for lp in left_p[:15]]
    for tp in top_p[:6]:
        hrcl.append(f"Table shows column {tp} in {topic}.")
    if not hrcl:
        hrcl = [f"Table {table_id} ({topic}) with columns {top_desc}."]
    left_preview = ", ".join(left_p[:5]) if left_p else "key items"
    summary = f"Table {table_id} ({topic}) summarizes {left_preview} across {top_desc}."
    return hrcl, summary


def summarize_document_tables_hrcl(
    client,
    tables: List[str],
    model: Optional[str] = None,
    doc_context: str = "",
    max_tables_per_call: int = 4,
    max_chars_per_call: int = 4500,
) -> List[tuple]:
    """
    Generate both H-RCL summaries (Embedding Corpus) and 1-sentence Table-Level Summary (BM25 Corpus)
    for all tables in a document using Paper Eq. 4 hierarchical paths (P_t, P_l) and per-document batching.

    Returns a list of (hrcl_list: List[str], table_summary: str) aligned with `tables`.
    """
    if not tables:
        return []

    structs = [extract_table_structure(t) for t in tables]
    llm_model = model or CONFIG.get("model_summary", "openai/gpt-oss-120b")
    results: List[Optional[tuple]] = [None] * len(tables)

    # Group table skeletons into compact batches that fit comfortably inside Groq 8k TPM
    batches: List[List[int]] = []
    cur_batch: List[int] = []
    cur_chars = 0
    for idx, st in enumerate(structs):
        desc_len = len(st["caption"]) + sum(len(x) for x in st["top_paths"][:16]) + sum(len(x) for x in st["left_paths"][:24]) + 120
        if cur_batch and (len(cur_batch) >= max_tables_per_call or cur_chars + desc_len > max_chars_per_call):
            batches.append(cur_batch)
            cur_batch = []
            cur_chars = 0
        cur_batch.append(idx)
        cur_chars += desc_len
    if cur_batch:
        batches.append(cur_batch)

    system_msg = (
        "You are a financial table analyst implementing MixRAG H-RCL representation. "
        "Output ONLY valid minified JSON with no markdown or commentary."
    )

    for batch in batches:
        lines = []
        if doc_context:
            lines.append(f"Document context: {doc_context[:200]}")
        for idx in batch:
            st = structs[idx]
            cap = st["caption"][:160]
            top_p = st["top_paths"][:16]
            left_p = st["left_paths"][:24]
            lines.append(
                f"Table {idx}:\n"
                f"  caption: {cap}\n"
                f"  top_paths (P_t): {top_p}\n"
                f"  left_paths (P_l): {left_p}"
            )
        tables_block = "\n".join(lines)
        user_msg = (
            "For each Table ID below, output JSON mapping string table ID to an object with:\n"
            '  "summary": one concise sentence summarizing entity/topic, time periods, and key metrics (for BM25).\n'
            '  "hrcl": JSON list of concise natural-language H-RCL sentences preserving parent->child header paths '
            "(exclude raw cell numbers; cover major rows in P_l and major column groups in P_t, max 12 sentences per table).\n"
            'Example item: {"0":{"summary":"Table summarizes JPMorgan Basel III Standardized and Advanced capital metrics for 2016-2017.",'
            '"hrcl":["Table shows Regulatory capital -> CET1 capital under JPMorgan Basel III Standardized Transitional and Advanced Transitional (Dec 31, 2017 and 2016).",'
            '"Table shows Basel III Standardized Transitional metrics of JPMorgan Chase & Co."]}}\n\n'
            f"{tables_block}"
        )

        raw = _chat_with_retry(
            client,
            llm_model,
            system_msg,
            user_msg,
            retry_count=8,
            max_tokens=1800,
            reasoning_effort="low",
        )
        parsed = _parse_json_object(raw)

        for idx in batch:
            entry = parsed.get(str(idx)) or parsed.get(f"Table {idx}")
            fb_hrcl, fb_sum = _fallback_hrcl_and_summary(structs[idx], idx, doc_context)
            if isinstance(entry, dict):
                hrcl_raw = entry.get("hrcl")
                hrcl = [str(x).strip() for x in hrcl_raw if str(x).strip()] if isinstance(hrcl_raw, list) else []
                tsum = str(entry.get("summary") or "").strip()
                results[idx] = (hrcl or fb_hrcl, tsum or fb_sum)
            else:
                results[idx] = (fb_hrcl, fb_sum)

    return [r if r is not None else ([], "") for r in results]
