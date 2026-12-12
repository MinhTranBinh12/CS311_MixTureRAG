import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from bs4 import BeautifulSoup
from tqdm import tqdm

SRC_DIR = Path(__file__).resolve().parent.parent
PREPROCESS_DIR = str(Path(__file__).resolve().parent)
# Keep src/ at sys.path[0] so `from utils import ...` loads src/utils.py instead of src/preprocess/utils.py.
sys.path = [p for p in sys.path if p != PREPROCESS_DIR]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import CONFIG
from utils import get_embedding, get_embeddings_batch, get_llm_client, read_json_file, tokenize_text
from preprocess.utils import (
    split_and_filter_passages,
    summarize_document_tables_hrcl,
    table_row_column_general_summary,
    table_row_column_summary,
    table_summary,
)


def _doc_context_str(doc: Dict[str, Any]) -> str:
    meta = doc.get("metadata") or {}
    parts = [meta.get("company", ""), meta.get("ticker", ""), meta.get("year", ""), meta.get("quarter", "")]
    meta_ctx = " ".join(p for p in parts if p).strip()
    if meta_ctx:
        return meta_ctx
    for p in doc.get("paragraphs") or []:
        s = (p or "").strip()
        if len(s.split()) >= 5 and not s.startswith("## Table"):
            return s[:180]
    return doc.get("uid", "")


def _meta_cols(doc: Dict[str, Any]) -> Dict[str, str]:
    meta = doc.get("metadata") or {}
    return {
        "ticker": str(meta.get("ticker", "")).upper(),
        "year": str(meta.get("year", "")),
        "company": str(meta.get("company", "")),
        "source_file": str(meta.get("source_file", "")),
    }


def _flatten_html_table(table_html: str) -> str:
    soup = BeautifulSoup(table_html, "html.parser")
    rows = []
    for tr in soup.find_all("tr"):
        cells = [c.get_text(" ", strip=True) for c in tr.find_all(["th", "td"])]
        rows.append(" | ".join(cells))
    return "\n".join(rows)


def prepare_bm25_corpus(df_chunks, save_path: Optional[str] = None) -> pd.DataFrame:
    """Tokenize content for BM25 retrieval (Unicode-aware for Vietnamese & English) and save pickle."""
    df_bm25 = pd.DataFrame(df_chunks).copy()
    if df_bm25.empty:
        df_bm25 = pd.DataFrame(columns=["document_uid", "content", "label", "ticker", "year", "tokenized_content"])
    else:
        df_bm25["tokenized_content"] = df_bm25["content"].apply(tokenize_text)
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        df_bm25.to_pickle(save_path)
    return df_bm25


def _load_checkpoint(checkpoint_path: Optional[str], corpus_type: int) -> Tuple[set, List[Dict[str, Any]], List[Dict[str, Any]]]:
    if not checkpoint_path:
        return set(), [], []
    p = Path(checkpoint_path)
    if not p.exists():
        return set(), [], []
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if data.get("corpus_type") != corpus_type:
            print(f"[Checkpoint] Ignoring {p} (corpus_type={data.get('corpus_type')} != {corpus_type}).")
            return set(), [], []
        completed = set(data.get("completed_uids", []))
        emb_chunks = list(data.get("emb_chunks", []))
        bm25_chunks = list(data.get("bm25_chunks", []))
        print(
            f"[Checkpoint] Resuming from {p}: {len(completed)} docs already done "
            f"({len(emb_chunks)} emb chunks, {len(bm25_chunks)} bm25 chunks).",
            flush=True,
        )
        return completed, emb_chunks, bm25_chunks
    except Exception as exc:
        print(f"[Checkpoint] Warning: failed to load {p} ({exc}); starting fresh.", flush=True)
        return set(), [], []


def _save_checkpoint(
    checkpoint_path: Optional[str],
    corpus_type: int,
    completed_uids: set,
    emb_chunks: List[Dict[str, Any]],
    bm25_chunks: List[Dict[str, Any]],
) -> None:
    if not checkpoint_path:
        return
    p = Path(checkpoint_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = p.with_suffix(p.suffix + ".tmp")
    payload = {
        "corpus_type": corpus_type,
        "completed_uids": sorted(completed_uids),
        "emb_chunks": emb_chunks,
        "bm25_chunks": bm25_chunks,
    }
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_path, p)


def build_dual_corpus(
    documents: List[Dict[str, Any]],
    client,
    corpus_type: int = 4,
    resolve_coref: bool = False,
    model_summary: Optional[str] = None,
    embedding_model: Optional[str] = None,
    embedding_provider: Optional[str] = None,
    output_embedding_path: Optional[str] = None,
    output_bm25_path: Optional[str] = None,
    show_progress: bool = True,
    checkpoint_path: Optional[str] = None,
    batch_tables: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build Embedding & BM25 corpora.
    corpus_type:
      1 = Table-Level Summary only (both corpora)
      2 = H-RCL + joined paragraphs
      3 = H-RCL + paragraph chunks
      4 = MixRAG Dual Corpus (Blueprint default):
          - Public Corpus (split & filtered sentences) -> BOTH Embedding & BM25
          - H-RCL Table Summaries -> Embedding Corpus ONLY
          - Table-Level Summaries -> BM25 Corpus ONLY (preserves IDF!)
      5 = General RCL (flat headers, for Ablation)
      6 = Naive RAG Baseline (flat Markdown-like table + raw paragraphs, no H-RCL)
    """
    completed_uids, emb_chunks, bm25_chunks = _load_checkpoint(checkpoint_path, corpus_type)

    iterator = tqdm(documents, desc="Building MixRAG Corpus") if show_progress else documents
    for document in iterator:
        uid = document.get("uid", "N/A")
        if uid in completed_uids:
            continue

        paragraphs = document.get("paragraphs", [])
        tables = document.get("tables", [])
        ctx = _doc_context_str(document)
        mcols = _meta_cols(document)

        doc_emb: List[Dict[str, Any]] = []
        doc_bm25: List[Dict[str, Any]] = []

        # 1. Text passages (Public Corpus)
        if corpus_type == 4:
            text_chunks = split_and_filter_passages(
                paragraphs,
                min_words=5,
                client=client if resolve_coref else None,
                resolve_coref=resolve_coref,
                model=model_summary,
                doc_context=ctx,
            )
            for j, sent in enumerate(text_chunks):
                row = {"document_uid": uid, "content": sent, "label": f"Text {j}", **mcols}
                doc_emb.append(row)
                doc_bm25.append(row)
        elif corpus_type in (2, 5):
            row = {"document_uid": uid, "content": "\n".join(paragraphs), "label": "paragraph", **mcols}
            doc_emb.append(row)
            doc_bm25.append(row)
        else:
            for j, text in enumerate(paragraphs):
                if text and text.strip():
                    row = {"document_uid": uid, "content": text.strip(), "label": f"Paragraph {j}", **mcols}
                    doc_emb.append(row)
                    doc_bm25.append(row)

        # 2. Tables
        if corpus_type == 4 and batch_tables and tables:
            batched = summarize_document_tables_hrcl(
                client=client,
                tables=tables,
                model=model_summary,
                doc_context=ctx,
            )
            for i, (hrcl_list, tsum) in enumerate(batched):
                for s in hrcl_list:
                    doc_emb.append({"document_uid": uid, "content": s, "label": f"Table {i} (H-RCL)", **mcols})
                doc_bm25.append({"document_uid": uid, "content": tsum, "label": f"Table {i} (Summary)", **mcols})
        else:
            for i, table in enumerate(tables):
                if corpus_type == 1:
                    tsum = table_summary(client, table, i, model=model_summary, doc_context=ctx)
                    row = {"document_uid": uid, "content": tsum, "label": f"Table {i}", **mcols}
                    doc_emb.append(row)
                    doc_bm25.append(row)
                elif corpus_type in (2, 3):
                    hrcl_list = table_row_column_summary(client, table, i, model=model_summary, doc_context=ctx)
                    for s in hrcl_list:
                        row = {"document_uid": uid, "content": s, "label": f"Table {i} (H-RCL)", **mcols}
                        doc_emb.append(row)
                        doc_bm25.append(row)
                elif corpus_type == 4:
                    # Dual Corpus per paper: H-RCL -> Embedding Corpus; Table-Level -> BM25 Corpus
                    hrcl_list = table_row_column_summary(client, table, i, model=model_summary, doc_context=ctx)
                    for s in hrcl_list:
                        doc_emb.append({"document_uid": uid, "content": s, "label": f"Table {i} (H-RCL)", **mcols})
                    tsum = table_summary(client, table, i, model=model_summary, doc_context=ctx)
                    doc_bm25.append({"document_uid": uid, "content": tsum, "label": f"Table {i} (Summary)", **mcols})
                elif corpus_type == 5:
                    gen_list = table_row_column_general_summary(client, table, i, model=model_summary)
                    for s in gen_list:
                        row = {"document_uid": uid, "content": s, "label": f"Table {i} (General RCL)", **mcols}
                        doc_emb.append(row)
                        doc_bm25.append(row)
                elif corpus_type == 6:
                    flat = _flatten_html_table(table)
                    row = {"document_uid": uid, "content": flat, "label": f"Table {i} (Flat)", **mcols}
                    doc_emb.append(row)
                    doc_bm25.append(row)

        # Commit document atomically to checkpoint only after all its passages & tables succeed
        emb_chunks.extend(doc_emb)
        bm25_chunks.extend(doc_bm25)
        completed_uids.add(uid)
        _save_checkpoint(checkpoint_path, corpus_type, completed_uids, emb_chunks, bm25_chunks)

    df_emb = pd.DataFrame(emb_chunks)
    if not df_emb.empty:
        df_emb["ada_v2"] = get_embeddings_batch(
            df_emb["content"].tolist(),
            client=client,
            model=embedding_model,
            provider=embedding_provider,
            show_progress=show_progress,
        )
    else:
        df_emb = pd.DataFrame(columns=["document_uid", "content", "label", "ticker", "year", "ada_v2"])

    if output_embedding_path:
        Path(output_embedding_path).parent.mkdir(parents=True, exist_ok=True)
        df_emb.to_pickle(output_embedding_path)

    df_bm25 = prepare_bm25_corpus(bm25_chunks, save_path=output_bm25_path)

    # Remove temporary checkpoint once both final .pkl outputs are written cleanly
    if checkpoint_path and Path(checkpoint_path).exists():
        try:
            Path(checkpoint_path).unlink()
        except OSError:
            pass

    return df_emb, df_bm25


def select_documents(
    documents: List[Dict[str, Any]],
    limit: int = 0,
    qa_path: Optional[str] = None,
    qa_limit: int = 0,
) -> List[Dict[str, Any]]:
    """Select documents ensuring all gold UIDs for the target QA subset are included, plus distractors up to `limit`."""
    if not qa_path:
        return documents[:limit] if (limit and limit > 0) else documents

    qa_entries = read_json_file(qa_path)
    if qa_limit and qa_limit > 0:
        qa_entries = qa_entries[:qa_limit]
    gold_uids = {e.get("document_uid") for e in qa_entries if e.get("document_uid")}

    gold_docs = [d for d in documents if d.get("uid") in gold_uids]
    distractors = [d for d in documents if d.get("uid") not in gold_uids]
    if limit and limit > 0:
        extra_needed = max(0, limit - len(gold_docs))
        selected = gold_docs + distractors[:extra_needed]
    else:
        selected = gold_docs + distractors
    print(f"[Corpus] Selected {len(gold_docs)} gold docs + {len(selected) - len(gold_docs)} distractors = {len(selected)} total docs.")
    return selected


def main(args):
    documents = read_json_file(args.doc_path)
    documents = select_documents(documents, limit=args.limit, qa_path=args.qa_path, qa_limit=args.qa_limit)
    client = get_llm_client(CONFIG)
    ckpt_path = None
    if not args.no_checkpoint:
        ckpt_path = args.checkpoint_path or f"{args.output_embedding_path}.ckpt.json"
    build_dual_corpus(
        documents=documents,
        client=client,
        corpus_type=args.corpus_type,
        resolve_coref=args.resolve_coref,
        output_embedding_path=args.output_embedding_path,
        output_bm25_path=args.output_bm25_path,
        show_progress=True,
        checkpoint_path=ckpt_path,
        batch_tables=not args.no_batch_tables,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MixRAG Offline Corpus Construction (Module 1)")
    parser.add_argument("--doc_path", type=str, default=CONFIG["documents_path"], help="Input documents JSON")
    parser.add_argument(
        "--corpus_type",
        type=int,
        choices=[1, 2, 3, 4, 5, 6],
        default=4,
        help="1=table-level, 2=H-RCL+joined, 3=H-RCL+para, 4=Dual MixRAG (default), 5=General RCL, 6=Naive Flat",
    )
    parser.add_argument("--output_embedding_path", type=str, default=CONFIG["embedding_corpus_path"])
    parser.add_argument("--output_bm25_path", type=str, default=CONFIG["bm25_corpus_path"])
    parser.add_argument("--limit", type=int, default=0, help="Total documents to index (0 = all)")
    parser.add_argument("--qa_path", type=str, default="", help="Optional QA JSON to guarantee its gold docs are indexed")
    parser.add_argument("--qa_limit", type=int, default=0, help="Number of QA pairs from --qa_path to cover (0 = all)")
    parser.add_argument("--resolve_coref", action="store_true", help="Enable LLM coreference resolution on passages")
    parser.add_argument("--checkpoint_path", type=str, default="", help="Optional path for per-doc JSON checkpoint")
    parser.add_argument("--no_checkpoint", action="store_true", help="Disable automatic checkpoint/resume")
    parser.add_argument("--no_batch_tables", action="store_true", help="Disable per-document Paper Eq.4 batched H-RCL+Summary calls")
    main(parser.parse_args())
    print("Finished building corpus!")
