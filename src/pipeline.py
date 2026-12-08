import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import CONFIG
from preprocess.corpus_construction import build_dual_corpus
from preprocess.pdf_parser import parse_pdf_to_document
from qa.QA_module import QA_module
from reranker.LLM_reranker import LLM_reranker
from retriever.retriever import Retriever
from utils import filter as filter_chunks, get_llm_client, load_corpus, read_json_file, save_json_file

YEAR_RE = re.compile(r"\b(20\d{2})\b")


def extract_query_metadata(question: str, known_tickers: List[str]) -> Dict[str, str]:
    """Bước 2.1 (Blueprint): Lightweight FinTech metadata extraction (ticker, year) for pre-filtering."""
    meta: Dict[str, str] = {}
    q_upper = (question or "").upper()

    for ticker in known_tickers:
        t = (ticker or "").strip().upper()
        if t and re.search(rf"\b{re.escape(t)}\b", q_upper):
            meta["ticker"] = t
            break

    # Also match common Vietnamese company names for VN30 demo
    if "ticker" not in meta:
        aliases = {"VINAMILK": "VNM", "THẾ GIỚI DI ĐỘNG": "MWG", "BÁCH HÓA XANH": "MWG", "ĐIỆN MÁY XANH": "MWG"}
        for alias, ticker in aliases.items():
            if alias in q_upper and ticker in known_tickers:
                meta["ticker"] = ticker
                break

    years = YEAR_RE.findall(question or "")
    if len(set(years)) == 1:
        # Only filter by year when the question targets a single year (keep multi-year comparison open)
        meta["year"] = years[0]
    return meta


class MixRAGChatbot:
    """Interactive single-query MixRAG chatbot orchestrating Module 1, Module 2, and Module 3."""

    def __init__(
        self,
        documents_path: str,
        embedding_corpus_path: str,
        bm25_corpus_path: str,
        config: Optional[Dict[str, Any]] = None,
        client=None,
        auto_build_corpus: bool = True,
        resolve_coref: bool = False,
    ):
        self.config = {**CONFIG, **(config or {})}
        self.documents_path = Path(documents_path)
        self.embedding_corpus_path = Path(embedding_corpus_path)
        self.bm25_corpus_path = Path(bm25_corpus_path)
        self.client = client or get_llm_client(self.config)

        self.documents: List[Dict[str, Any]] = read_json_file(str(self.documents_path))
        self.doc_map: Dict[str, Dict[str, Any]] = {d["uid"]: d for d in self.documents}

        if self.embedding_corpus_path.exists() and self.bm25_corpus_path.exists():
            self.df_embedding = load_corpus(str(self.embedding_corpus_path))
            self.df_bm25 = load_corpus(str(self.bm25_corpus_path))
        elif auto_build_corpus:
            self.df_embedding, self.df_bm25 = build_dual_corpus(
                documents=self.documents,
                client=self.client,
                corpus_type=4,
                resolve_coref=resolve_coref,
                model_summary=self.config["model_summary"],
                embedding_model=self.config["embedding_model"],
                embedding_provider=self.config["embedding_provider"],
                output_embedding_path=str(self.embedding_corpus_path),
                output_bm25_path=str(self.bm25_corpus_path),
                show_progress=False,
            )
        else:
            raise FileNotFoundError(
                f"Chưa tìm thấy corpus tại {self.embedding_corpus_path} hoặc {self.bm25_corpus_path}."
            )

        self._init_components()

    def _init_components(self):
        self.known_tickers = sorted({
            str((d.get("metadata") or {}).get("ticker", "")).upper()
            for d in self.documents
            if (d.get("metadata") or {}).get("ticker")
        })
        self.retriever = Retriever(
            documents=self.documents,
            df_embedding=self.df_embedding,
            df_bm25=self.df_bm25,
            client=self.client,
            embedding_model=self.config["embedding_model"],
            embedding_provider=self.config["embedding_provider"],
        )
        self.reranker = LLM_reranker(
            model_LLM_reranker=self.config["model_LLM_reranker"],
            client=self.client,
        )
        self.qa = QA_module(
            use_calculator=self.config["use_calculator"],
            model_RECAP_qa=self.config["model_RECAP_qa"],
            client=self.client,
            lang=self.config.get("lang", "vi"),
        )

    def ingest_pdf(
        self,
        pdf_path: str,
        ticker: Optional[str] = None,
        year: Optional[str] = None,
        company: Optional[str] = None,
        resolve_coref: bool = False,
        persist: bool = True,
    ) -> Dict[str, Any]:
        """Parse a new Vietnamese/English PDF financial report and append it to all 3 MixRAG corpora."""
        new_doc = parse_pdf_to_document(pdf_path, ticker=ticker, year=year, company=company)
        df_new_emb, df_new_bm25 = build_dual_corpus(
            documents=[new_doc],
            client=self.client,
            corpus_type=4,
            resolve_coref=resolve_coref,
            model_summary=self.config["model_summary"],
            embedding_model=self.config["embedding_model"],
            embedding_provider=self.config["embedding_provider"],
            show_progress=False,
        )

        # Deduplicate UID if re-uploading same report
        self.documents = [d for d in self.documents if d["uid"] != new_doc["uid"]] + [new_doc]
        self.doc_map[new_doc["uid"]] = new_doc
        self.df_embedding = pd.concat(
            [self.df_embedding[self.df_embedding["document_uid"] != new_doc["uid"]], df_new_emb],
            ignore_index=True,
        )
        self.df_bm25 = pd.concat(
            [self.df_bm25[self.df_bm25["document_uid"] != new_doc["uid"]], df_new_bm25],
            ignore_index=True,
        )

        if persist:
            save_json_file(self.documents, str(self.documents_path))
            self.embedding_corpus_path.parent.mkdir(parents=True, exist_ok=True)
            self.df_embedding.to_pickle(str(self.embedding_corpus_path))
            self.df_bm25.to_pickle(str(self.bm25_corpus_path))

        self._init_components()
        return new_doc

    def ask(
        self,
        question: str,
        top_n_embedding: int = 10,
        top_n_bm25: int = 10,
        use_bm25: bool = True,
        use_reranker: bool = True,
        use_calculator: bool = True,
        use_metadata_filter: bool = True,
    ) -> Dict[str, Any]:
        """Execute full Module 2 + Module 3 online QA pipeline for one user question."""
        t0 = time.perf_counter()

        # Step 2.1: Metadata Pre-filtering
        applied_filter = extract_query_metadata(question, self.known_tickers) if use_metadata_filter else {}

        # Step 2.2: Hybrid Retrieval (BM25 + Dense)
        candidate_uids, related_docs = self.retriever.retrieve_single(
            question=question,
            top_n_embedding=top_n_embedding,
            top_n_bm25=top_n_bm25,
            use_bm25=use_bm25,
            metadata_filter=applied_filter or None,
        )

        # Step 2.3 & 2.4: Dynamic Top-theta Token-Budget Filtering + Recombine
        filtered = filter_chunks(
            [{"question": question, "related_doc": related_docs}],
            max_total_tokens=self.config.get("max_rerank_tokens", 4000),
        )
        recombined_docs = filtered[0]["related_doc"] if filtered else related_docs

        # Step 2.5: LLM-based Reranking -> D*
        if use_reranker and recombined_docs:
            top1_uids = self.reranker.rerank_single(question, recombined_docs)
        else:
            top1_uids = candidate_uids[:1]

        top_uid = top1_uids[0] if top1_uids else ""
        top_doc = self.doc_map.get(top_uid)

        # Step 3: RECAP Multi-Step Reasoning + AST External Calculator
        self.qa.use_calculator = use_calculator
        qa_res = self.qa.answer_single(question, top_doc)

        qa_res.update({
            "applied_filter": applied_filter,
            "candidate_uids": candidate_uids,
            "recombined_docs": recombined_docs,
            "top_doc": top_doc,
            "latency_sec": round(time.perf_counter() - t0, 2),
        })
        return qa_res
