import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import CONFIG
from preprocess.corpus_construction import build_dual_corpus
from qa.QA_module import QA_module
from reranker.LLM_reranker import LLM_reranker
from retriever.retriever import Retriever
from utils import filter as filter_chunks, get_llm_client, load_corpus, read_json_file


class MixRAGChatbot:
    """Interactive single-query MixRAG pipeline over DocLibRAG (Module 1 -> Module 2 -> Module 3)."""

    def __init__(
        self,
        documents_path: str,
        embedding_corpus_path: str,
        bm25_corpus_path: str,
        config: Optional[Dict[str, Any]] = None,
        client=None,
        auto_build_corpus: bool = False,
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
                model_summary=self.config["model_summary"],
                embedding_model=self.config["embedding_model"],
                embedding_provider=self.config["embedding_provider"],
                output_embedding_path=str(self.embedding_corpus_path),
                output_bm25_path=str(self.bm25_corpus_path),
                show_progress=False,
            )
        else:
            raise FileNotFoundError(
                f"Prebuilt corpus not found at:\n- {self.embedding_corpus_path}\n- {self.bm25_corpus_path}\n"
                "Please build the DocLibRAG corpus first using src/preprocess/corpus_construction.py."
            )

        self.indexed_uids = set(self.df_embedding["document_uid"].unique().tolist()) if not self.df_embedding.empty else set()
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
            prompt_file="qa_RECAP.md",
        )

    def ask(
        self,
        question: str,
        top_n_embedding: int = 30,
        top_n_bm25: int = 20,
        use_bm25: bool = True,
        use_reranker: bool = True,
        use_calculator: bool = True,
        memory_context: str = "",
        retrieval_query: Optional[str] = None,
        reuse_doc_uid: Optional[str] = None,
        min_dense_score: float = 0.0,
    ) -> Dict[str, Any]:
        """Run Stage 1 (Hybrid Retrieval) -> Stage 2 (Top-theta + Recombine + LLM Rerank) -> Stage 3 (RECAP + AST Calc)."""
        t0 = time.perf_counter()
        effective_query = (retrieval_query or question).strip()
        reused_doc = False
        max_dense_score = 1.0
        candidate_uids: List[str] = []
        recombined_docs: List[Dict[str, Any]] = []

        if reuse_doc_uid and reuse_doc_uid in self.doc_map:
            top_uid = reuse_doc_uid
            top_doc = self.doc_map[top_uid]
            candidate_uids = [top_uid]
            reused_doc = True
        else:
            candidate_uids, related_docs = self.retriever.retrieve_single(
                question=effective_query,
                top_n_embedding=top_n_embedding,
                top_n_bm25=top_n_bm25,
                use_bm25=use_bm25,
            )
            max_dense_score = float(getattr(self.retriever, "last_max_dense_score", 0.0))

            if min_dense_score > 0.0 and max_dense_score < min_dense_score:
                return {
                    "question": question,
                    "document_uid": "",
                    "direct_answer": "",
                    "formula": "",
                    "formula_ans": "",
                    "final_answer": (
                        "Sorry, I cannot answer this question because I could not find sufficient "
                        "evidence in the financial knowledge base."
                    ),
                    "used_calculator": False,
                    "abstained": True,
                    "reused_doc": False,
                    "max_dense_score": round(max_dense_score, 4),
                    "full_reasoning": (
                        f"Evidence Guard triggered: max dense cosine similarity = {max_dense_score:.4f} "
                        f"< threshold {min_dense_score:.2f}. Skipping Stage 2/3 to prevent hallucination."
                    ),
                    "candidate_uids": candidate_uids[:10],
                    "recombined_docs": [],
                    "top_doc": None,
                    "latency_sec": round(time.perf_counter() - t0, 2),
                }

            filtered = filter_chunks(
                [{"question": effective_query, "related_doc": related_docs}],
                max_total_tokens=self.config.get("max_rerank_tokens", 4000),
            )
            recombined_docs = filtered[0]["related_doc"] if filtered else related_docs

            if use_reranker and recombined_docs:
                top1_uids = self.reranker.rerank_single(effective_query, recombined_docs)
            else:
                top1_uids = candidate_uids[:1]

            top_uid = top1_uids[0] if top1_uids else ""
            top_doc = self.doc_map.get(top_uid)

        self.qa.use_calculator = use_calculator
        qa_res = self.qa.answer_single(effective_query, top_doc, memory_context=memory_context)

        qa_res.update({
            "question": question,
            "abstained": False,
            "reused_doc": reused_doc,
            "max_dense_score": round(max_dense_score, 4),
            "candidate_uids": candidate_uids,
            "recombined_docs": recombined_docs,
            "top_doc": top_doc,
            "latency_sec": round(time.perf_counter() - t0, 2),
        })
        return qa_res
