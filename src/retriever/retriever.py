import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

SRC_DIR = Path(__file__).resolve().parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import CONFIG
from utils import (
    adjust_similarity,
    adjust_similarity_bm25,
    cosine_similarity,
    get_embedding,
    tokenize_text,
)


class Retriever:
    def __init__(
        self,
        documents: List[Dict[str, Any]],
        df_embedding: pd.DataFrame,
        df_bm25: pd.DataFrame,
        client=None,
        embedding_model: Optional[str] = None,
        embedding_provider: Optional[str] = None,
        precomputed_query_embeddings: Optional[Dict[str, np.ndarray]] = None,
    ):
        """Initialize Retriever with documents, dense embeddings (pandas+numpy), and BM25 index."""
        self.documents = documents
        self.df_embedding = df_embedding.reset_index(drop=True)
        # Drop redundant vector column from BM25 dataframe if present to save RAM
        if "ada_v2" in df_bm25.columns:
            df_bm25 = df_bm25.drop(columns=["ada_v2"])
        self.df_bm25 = df_bm25.reset_index(drop=True)
        self.uid_mapping_doc = {doc["uid"]: doc for doc in documents}
        self.client = client
        self.embedding_model = embedding_model or CONFIG.get("embedding_model")
        self.embedding_provider = embedding_provider or CONFIG.get("embedding_provider")
        self.precomputed_query_embeddings = precomputed_query_embeddings or {}

        # Pre-stack normalized embedding matrix for fast vectorized cosine similarity
        # shortcut: in-memory numpy matrix scan (~2k docs), upgrade to FAISS/Chroma when >50k chunks
        vec_path = self.df_embedding.attrs.get("emb_matrix_path") if not self.df_embedding.empty else None
        if vec_path and Path(vec_path).exists():
            mat = np.load(vec_path, mmap_mode="r")
            if mat.ndim == 2 and len(mat) > 0 and abs(float(np.linalg.norm(mat[0])) - 1.0) < 1e-3:
                self._emb_matrix = mat
            else:
                arr = np.asarray(mat, dtype=np.float32)
                norms = np.linalg.norm(arr, axis=1, keepdims=True)
                norms[norms == 0.0] = 1.0
                self._emb_matrix = arr / norms
        elif not self.df_embedding.empty and "ada_v2" in self.df_embedding.columns:
            mat = np.vstack([np.asarray(v, dtype=np.float32) for v in self.df_embedding["ada_v2"].tolist()])
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            norms[norms == 0.0] = 1.0
            self._emb_matrix = mat / norms
        else:
            self._emb_matrix = np.empty((0, 0), dtype=np.float32)

        if not self.df_bm25.empty:
            if "tokenized_content" not in self.df_bm25.columns:
                self.df_bm25["tokenized_content"] = self.df_bm25["content"].apply(tokenize_text)
            self.bm25 = BM25Okapi(self.df_bm25["tokenized_content"].tolist())
        else:
            self.bm25 = None

    def _build_mask(self, df: pd.DataFrame, metadata_filter: Optional[Dict[str, str]]) -> Optional[np.ndarray]:
        if not metadata_filter or df.empty:
            return None
        mask = np.ones(len(df), dtype=bool)
        applied = False
        for key, val in metadata_filter.items():
            if val and key in df.columns:
                col_vals = df[key].astype(str).str.upper()
                cand = mask & (col_vals == str(val).upper())
                if cand.any():
                    mask = cand
                    applied = True
        return mask if applied else None

    def embedding_retriever(
        self,
        questions: List[str],
        top_n_embedding: int = 60,
        metadata_filter: Optional[Dict[str, str]] = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Retrieve top documents and chunks using dense embedding cosine similarity."""
        all_doc, all_chunk = [], []
        for q in questions:
            chunk, doc = self._search_docs_by_embedding(q, top_n_embedding, metadata_filter=metadata_filter)
            all_doc.append(doc)
            all_chunk.append(chunk)

        doc_result = pd.concat(all_doc, ignore_index=True) if len(all_doc) > 1 else all_doc[0]
        chunk_result = pd.concat(all_chunk, ignore_index=True) if len(all_chunk) > 1 else all_chunk[0]

        if len(all_doc) > 1 and not doc_result.empty:
            doc_result = doc_result.sort_values("similarities", ascending=False)
            doc_result = doc_result.drop_duplicates(subset=["document_uid"], keep="first").head(top_n_embedding)

        return doc_result, chunk_result

    def _search_docs_by_embedding(
        self,
        query: str,
        top_n_embedding: int,
        metadata_filter: Optional[Dict[str, str]] = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        if self.df_embedding.empty or self._emb_matrix.size == 0:
            empty = pd.DataFrame(columns=["document_uid", "content", "similarities"])
            return empty, empty

        if query in self.precomputed_query_embeddings:
            query_emb = np.asarray(self.precomputed_query_embeddings[query], dtype=np.float32)
        else:
            query_emb = np.asarray(
                get_embedding(
                    query,
                    client=self.client,
                    model=self.embedding_model,
                    provider=self.embedding_provider,
                ),
                dtype=np.float32,
            )
        q_norm = float(np.linalg.norm(query_emb))
        if q_norm > 0.0:
            query_emb = query_emb / q_norm

        mask = self._build_mask(self.df_embedding, metadata_filter)
        if mask is not None:
            df = self.df_embedding.loc[mask].copy()
            sims = self._emb_matrix[mask] @ query_emb
        else:
            df = self.df_embedding.copy()
            sims = self._emb_matrix @ query_emb

        df["similarities"] = sims
        top_chunks = df.sort_values("similarities", ascending=False).head(top_n_embedding * 3)
        top_docs = top_chunks.drop_duplicates(subset=["document_uid"], keep="first").head(top_n_embedding)
        return top_chunks, top_docs

    def bm25_retriever(
        self,
        questions: List[str],
        top_n_bm25: int = 40,
        metadata_filter: Optional[Dict[str, str]] = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Retrieve top documents and chunks using BM25 lexical scores."""
        all_doc, all_chunk = [], []
        for q in questions:
            chunk, doc = self._search_docs_bm25(q, top_n_bm25, metadata_filter=metadata_filter)
            all_doc.append(doc)
            all_chunk.append(chunk)

        doc_result = pd.concat(all_doc, ignore_index=True) if len(all_doc) > 1 else all_doc[0]
        chunk_result = pd.concat(all_chunk, ignore_index=True) if len(all_chunk) > 1 else all_chunk[0]

        if len(all_doc) > 1 and not doc_result.empty:
            doc_result = doc_result.sort_values("bm25_scores", ascending=False)
            doc_result = doc_result.drop_duplicates(subset=["document_uid"], keep="first").head(top_n_bm25)

        return doc_result, chunk_result

    def _search_docs_bm25(
        self,
        query: str,
        top_n_bm25: int,
        metadata_filter: Optional[Dict[str, str]] = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        if self.df_bm25.empty or self.bm25 is None:
            empty = pd.DataFrame(columns=["document_uid", "content", "bm25_scores"])
            return empty, empty

        tokenized_query = tokenize_text(query)
        scores = np.asarray(self.bm25.get_scores(tokenized_query), dtype=np.float32)

        mask = self._build_mask(self.df_bm25, metadata_filter)
        if mask is not None:
            df = self.df_bm25.loc[mask].copy()
            df["bm25_scores"] = scores[mask]
        else:
            df = self.df_bm25.copy()
            df["bm25_scores"] = scores

        top_chunks = df.sort_values("bm25_scores", ascending=False).head(top_n_bm25 * 3)
        top_docs = top_chunks.drop_duplicates(subset=["document_uid"], keep="first").head(top_n_bm25)
        return top_chunks, top_docs

    def ensembel_docs(self, embedding_uids: List[str], bm25_uids: List[str]):
        """Ensemble UIDs from embedding and BM25 retrievals (order-preserving deduplication)."""
        if not bm25_uids:
            merged_uids = list(dict.fromkeys(embedding_uids))
        else:
            merged_uids = list(dict.fromkeys(list(embedding_uids) + list(bm25_uids)))

        merged_docs = [self.uid_mapping_doc[uid] for uid in merged_uids if uid in self.uid_mapping_doc]
        return merged_uids, merged_docs, len(merged_uids)

    def retrieve_single(
        self,
        question: str,
        top_n_embedding: int = 10,
        top_n_bm25: int = 10,
        use_bm25: bool = True,
        metadata_filter: Optional[Dict[str, str]] = None,
    ) -> Tuple[List[str], List[Dict[str, Any]]]:
        """Run Stage 1 ensemble retrieval for a single question and return Recombine-ready candidates."""
        df_doc_emb, df_chunks_emb = self.embedding_retriever(
            [question], top_n_embedding=top_n_embedding, metadata_filter=metadata_filter
        )
        emb_uids = df_doc_emb["document_uid"].tolist() if not df_doc_emb.empty else []

        self.last_max_dense_score = float(df_chunks_emb["similarities"].max()) if not df_chunks_emb.empty else 0.0
        if use_bm25:
            df_doc_bm25, df_chunks_bm25 = self.bm25_retriever(
                [question], top_n_bm25=top_n_bm25, metadata_filter=metadata_filter
            )
            bm25_uids = df_doc_bm25["document_uid"].tolist() if not df_doc_bm25.empty else []
            self.last_max_bm25_score = float(df_chunks_bm25["bm25_scores"].max()) if not df_chunks_bm25.empty else 0.0
        else:
            df_chunks_bm25 = pd.DataFrame(columns=["document_uid", "content", "bm25_scores"])
            bm25_uids = []
            self.last_max_bm25_score = 0.0

        related_uids, _, _ = self.ensembel_docs(emb_uids, bm25_uids)

        # Normalize per-retriever chunk scores to [0, 1] so Top-theta sorting combines both cleanly
        chunk_frames = []
        if not df_chunks_emb.empty:
            c_emb = df_chunks_emb[["document_uid", "content", "similarities"]].copy()
            c_emb["score"] = c_emb["similarities"].astype(float)
            chunk_frames.append(c_emb[["document_uid", "content", "score"]])
        if use_bm25 and not df_chunks_bm25.empty:
            c_bm25 = df_chunks_bm25[["document_uid", "content", "bm25_scores"]].copy()
            max_b = float(c_bm25["bm25_scores"].max()) or 1.0
            c_bm25["score"] = c_bm25["bm25_scores"].astype(float) / max_b
            chunk_frames.append(c_bm25[["document_uid", "content", "score"]])

        if chunk_frames:
            df_all = pd.concat(chunk_frames, ignore_index=True)
            df_all = df_all.sort_values("score", ascending=False).drop_duplicates(subset=["document_uid", "content"])
        else:
            df_all = pd.DataFrame(columns=["document_uid", "content", "score"])

        related_docs = []
        for uid in related_uids:
            sub = df_all[df_all["document_uid"] == uid]
            related_docs.append({
                "document_uid": uid,
                "related_doc_detail": sub["content"].tolist(),
                "related_doc_scores": sub["score"].tolist(),
            })

        return related_uids, related_docs
