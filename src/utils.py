import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import tiktoken
from openai import OpenAI

from config import CONFIG

EMBED_TOKEN_LIMIT = 8192
_LOCAL_EMBED_MODELS: Dict[str, Any] = {}
_TOKENIZER_CACHE = None


def _get_tiktoken():
    global _TOKENIZER_CACHE
    if _TOKENIZER_CACHE is None:
        _TOKENIZER_CACHE = tiktoken.get_encoding("cl100k_base")
    return _TOKENIZER_CACHE


def count_tokens(text: str) -> int:
    return len(_get_tiktoken().encode(text or ""))


def tokenize_text(text: str) -> List[str]:
    """Unicode-aware word tokenizer for BM25 (works cleanly for Vietnamese & English without NLTK downloads)."""
    if not text:
        return []
    return re.findall(r"\w+", str(text).lower(), flags=re.UNICODE)


def get_llm_client(config: Optional[Dict[str, Any]] = None) -> OpenAI:
    """Create an OpenAI-compatible client (supports Gemini Free Tier, OpenAI, OpenRouter, Ollama)."""
    cfg = config or CONFIG
    api_key = cfg.get("api_key") or os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY") or os.getenv("GEMINI_API_KEY", "")
    base_url = cfg.get("base_url") or os.getenv("LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/")
    if not api_key:
        raise ValueError(
            "Thiếu API key. Hãy tạo file .env từ .env.example và điền LLM_API_KEY "
            "(lấy miễn phí tại https://aistudio.google.com/apikey)."
        )
    return OpenAI(api_key=api_key, base_url=base_url)


def get_embedding(
    text: str,
    client: Optional[OpenAI] = None,
    model: Optional[str] = None,
    provider: Optional[str] = None,
    max_retries: int = 5,
) -> List[float]:
    """Generate dense vector embedding via OpenAI-compatible API (e.g., Gemini free tier) or local sentence-transformers."""
    embed_provider = provider or CONFIG.get("embedding_provider", "api")
    embed_model = model or CONFIG.get("embedding_model", "gemini-embedding-001")
    clean_text = (text or "").strip() or "empty"

    if embed_provider == "local":
        if embed_model not in _LOCAL_EMBED_MODELS:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError(
                    "Chưa cài `sentence-transformers` cho Embedding local. Hãy chạy:\n"
                    "pip install torch --index-url https://download.pytorch.org/whl/cpu\n"
                    "pip install -U sentence-transformers"
                ) from exc
            _LOCAL_EMBED_MODELS[embed_model] = SentenceTransformer(embed_model)
        vec = _LOCAL_EMBED_MODELS[embed_model].encode(clean_text, normalize_embeddings=True)
        return vec.tolist()

    active_client = client or get_llm_client()
    if "groq.com" in str(getattr(active_client, "base_url", "")).lower():
        raise RuntimeError(
            "Groq API không hỗ trợ endpoint /embeddings. Hãy đổi EMBEDDING_PROVIDER=local "
            "(mặc định dùng intfloat/multilingual-e5-small miễn phí trên máy)."
        )

    encoding = _get_tiktoken()
    tokens = encoding.encode(clean_text)
    if len(tokens) > EMBED_TOKEN_LIMIT:
        tokens = tokens[-(EMBED_TOKEN_LIMIT - 200):]
        clean_text = encoding.decode(tokens)

    delay = 3.0
    last_err: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            resp = active_client.embeddings.create(input=[clean_text], model=embed_model)
            return resp.data[0].embedding
        except Exception as exc:
            last_err = exc
            if attempt < max_retries - 1:
                time.sleep(delay)
                delay = min(delay * 2, 30.0)
    raise RuntimeError(f"Embedding API failed after {max_retries} attempts: {last_err}")


def get_embeddings_batch(
    texts: List[str],
    client: Optional[OpenAI] = None,
    model: Optional[str] = None,
    provider: Optional[str] = None,
    batch_size: int = 64,
    show_progress: bool = False,
) -> List[List[float]]:
    """Batch dense vector embeddings (fast vectorized path for local SentenceTransformer)."""
    if not texts:
        return []
    embed_provider = provider or CONFIG.get("embedding_provider", "api")
    embed_model = model or CONFIG.get("embedding_model", "gemini-embedding-001")
    clean_texts = [(t or "").strip() or "empty" for t in texts]

    if embed_provider == "local":
        if embed_model not in _LOCAL_EMBED_MODELS:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError(
                    "Chưa cài `sentence-transformers` cho Embedding local. Hãy chạy:\n"
                    "pip install torch --index-url https://download.pytorch.org/whl/cpu\n"
                    "pip install -U sentence-transformers"
                ) from exc
            _LOCAL_EMBED_MODELS[embed_model] = SentenceTransformer(embed_model)
        vecs = _LOCAL_EMBED_MODELS[embed_model].encode(
            clean_texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=show_progress,
        )
        return [v.tolist() for v in vecs]

    return [
        get_embedding(c, client=client, model=embed_model, provider=embed_provider)
        for c in clean_texts
    ]


def cosine_similarity(a, b) -> float:
    vec_a = np.asarray(a, dtype=np.float32)
    vec_b = np.asarray(b, dtype=np.float32)
    denom = float(np.linalg.norm(vec_a) * np.linalg.norm(vec_b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / denom)


def adjust_similarity(group: pd.DataFrame) -> pd.DataFrame:
    """Paper Section 4.2 max-pooling: represent each document by its highest-scoring embedding chunk."""
    best_idx = group["similarities"].idxmax()
    return group.loc[[best_idx]]


def adjust_similarity_bm25(group: pd.DataFrame) -> pd.DataFrame:
    """Paper Section 4.2 max-pooling: represent each document by its highest-scoring BM25 chunk."""
    best_idx = group["bm25_scores"].idxmax()
    return group.loc[[best_idx]]


def read_json_file(file_path: str):
    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


def save_json_file(data: Any, file_path: str):
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=4)


def load_data(document_path: str, qa_path: Optional[str] = None):
    documents = read_json_file(document_path)
    qa_dataset = read_json_file(qa_path) if qa_path else []
    return documents, qa_dataset


def load_corpus(corpus_path: str) -> pd.DataFrame:
    df = pd.read_pickle(corpus_path)
    p = Path(corpus_path)
    vec_path = p.with_name(f"{p.stem}_vectors.npy")
    if vec_path.exists():
        df.attrs["emb_matrix_path"] = str(vec_path)
    return df


def load_precomputed_query_embeddings(query_emb_dir: str) -> Dict[str, np.ndarray]:
    """Load precomputed query vectors (queries.jsonl + *_query_embeddings.npy) from extracted CS313_Result."""
    root = Path(query_emb_dir)
    if not root.exists():
        raise FileNotFoundError(f"Query embedding directory not found: {root}")
    mapping: Dict[str, np.ndarray] = {}
    for qfile in sorted(root.rglob("queries.jsonl")):
        npy_files = sorted(qfile.parent.glob("*_query_embeddings.npy"))
        if not npy_files:
            continue
        mat = np.load(npy_files[0])
        for line in qfile.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            idx = int(rec["row_index"])
            text = rec.get("text", "")
            if text and 0 <= idx < len(mat):
                mapping[text] = np.asarray(mat[idx], dtype=np.float32)
    return mapping


def filter(
    doc_list: List[Dict[str, Any]],
    max_chunk_chars: int = 1500,
    max_total_tokens: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Dynamic Top-theta token-budget filtering + Recombine per paper Section 4.2.
    Preserves backward compatibility with filter(output_list) while enforcing context budget.
    """
    token_budget = max_total_tokens or CONFIG.get("max_rerank_tokens", 4000)
    filter_list = []

    for entry in doc_list:
        question = entry["question"]
        related_docs = entry["related_doc"]

        # Flatten chunks with optional score & original doc order to pick top-theta within token budget
        scored_chunks = []
        for doc_idx, doc in enumerate(related_docs):
            uid = doc["document_uid"]
            details = doc.get("related_doc_detail", [])
            scores = doc.get("related_doc_scores")
            for c_idx, chunk in enumerate(details):
                if not chunk or len(chunk) > max_chunk_chars:
                    continue
                score = scores[c_idx] if (scores and c_idx < len(scores)) else -float(doc_idx * 1000 + c_idx)
                scored_chunks.append((score, doc_idx, uid, chunk))

        scored_chunks.sort(key=lambda x: x[0], reverse=True)

        selected_by_uid: Dict[str, List[str]] = {}
        used_tokens = 0
        for _, _, uid, chunk in scored_chunks:
            t_len = count_tokens(chunk)
            if used_tokens + t_len > token_budget and selected_by_uid:
                break
            selected_by_uid.setdefault(uid, []).append(chunk)
            used_tokens += t_len

        # Recombine: preserve candidate document order
        filtered_related_docs = []
        for doc in related_docs:
            uid = doc["document_uid"]
            chunks = selected_by_uid.get(uid, [])
            if chunks:
                filtered_related_docs.append({
                    "document_uid": uid,
                    "related_doc_detail": chunks,
                })

        if filtered_related_docs:
            filter_list.append({
                "question": question,
                "related_doc": filtered_related_docs,
            })

    return filter_list
