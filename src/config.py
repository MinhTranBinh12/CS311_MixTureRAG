import os
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
PROMPT_DIR = SRC_DIR / "prompt"
DATA_DIR = PROJECT_ROOT / "data"
CORPUS_DIR = SRC_DIR / "Corpus"
RESULT_DIR = PROJECT_ROOT / "result"

load_dotenv(PROJECT_ROOT / ".env")

DEFAULT_LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
DEFAULT_EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")

CONFIG = {
    # Dataset & corpus paths (override via CLI or UI)
    "documents_path": str(PROJECT_ROOT / "DocLibRAG" / "Documents.json"),
    "qa_path": str(PROJECT_ROOT / "DocLibRAG" / "test_qa.json"),
    "output_dir": str(RESULT_DIR / "mixrag_run" / "stage3_output.json"),
    "embedding_corpus_path": str(CORPUS_DIR / "embedding_corpus.pkl"),
    "bm25_corpus_path": str(CORPUS_DIR / "bm25_corpus.pkl"),

    # VN FinTech sample demo defaults
    "vn_documents_path": str(DATA_DIR / "vn_sample_reports.json"),
    "vn_embedding_corpus_path": str(CORPUS_DIR / "vn_embedding_corpus.pkl"),
    "vn_bm25_corpus_path": str(CORPUS_DIR / "vn_bm25_corpus.pkl"),

    # Retrieval & post-retrieval thresholds
    "top_n_embedding": 60,
    "top_n_bm25": 40,
    "max_rerank_tokens": int(os.getenv("MAX_RERANK_TOKENS", "4000")),

    # API & model settings (defaults to Groq Free Tier + local free multilingual embedding)
    "api_key": os.getenv("LLM_API_KEY") or os.getenv("GROQ_API_KEY") or os.getenv("OPENAI_API_KEY") or os.getenv("GEMINI_API_KEY", ""),
    "base_url": os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1"),
    "embedding_provider": os.getenv("EMBEDDING_PROVIDER", "local"),  # "local" (required for Groq) or "api"
    "embedding_model": DEFAULT_EMBEDDING_MODEL,
    "model_summary": os.getenv("SUMMARY_MODEL", DEFAULT_LLM_MODEL),
    "model_RECAP_qa": os.getenv("QA_MODEL", DEFAULT_LLM_MODEL),
    "model_LLM_reranker": os.getenv("RERANK_MODEL", DEFAULT_LLM_MODEL),

    # Behavior flags
    "lang": os.getenv("MIXRAG_LANG", "vi"),
    "debugger_mode": True,
    "use_calculator": True,
    "use_bm25": True,
    "use_reranker": True,
}
