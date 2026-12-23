"""Offline smoke tests (zero API cost) verifying all core MixRAG DocLibRAG components."""
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pipeline import MixRAGChatbot
from preprocess.corpus_construction import build_dual_corpus, select_documents
from preprocess.utils import build_path, split_and_filter_passages, unmerge_html_table
from qa.QA_module import QA_module
from utils import cosine_similarity, filter as filter_chunks, tokenize_text

SAMPLE_DOCS = [
    {
        "uid": "doc_jpm_2017",
        "paragraphs": [
            "JPMorgan Chase & Co. maintained strong Basel III regulatory capital ratios in 2017.",
            "The minimum target for Standardized Transitional CET1 ratio is 11.5 percent.",
            "See table.",
            "## Table 0 ##",
        ],
        "tables": [
            "<table><tr><th rowspan='2'>Category</th><th rowspan='2'>Metric</th>"
            "<th colspan='2'>Basel III Standardized</th><th colspan='2'>Basel III Advanced</th></tr>"
            "<tr><th>2017</th><th>2016</th><th>2017</th><th>2016</th></tr>"
            "<tr><td rowspan='2'>Regulatory Capital</td><td>CET1 Capital</td><td>183300</td><td>182967</td><td>183300</td><td>182967</td></tr>"
            "<tr><td>Tier 1 Capital</td><td>208644</td><td>208112</td><td>208644</td><td>208112</td></tr></table>"
        ],
    },
    {
        "uid": "doc_distractor",
        "paragraphs": ["Annual agriculture production across western provinces remained flat in 2018."],
        "tables": ["<table><tr><th>Crop</th><th>2018</th></tr><tr><td>Wheat</td><td>100</td></tr></table>"],
    },
]


class _MockClient:
    """Deterministic mock OpenAI-compatible client for offline testing."""

    def __init__(self):
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._chat_create))
        self.embeddings = SimpleNamespace(create=self._embed_create)

    def _chat_create(self, model, messages, **kwargs):
        user_msg = messages[-1]["content"]
        if "row and column" in user_msg.lower() or "### table" in user_msg.lower():
            content = json.dumps([
                "Table shows Regulatory Capital -> CET1 Capital under Basel III Standardized (2017: 183300, 2016: 182967).",
                "Table shows Basel III Standardized 2017 for CET1 Capital and Tier 1 Capital.",
            ])
        elif "one-sentence summary" in user_msg.lower():
            content = "Table summarizes JPMorgan Basel III Standardized and Advanced capital metrics for 2016 and 2017."
        elif "Document UID:" in user_msg:
            content = '["doc_jpm_2017"]'
        else:
            content = (
                "1. Restate: Compute the 2017 increase in CET1 capital.\n"
                "2. Extract: 2017 = 183300, 2016 = 182967.\n"
                "3. Compute: 183300 - 182967 = 333.\n"
                "4. The final answer is <333>\n"
                "5. The complete calculation formula is ##183300 - 182967##"
            )
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    def _embed_create(self, input, model):
        text = input[0].lower()
        vec = [
            1.0 if ("cet1" in text or "jpmorgan" in text or "basel" in text) else 0.1,
            1.0 if ("wheat" in text or "agriculture" in text) else 0.1,
            1.0 if ("2017" in text or "capital" in text) else 0.2,
        ]
        return SimpleNamespace(data=[SimpleNamespace(embedding=vec)])


def test_safe_eval_and_zero_edge_case():
    qa = QA_module(use_calculator=True, client=_MockClient())
    assert qa.safe_eval("183300 - 182967") == 333
    assert qa.safe_eval("100 - 100") == 0  # must not be dropped as falsy
    assert qa.safe_eval("__import__('os').system('echo hacked')") == ""  # blocks injection


def test_html_unmerge_and_passages():
    jpm = SAMPLE_DOCS[0]
    grid = unmerge_html_table(jpm["tables"][0])
    assert len(grid) == 4 and len(grid[0]) == 6
    assert build_path([grid[0], grid[1]], 2) == "Basel III Standardized -> 2017"
    assert build_path([grid[0], grid[1]], 5) == "Basel III Advanced -> 2016"

    sents = split_and_filter_passages(jpm["paragraphs"], min_words=5)
    assert all("See table" not in s and "## Table" not in s for s in sents)
    assert len(sents) == 2


def test_dual_corpus_and_end_to_end_chatbot(tmp_path=None):
    mock_client = _MockClient()
    tmp_ctx = tempfile.TemporaryDirectory() if tmp_path is None else None
    work_dir = Path(tmp_ctx.name) if tmp_ctx else Path(tmp_path)
    try:
        docs_path = work_dir / "docs.json"
        qa_path = work_dir / "qa.json"
        docs_path.write_text(json.dumps(SAMPLE_DOCS), encoding="utf-8")
        qa_path.write_text(json.dumps([{"question": "q", "answer": 333, "document_uid": "doc_jpm_2017"}]), encoding="utf-8")

        selected = select_documents(SAMPLE_DOCS, limit=2, qa_path=str(qa_path), qa_limit=1)
        assert selected[0]["uid"] == "doc_jpm_2017" and len(selected) == 2

        emb_path = work_dir / "emb.pkl"
        bm25_path = work_dir / "bm25.pkl"
        df_emb, df_bm25 = build_dual_corpus(
            documents=SAMPLE_DOCS,
            client=mock_client,
            corpus_type=4,
            embedding_provider="api",
            output_embedding_path=str(emb_path),
            output_bm25_path=str(bm25_path),
            show_progress=False,
        )
        assert any("(H-RCL)" in lbl for lbl in df_emb["label"])
        assert all("(H-RCL)" not in lbl for lbl in df_bm25["label"])
        assert any("(Summary)" in lbl for lbl in df_bm25["label"])

        assert abs(cosine_similarity([1, 0], [1, 0]) - 1.0) < 1e-6
        assert "basel" in tokenize_text("Basel III 2017!")

        bot = MixRAGChatbot(
            documents_path=str(docs_path),
            embedding_corpus_path=str(emb_path),
            bm25_corpus_path=str(bm25_path),
            config={"api_key": "mock", "embedding_provider": "api"},
            client=mock_client,
            auto_build_corpus=False,
        )
        res = bot.ask("What was the 2017 increase in Basel III Standardized CET1 capital for JPMorgan?")
        assert res["document_uid"] == "doc_jpm_2017"
        assert res["used_calculator"] is True
        assert res["formula_ans"] == 333

        filtered = filter_chunks(
            [{"question": "q", "related_doc": [{"document_uid": "d1", "related_doc_detail": ["a " * 30, "b " * 30]}]}],
            max_total_tokens=40,
        )
        assert len(filtered[0]["related_doc"][0]["related_doc_detail"]) == 1

        # Verify Stage 3 checkpoint resume skips already-saved questions without calling LLM
        ckpt_path = work_dir / "stage3_ckpt.json"
        ckpt_path.write_text(
            json.dumps([{"question": "q", "document_uid": "doc_jpm_2017", "direct_answer": "333", "formula_ans": 333, "formula": "1+1", "predict_answer": 333, "true_answer": 333}]),
            encoding="utf-8",
        )
        qa_resume = QA_module(dev_doc_path=str(docs_path), dev_qa_path=str(qa_path), client=None)
        resumed = qa_resume.run_QA([{"question": "q", "related_top1": ["doc_jpm_2017"]}], checkpoint_path=str(ckpt_path), resume=True)
        assert len(resumed) == 1 and resumed[0]["predict_answer"] == 333

        from evaluate_cs313 import _extract_trad_answer
        assert _extract_trad_answer({"answer": ["116,426.7"], "scale": "million"}) == "116,426.7"
        assert _extract_trad_answer({"answer": ["2,114", "2,093"]}) == "2,114, 2,093"
        assert _extract_trad_answer(None) == ""

        # Verify companion .npy embedding loading in load_corpus + Retriever
        import numpy as np
        import pandas as pd
        from retriever.retriever import Retriever
        from utils import load_corpus

        npy_emb_pkl = work_dir / "compact_emb.pkl"
        npy_emb_vec = work_dir / "compact_emb_vectors.npy"
        pd.DataFrame([{"document_uid": "doc_jpm_2017", "content": "Basel III 2017", "label": "Table 0"}]).to_pickle(npy_emb_pkl)
        np.save(npy_emb_vec, np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32))
        df_loaded = load_corpus(str(npy_emb_pkl))
        assert df_loaded.attrs.get("emb_matrix_path") == str(npy_emb_vec)
        from utils import load_precomputed_query_embeddings
        qdir = work_dir / "qemb" / "test-questions"
        qdir.mkdir(parents=True)
        (qdir / "queries.jsonl").write_text(json.dumps({"question_uid": "q1", "row_index": 0, "text": "Basel III?"}) + "\n", encoding="utf-8")
        np.save(qdir / "test_query_embeddings.npy", np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32))
        qmap = load_precomputed_query_embeddings(str(work_dir / "qemb"))
        ret = Retriever(SAMPLE_DOCS, df_loaded, df_bm25, client=None, precomputed_query_embeddings=qmap)
        assert ret._emb_matrix.shape == (1, 4)
        uids, _ = ret.retrieve_single("Basel III?", top_n_embedding=1, top_n_bm25=1, use_bm25=False)
        assert uids == ["doc_jpm_2017"]
        # Release Windows mmap file handle before TemporaryDirectory cleanup
        if hasattr(ret._emb_matrix, "_mmap") and ret._emb_matrix._mmap is not None:
            ret._emb_matrix._mmap.close()
        del ret
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    test_safe_eval_and_zero_edge_case()
    test_html_unmerge_and_passages()
    test_dual_corpus_and_end_to_end_chatbot()
    print("ALL SMOKE TESTS PASSED!")
