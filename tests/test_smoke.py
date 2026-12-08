"""Offline smoke tests (zero API cost) verifying all core MixRAG FinTech components."""
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pipeline import MixRAGChatbot, extract_query_metadata
from preprocess.corpus_construction import build_dual_corpus
from preprocess.utils import build_path, split_and_filter_passages, unmerge_html_table
from qa.QA_module import QA_module
from utils import cosine_similarity, filter as filter_chunks, tokenize_text


class _MockClient:
    """Deterministic mock OpenAI-compatible client for offline testing."""

    def __init__(self):
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._chat_create))
        self.embeddings = SimpleNamespace(create=self._embed_create)

    def _chat_create(self, model, messages, **kwargs):
        user_msg = messages[-1]["content"]
        if "row and column" in user_msg.lower() or "### table" in user_msg.lower():
            content = json.dumps([
                "FPT Khối Công nghệ -> Dịch vụ CNTT nước ngoài: 6T 2023 Doanh thu 11227 LNTT 1834; 6T 2024 Doanh thu 14573 LNTT 2410.",
                "FPT 6T 2024 -> Doanh thu & LNTT các khối Công nghệ, Viễn thông, Giáo dục."
            ])
        elif "tóm tắt" in user_msg.lower() or "one-sentence summary" in user_msg.lower():
            content = "Bảng kết quả kinh doanh FPT 6 tháng đầu năm 2023 và 2024 theo các khối."
        elif "Document UID:" in user_msg:
            content = '["FPT_2024_6T"]'
        else:
            content = (
                "1. Restate: Tính biên LNTT 6T/2024 của DV CNTT nước ngoài FPT.\n"
                "2. Extract: Doanh thu = 14573, LNTT = 2410, mục tiêu >= 16%.\n"
                "3. Compute: (2410 / 14573) * 100.\n"
                "4. The final answer is <16.54%>\n"
                "5. The complete calculation formula is ##(2410 / 14573) * 100##"
            )
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    def _embed_create(self, input, model):
        text = input[0].lower()
        vec = [
            1.0 if ("fpt" in text or "cntt" in text) else 0.1,
            1.0 if ("vnm" in text or "vinamilk" in text) else 0.1,
            1.0 if ("mwg" in text or "bách hóa" in text) else 0.1,
            1.0 if ("lntt" in text or "biên lợi nhuận" in text or "2410" in text) else 0.2,
        ]
        return SimpleNamespace(data=[SimpleNamespace(embedding=vec)])


def test_safe_eval_and_zero_edge_case():
    qa = QA_module(use_calculator=True, client=_MockClient(), lang="vi")
    assert abs(qa.safe_eval("(2410 / 14573) * 100") - 16.537432) < 1e-4
    assert qa.safe_eval("100 - 100") == 0  # must not be dropped as falsy
    assert qa.safe_eval("__import__('os').system('echo hacked')") == ""  # security check


SAMPLE_DOCS = [
    {
        "uid": "FPT_2024_6T",
        "metadata": {"ticker": "FPT", "company": "FPT", "year": "2024", "quarter": "6T", "source_file": "sample.pdf"},
        "paragraphs": [
            "[Trang 4] Tập đoàn FPT ghi nhận tăng trưởng mạnh ở Khối Công nghệ trong 6 tháng đầu năm 2024.",
            "[Trang 4] Tập đoàn FPT đặt mục tiêu biên lợi nhuận trước thuế mảng Dịch vụ CNTT nước ngoài tối thiểu 16%.",
            "[Trang 5] Xem bảng dưới.",
            "[Trang 6] Tiền và tương đương tiền của FPT đạt 27.960 tỷ VNĐ vào 30/06/2024.",
        ],
        "tables": [
            "<table><tr><th rowspan='2'>Khối kinh doanh</th><th rowspan='2'>Mảng kinh doanh</th>"
            "<th colspan='2'>6 tháng đầu năm 2023</th><th colspan='2'>6 tháng đầu năm 2024</th></tr>"
            "<tr><th>Doanh thu (tỷ VNĐ)</th><th>LNTT (tỷ VNĐ)</th><th>Doanh thu (tỷ VNĐ)</th><th>LNTT (tỷ VNĐ)</th></tr>"
            "<tr><td rowspan='2'>Khối Công nghệ</td><td>Dịch vụ CNTT nước ngoài</td><td>11227</td><td>1834</td><td>14573</td><td>2410</td></tr>"
            "<tr><td>Dịch vụ CNTT trong nước</td><td>3150</td><td>215</td><td>3420</td><td>248</td></tr>"
            "<tr><td>Khối Viễn thông</td><td>Dịch vụ viễn thông</td><td>7410</td><td>1490</td><td>8020</td><td>1685</td></tr>"
            "<tr><td>Khối Giáo dục</td><td>Giáo dục và khác</td><td>2379</td><td>800</td><td>3325</td><td>855</td></tr></table>"
        ],
    }
]


def test_html_unmerge_and_passages():
    fpt = SAMPLE_DOCS[0]
    grid = unmerge_html_table(fpt["tables"][0])
    assert len(grid) == 6 and len(grid[0]) == 6
    assert build_path([grid[0], grid[1]], 4) == "6 tháng đầu năm 2024 -> Doanh thu (tỷ VNĐ)"
    assert build_path([grid[0], grid[1]], 5) == "6 tháng đầu năm 2024 -> LNTT (tỷ VNĐ)"

    sents = split_and_filter_passages(fpt["paragraphs"], min_words=5)
    assert all("Xem bảng dưới" not in s for s in sents)
    assert len(sents) >= 3


def test_dual_corpus_and_end_to_end_chatbot(tmp_path=None):
    mock_client = _MockClient()

    tmp_ctx = tempfile.TemporaryDirectory() if tmp_path is None else None
    work_dir = Path(tmp_ctx.name) if tmp_ctx else Path(tmp_path)
    try:
        docs_path = work_dir / "docs.json"
        docs_path.write_text(json.dumps(SAMPLE_DOCS, ensure_ascii=False), encoding="utf-8")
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
        assert "việt" in tokenize_text("Việt Nam 2024!")

        meta = extract_query_metadata("Biên LNTT 2024 của FPT là bao nhiêu?", ["FPT", "VNM", "MWG"])
        assert meta == {"ticker": "FPT", "year": "2024"}

        bot = MixRAGChatbot(
            documents_path=str(docs_path),
            embedding_corpus_path=str(emb_path),
            bm25_corpus_path=str(bm25_path),
            config={"api_key": "mock", "lang": "vi", "embedding_provider": "api"},
            client=mock_client,
            auto_build_corpus=False,
        )
        res = bot.ask("Biên LNTT 6T 2024 mảng Dịch vụ CNTT nước ngoài của FPT là bao nhiêu?")
        assert res["document_uid"] == "FPT_2024_6T"
        assert res["used_calculator"] is True
        assert abs(float(res["formula_ans"]) - 16.53743) < 1e-4

        # Token-budget filtering check
        filtered = filter_chunks(
            [{"question": "q", "related_doc": [{"document_uid": "d1", "related_doc_detail": ["a " * 30, "b " * 30]}]}],
            max_total_tokens=40,
        )
        assert len(filtered[0]["related_doc"][0]["related_doc_detail"]) == 1
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    test_safe_eval_and_zero_edge_case()
    test_html_unmerge_and_passages()
    test_dual_corpus_and_end_to_end_chatbot()
    print("ALL SMOKE TESTS PASSED!")
