import sys
import tempfile
from pathlib import Path

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import CONFIG
from pipeline import MixRAGChatbot

st.set_page_config(page_title="MixRAG FinTech QA Chatbot", page_icon="📊", layout="wide")

st.title("📊 MixRAG — Chatbot QA Phân Tích Báo Cáo Tài Chính Việt Nam")
st.caption(
    "Tái hiện framework Mixture-of-RAG (H-RCL Dual Corpus + BM25 & Dense Hybrid Retrieval + LLM Reranking + RECAP 5 bước & AST Calculator)"
)

SAMPLE_QUESTIONS = [
    "Trong 6 tháng đầu năm 2024, biên lợi nhuận trước thuế mảng Dịch vụ CNTT nước ngoài của FPT đạt bao nhiêu % và có vượt mục tiêu tập đoàn đề ra không?",
    "Doanh thu thuần mảng Xuất khẩu trực tiếp của Vinamilk (VNM) 6 tháng đầu năm 2024 tăng trưởng bao nhiêu % so với cùng kỳ 2023?",
    "Lợi nhuận sau thuế của chuỗi Bách Hóa Xanh (MWG) thay đổi như thế nào từ 6T 2023 sang 6T 2024 và tổng LNST 6T 2024 của MWG hoàn thành bao nhiêu % kế hoạch cả năm?",
]

with st.sidebar:
    st.header("⚙️ Cấu hình Hệ thống")

    dataset_mode = st.radio(
        "Nguồn dữ liệu BCTC",
        ["BCTC Việt Nam mẫu (FPT, VNM, MWG)", "DocLibRAG (Benchmark tiếng Anh)"],
        index=0,
    )
    is_vn = dataset_mode.startswith("BCTC Việt Nam")

    api_key = st.text_input(
        "API Key (Groq Free / Gemini / OpenAI)",
        value=CONFIG.get("api_key", ""),
        type="password",
        help="Lấy Groq API Key miễn phí tại https://console.groq.com/keys (bắt đầu bằng gsk_...)",
    )
    base_url = st.text_input("Base URL (OpenAI-compatible)", value=CONFIG.get("base_url", "https://api.groq.com/openai/v1"))
    llm_model = st.text_input("LLM Model", value=CONFIG.get("model_RECAP_qa", "openai/gpt-oss-120b"))
    emb_provider = st.selectbox("Embedding Provider", ["local", "api"], index=0 if CONFIG.get("embedding_provider", "local") == "local" else 1)
    emb_model = st.text_input("Embedding Model", value=CONFIG.get("embedding_model", "intfloat/multilingual-e5-small"))

    if st.button("🔎 Kiểm tra Model khả dụng của API Key", use_container_width=True):
        try:
            from openai import OpenAI
            c = OpenAI(api_key=api_key.strip(), base_url=base_url.strip())
            models = sorted(m.id for m in c.models.list().data)
            st.session_state["available_models"] = models
        except Exception as exc:
            st.error(f"Không lấy được danh sách model: {exc}")
    if st.session_state.get("available_models"):
        with st.expander(f"📋 Danh sách {len(st.session_state['available_models'])} model khả dụng", expanded=True):
            st.code("\n".join(st.session_state["available_models"]), language="text")

    st.divider()
    st.subheader("🧪 Tùy chọn Ablation (Demo trực tiếp)")
    use_bm25 = st.checkbox("Bật BM25 (Table-Level Corpus)", value=True)
    use_reranker = st.checkbox("Bật LLM Reranker (Chọn D*)", value=True)
    use_calculator = st.checkbox("Bật Máy tính ngoài (AST Calc)", value=True)
    use_meta_filter = st.checkbox("Bật Metadata Pre-filtering (Mã CP/Năm)", value=is_vn)

    init_clicked = st.button("🚀 Khởi tạo / Tải lại MixRAG", use_container_width=True)

    st.divider()
    st.subheader("📄 Nạp thêm PDF BCTC Việt Nam")
    uploaded_pdf = st.file_uploader("Upload file PDF BCTC (text-selectable)", type=["pdf"])
    pdf_ticker = st.text_input("Mã cổ phiếu (VD: HPG, VCB)", value="")
    pdf_year = st.text_input("Năm báo cáo (VD: 2024)", value="2024")
    ingest_clicked = st.button("📥 Parse PDF & Cập nhật 3 Kho", use_container_width=True, disabled=uploaded_pdf is None)


def _get_runtime_config():
    return {
        "api_key": api_key.strip(),
        "base_url": base_url.strip(),
        "model_summary": llm_model.strip(),
        "model_RECAP_qa": llm_model.strip(),
        "model_LLM_reranker": llm_model.strip(),
        "embedding_provider": emb_provider,
        "embedding_model": emb_model.strip(),
        "lang": "vi" if is_vn else "en",
    }


def _load_bot():
    runtime_cfg = _get_runtime_config()
    if is_vn:
        doc_path = CONFIG["vn_documents_path"]
        emb_path = CONFIG["vn_embedding_corpus_path"]
        bm25_path = CONFIG["vn_bm25_corpus_path"]
    else:
        doc_path = CONFIG["documents_path"]
        emb_path = CONFIG["embedding_corpus_path"]
        bm25_path = CONFIG["bm25_corpus_path"]

    return MixRAGChatbot(
        documents_path=doc_path,
        embedding_corpus_path=emb_path,
        bm25_corpus_path=bm25_path,
        config=runtime_cfg,
        auto_build_corpus=is_vn,
        resolve_coref=is_vn,
    )


if init_clicked:
    with st.spinner("Đang khởi tạo 3 kho dữ liệu (Public, BM25, Embedding)... Lần đầu sẽ gọi LLM sinh H-RCL."):
        try:
            st.session_state["bot"] = _load_bot()
            st.session_state["bot_mode"] = dataset_mode
            st.success(f"Đã sẵn sàng! ({len(st.session_state['bot'].documents)} tài liệu trong kho)")
        except Exception as exc:
            st.error(f"Lỗi khởi tạo: {exc}")

if ingest_clicked and uploaded_pdf is not None:
    if "bot" not in st.session_state:
        st.warning("Vui lòng bấm 'Khởi tạo / Tải lại MixRAG' trước khi nạp PDF mới.")
    else:
        with st.spinner("Đang parse PDF (pdfplumber) -> sinh H-RCL & Table Summary -> cập nhật 3 kho..."):
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded_pdf.read())
                    tmp_path = tmp.name
                new_doc = st.session_state["bot"].ingest_pdf(
                    tmp_path,
                    ticker=pdf_ticker or None,
                    year=pdf_year or None,
                    resolve_coref=True,
                )
                st.success(
                    f"Đã nạp {new_doc['uid']} ({len(new_doc['paragraphs'])} đoạn văn, {len(new_doc['tables'])} bảng)!"
                )
            except Exception as exc:
                st.error(f"Lỗi nạp PDF: {exc}")

if "bot" not in st.session_state:
    st.info(
        "👈 Nhập **Gemini API Key miễn phí** (hoặc cấu hình `.env`) rồi bấm **'🚀 Khởi tạo / Tải lại MixRAG'** ở thanh bên trái để bắt đầu demo."
    )

st.subheader("💡 Câu hỏi gợi ý (VN30 — Kết hợp Thuyết minh + Bảng phân cấp)")
cols = st.columns(3)
for idx, sq in enumerate(SAMPLE_QUESTIONS):
    if cols[idx].button(f"Ví dụ {idx + 1}", help=sq, use_container_width=True):
        st.session_state["selected_q"] = sq

question = st.text_area(
    "Nhập câu hỏi phân tích tài chính:",
    value=st.session_state.get("selected_q", SAMPLE_QUESTIONS[0] if is_vn else ""),
    height=90,
)

if st.button("🔍 Phân tích bằng MixRAG", type="primary"):
    if "bot" not in st.session_state:
        try:
            with st.spinner("Đang tự động khởi tạo MixRAG lần đầu..."):
                st.session_state["bot"] = _load_bot()
        except Exception as exc:
            st.error(f"Không thể khởi tạo: {exc}")
            st.stop()

    with st.spinner("Đang chạy Mô-đun 2 (Hybrid Retrieval + LLM Rerank) → Mô-đun 3 (RECAP + Calculator)..."):
        try:
            res = st.session_state["bot"].ask(
                question=question,
                use_bm25=use_bm25,
                use_reranker=use_reranker,
                use_calculator=use_calculator,
                use_metadata_filter=use_meta_filter,
            )
            st.session_state["last_result"] = res
        except Exception as exc:
            st.error(f"Lỗi truy vấn: {exc}")

if "last_result" in st.session_state:
    res = st.session_state["last_result"]
    st.divider()
    st.subheader("✅ Kết quả Phân tích")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Đáp án cuối cùng", str(res["final_answer"]))
    m2.metric("LLM Answer", str(res["direct_answer"] or "—"))
    m3.metric("Calc Answer (AST)", str(res["formula_ans"] if res["formula_ans"] != "" else "Không có phép tính"))
    m4.metric("Thời gian xử lý", f"{res['latency_sec']}s")

    cit = res.get("citation") or {}
    if cit:
        st.caption(
            f"📌 **Nguồn trích dẫn ($D^*$):** `{cit.get('source_file', cit.get('document_uid'))}` "
            f"| Mã CP: `{cit.get('ticker') or 'N/A'}` | Kỳ: `{cit.get('quarter', '')} {cit.get('year', '')}`"
        )

    tab1, tab2, tab3 = st.tabs([
        "🧠 Suy luận 5 bước RECAP (Mô-đun 3)",
        "📄 Bằng chứng tài liệu đích D*",
        "🔎 Chi tiết Truy xuất & Rerank (Mô-đun 2)",
    ])

    with tab1:
        if res.get("formula"):
            st.code(f"Công thức trích xuất: {res['formula']}  ==>  Calc Answer = {res['formula_ans']}", language="python")
        st.markdown(res.get("full_reasoning") or "_Không có nội dung suy luận._")

    with tab2:
        top_doc = res.get("top_doc")
        if top_doc:
            st.markdown("#### Thuyết minh BCTC (`paragraphs`)")
            for p in top_doc.get("paragraphs", []):
                st.write(f"- {p}")
            st.markdown("#### Bảng phân cấp gốc (`tables`)")
            for t_idx, tbl_html in enumerate(top_doc.get("tables", [])):
                st.markdown(f"**Bảng {t_idx + 1}:**")
                st.markdown(tbl_html, unsafe_allow_html=True)
        else:
            st.warning("Không tìm thấy tài liệu đích D*.")

    with tab3:
        st.write("**Metadata Pre-filter đã áp dụng:**", res.get("applied_filter") or "Không áp dụng")
        st.write("**Tập ứng viên $\\mathcal{D}_{\\text{top-}k}$:**", res.get("candidate_uids"))
        st.write("**Các đoạn đã qua Top-$\\theta$ & Recombine đưa vào LLM Reranker:**")
        st.json(res.get("recombined_docs", []))
