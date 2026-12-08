# Phân Công Công Việc & Hướng Dẫn Chạy Chi Tiết Cho Nhóm 3 Người (MixRAG FinTech QA)

> **Cấu trúc tinh gọn cho nhóm 3 người:** Tái tổ chức từ mô hình 4 vai trò chuẩn (*Baseline*, *Representation*, *Pipeline*, *Experiment & Demo*) thành **3 vai trò khép kín, cân bằng tải và không tắc nghẽn**, bám sát bộ mã nguồn đã chỉnh sửa cho bài toán **Phân tích Báo cáo Tài chính Việt Nam (VN30) + Đánh giá `DocLibRAG`**.

---

## 0. Thiết lập chung cho CẢ 3 NGƯỜI (chạy 1 lần trên máy cá nhân)

Mỗi thành viên tạo **1 Groq API Key miễn phí riêng** tại [console.groq.com/keys](https://console.groq.com/keys) (cả nhóm có **3× hạn mức miễn phí**). Cả 3 người **bắt buộc dùng chung 1 cặp model** để so sánh công bằng:
* **LLM:** `openai/gpt-oss-120b` *(hoặc cả nhóm thống nhất đổi sang `openai/gpt-oss-20b` nếu muốn nhanh hơn)*
* **Embedding (local miễn phí):** `intfloat/multilingual-e5-small` (`EMBEDDING_PROVIDER=local`)

```powershell
cd d:\Slide_Data_Mining_Nhom7\QA_Chat_Bot\Mixture-of-RAG

python -m pip install -r requirements.txt
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -U sentence-transformers

copy .env.example .env
# Mở .env dán Groq API key (gsk_...) vào LLM_API_KEY

# Kiểm tra môi trường offline (phải báo ALL SMOKE TESTS PASSED!)
python tests/test_smoke.py
```

---

## 1. Bảng Phân Công Vai Trò & Luồng Bàn Giao (3 Người)

```mermaid
flowchart LR
    P1["Người 1: Dataset & Baseline Owner<br/>• Audit DocLibRAG + Mở rộng BCTC VN30<br/>• Chạy Traditional RAG & General RCL"]
    P2["Người 2: Representation Owner (Mô-đun 1)<br/>• Audit pdf_parser & H-RCL<br/>• Build Dual Corpus (.pkl) cho DocLibRAG & VN30"]
    P3["Người 3: Pipeline, Eval & Demo Owner (Mô-đun 2–3)<br/>• Chạy MixRAG Full & Ablation<br/>• Tổng hợp bảng so sánh, Error Analysis & Demo Streamlit"]

    P1 -->|"Bàn giao bộ VN30 JSON + Kết quả Baseline"| P2
    P2 -->|"Bàn giao 2 cặp Dual Corpus (.pkl)"| P3
    P1 -->|"Bàn giao kết quả Naive & General RCL"| P3
```

---

## 2. Nhiệm vụ & Lệnh chạy chi tiết từng người

### 👤 Người 1 — Dataset, VN30 BCTC & Traditional RAG *(Baseline Owner)*

**Công việc:**
1. **Audit dữ liệu chuẩn cho cả nhóm:**
   * Kiểm tra schema `DocLibRAG/Documents.json`, `dev_qa.json`, `test_qa.json` (xác minh `document_uid` và đáp án chuẩn). Chốt tập đánh giá chung: **40 câu đầu của `test_qa.json` trên 100 tài liệu** (dùng `--qa_path --qa_limit 40 --limit 100`).
   * **Mở rộng dữ liệu FinTech Việt Nam:** tải thêm **2–3 file PDF BCTC VN30 thật** (bản PDF text-selectable, VD: HPG, VCB, TCB) vào `data/demo_pdfs/`, mở rộng `data/vn_sample_reports.json` & `data/vn_test_qa.json` từ 8 câu mẫu lên **15–20 câu hỏi tài chính** (đủ 3 nhóm: tra 1 ô, tính tăng trưởng/tỷ lệ nhiều ô, kết hợp Thuyết minh + Bảng).
2. **Chạy Traditional RAG (Baseline) & General RCL trên cùng LLM + Embedding với MixRAG:**
   * Đảm bảo flatten văn bản và bảng (`corpus_type=6`), dense retrieval không BM25/Rerank/Calculator (`--ablation naive`), lưu đầy đủ danh sách tài liệu truy xuất và đáp án từng câu trên cả **DocLibRAG** lẫn **VN30**.
   * Chạy thêm **General RCL** (`corpus_type=5`) trên **DocLibRAG** để chứng minh vai trò tiêu đề phân cấp cha–con của H-RCL.

**Lệnh chạy của Người 1:**
```powershell
# 1. Baseline Traditional RAG trên DocLibRAG (40 câu / 100 tài liệu — chạy nhanh, không tốn LLM lúc indexing)
python src/preprocess/corpus_construction.py `
  --doc_path DocLibRAG/Documents.json `
  --qa_path DocLibRAG/test_qa.json --qa_limit 40 --limit 100 `
  --corpus_type 6 `
  --output_embedding_path src/Corpus/docrag_naive_emb.pkl `
  --output_bm25_path src/Corpus/docrag_naive_bm25.pkl

python src/main.py --lang en --limit 40 --ablation naive `
  --embedding_corpus_path src/Corpus/docrag_naive_emb.pkl `
  --bm25_corpus_path src/Corpus/docrag_naive_bm25.pkl `
  --output_dir result/exp_baseline_naive/stage3_output.json

# 2. Baseline General RCL (bỏ tiêu đề cha) trên cùng 40 câu / 100 tài liệu
python src/preprocess/corpus_construction.py `
  --doc_path DocLibRAG/Documents.json `
  --qa_path DocLibRAG/test_qa.json --qa_limit 40 --limit 100 `
  --corpus_type 5 `
  --output_embedding_path src/Corpus/docrag_general_emb.pkl `
  --output_bm25_path src/Corpus/docrag_general_bm25.pkl

python src/main.py --lang en --limit 40 --ablation full `
  --embedding_corpus_path src/Corpus/docrag_general_emb.pkl `
  --bm25_corpus_path src/Corpus/docrag_general_bm25.pkl `
  --output_dir result/exp_general_rcl/stage3_output.json

# 3. Baseline Traditional RAG trên BCTC Việt Nam (VN30)
python src/preprocess/corpus_construction.py `
  --doc_path data/vn_sample_reports.json --corpus_type 6 `
  --output_embedding_path src/Corpus/vn_naive_emb.pkl `
  --output_bm25_path src/Corpus/vn_naive_bm25.pkl

python src/main.py --lang vi --ablation naive `
  --documents_path data/vn_sample_reports.json `
  --qa_path data/vn_test_qa.json `
  --top_n_embedding 3 --top_n_bm25 3 `
  --embedding_corpus_path src/Corpus/vn_naive_emb.pkl `
  --bm25_corpus_path src/Corpus/vn_naive_bm25.pkl `
  --output_dir result/exp_vn_naive/stage3_output.json
```

**Sản phẩm bàn giao của Người 1:**
* Bộ dữ liệu VN30 chuẩn hóa (`data/vn_sample_reports.json`, `data/vn_test_qa.json`, `data/demo_pdfs/`).
* 3 thư mục kết quả Baseline (`result/exp_baseline_naive/`, `result/exp_general_rcl/`, `result/exp_vn_naive/`) chứa đầy đủ `stage1_output.json`, `stage2_output.json`, `stage3_evaluate_output.json`.

---

### 👤 Người 2 — MixRAG: H-RCL, PDF Parsing & Dual Corpus *(Representation Owner — Mô-đun 1)*

**Công việc:**
1. **Phân tích & kiểm định toàn bộ mã nguồn `src/preprocess/`:**
   * Đọc và kiểm tra `pdf_parser.py` (parse PDF BCTC VN30), `utils.py` (`unmerge_html_table`, `build_path`, `split_and_filter_passages`, `table_row_column_summary`, `table_summary`), và `corpus_construction.py` (`corpus_type=4`).
2. **Xây dựng Dual Corpus MixRAG chuẩn (H-RCL + Table-Level Summary + Public Text):**
   * Chạy build **DocLibRAG Dual Corpus** (`docrag_hrcl_emb.pkl`, `docrag_hrcl_bm25.pkl`) cho đúng 40 câu / 100 tài liệu.
   * Chạy build **VN30 Dual Corpus** (`vn_embedding_corpus.pkl`, `vn_bm25_corpus.pkl`, bật `--resolve_coref` để xử lý đại từ tiếng Việt).
3. **Kiểm định chất lượng biểu diễn (*Representation Audit*) & Bàn giao:**
   * In kiểm tra trực tiếp 5–10 mẫu chunk từ file `.pkl`: xác nhận `Embedding Corpus` chứa đúng câu **H-RCL** giữ đủ đường dẫn cha–con ($P_l, P_t$), đơn vị tính và số âm; `BM25 Corpus` chỉ chứa **Table-Level Summary** (không bị lặp từ khóa); `Public Corpus` đã loại câu nhiễu $< 5$ từ.
   * Bàn giao 2 cặp `.pkl` cho Người 3.

**Lệnh chạy của Người 2:**
```powershell
# 1. Build MixRAG Dual Corpus cho DocLibRAG (40 câu / 100 tài liệu)
python src/preprocess/corpus_construction.py `
  --doc_path DocLibRAG/Documents.json `
  --qa_path DocLibRAG/test_qa.json --qa_limit 40 --limit 100 `
  --corpus_type 4 `
  --output_embedding_path src/Corpus/docrag_hrcl_emb.pkl `
  --output_bm25_path src/Corpus/docrag_hrcl_bm25.pkl

# 2. Build MixRAG Dual Corpus cho BCTC Việt Nam VN30 (có giải quyết đồng tham chiếu)
python src/preprocess/corpus_construction.py `
  --doc_path data/vn_sample_reports.json `
  --corpus_type 4 --resolve_coref `
  --output_embedding_path src/Corpus/vn_embedding_corpus.pkl `
  --output_bm25_path src/Corpus/vn_bm25_corpus.pkl

# 3. Script nhanh kiểm tra mẫu đầu ra Dual Corpus (chụp ảnh đưa vào báo cáo)
python -c "import pandas as pd; e=pd.read_pickle('src/Corpus/vn_embedding_corpus.pkl'); b=pd.read_pickle('src/Corpus/vn_bm25_corpus.pkl'); print('=== EMBEDDING (H-RCL) ==='); print(e[['document_uid','label','content']].head(8).to_string()); print('\n=== BM25 (TABLE SUMMARY) ==='); print(b[['document_uid','label','content']].head(8).to_string())"
```

**Sản phẩm bàn giao của Người 2:**
* 2 cặp Dual Corpus hoàn chỉnh (`docrag_hrcl_*.pkl` và `vn_*_corpus.pkl`).
* Báo cáo kiểm định cách **H-RCL + `pdf_parser.py`** biến đổi BCTC thô (kèm ví dụ thật lấy từ `.pkl` cho phần trình bày Mô-đun 1).

---

### 👤 Người 3 — MixRAG: Retrieval, Reasoning, Evaluation & Live Demo *(Pipeline & Experiment Owner — Mô-đun 2 & 3)*

**Công việc:**
1. **Kết nối Corpus từ Người 2 & Vận hành Pipeline MixRAG (`src/retriever/`, `src/reranker/`, `src/qa/`, `src/pipeline.py`):**
   * Kiểm tra hoạt động của **BM25 + Dense Retrieval**, **Metadata Pre-filtering (`ticker`/`year`)**, **Top-$\theta$ + `Recombine`**, **LLM Reranker ($D^*$)**, **RECAP 5 bước** (`qa_RECAP.md` & `qa_RECAP_vi.md`) và **AST Calculator (`safe_eval`)**.
   * Chạy **MixRAG Full** + **3 cấu hình Ablation** (`no_bm25`, `no_rerank`, `no_calc`) trên `DocLibRAG`, và **MixRAG Full (`--lang vi`)** trên tập **BCTC VN30**.
2. **Đánh giá thống nhất & Phân tích lỗi (*Evaluation & Error Analysis*):**
   * Dùng chung `src/evaluate/evaluate.py` tổng hợp số liệu từ Người 1 (**Traditional RAG, General RCL**) và Người 3 (**MixRAG Full & Ablations**) thành bảng so sánh `Stage 1 Recall`, `HiT@1`, `Exact Match (EM)`, `F1`, kèm đo `Latency`.
   * Thực hiện **Error Analysis**: trích xuất 3–5 case tiêu biểu Traditional RAG sai còn MixRAG đúng (nhầm năm/cột, sót thuyết minh, tính nhẩm sai) và 2–3 case MixRAG còn sai (lỗi parse bảng PDF, câu hỏi nhiều bước mơ hồ).
3. **Chủ trì Demo Live trên Streamlit (`app.py`):**
   * Chạy và kiểm thử giao diện demo so sánh trực tiếp: đặt câu hỏi VN30, bật/tắt công tắc Ablation (`BM25`, `Reranker`, `AST Calculator`, `Metadata Filter`) ngay trên sidebar, và demo **Upload PDF BCTC thật** từ thư mục `data/demo_pdfs/` của Người 1.

**Lệnh chạy của Người 3:**
```powershell
# 1. MixRAG Full & 3 Ablation trên DocLibRAG (dùng .pkl từ Người 2)
python src/main.py --lang en --limit 40 --ablation full `
  --embedding_corpus_path src/Corpus/docrag_hrcl_emb.pkl `
  --bm25_corpus_path src/Corpus/docrag_hrcl_bm25.pkl `
  --output_dir result/exp_mixrag_full/stage3_output.json

python src/main.py --lang en --limit 40 --ablation no_bm25 `
  --embedding_corpus_path src/Corpus/docrag_hrcl_emb.pkl `
  --bm25_corpus_path src/Corpus/docrag_hrcl_bm25.pkl `
  --output_dir result/exp_no_bm25/stage3_output.json

python src/main.py --lang en --limit 40 --ablation no_rerank `
  --embedding_corpus_path src/Corpus/docrag_hrcl_emb.pkl `
  --bm25_corpus_path src/Corpus/docrag_hrcl_bm25.pkl `
  --output_dir result/exp_no_rerank/stage3_output.json

python src/main.py --lang en --limit 40 --ablation no_calc `
  --embedding_corpus_path src/Corpus/docrag_hrcl_emb.pkl `
  --bm25_corpus_path src/Corpus/docrag_hrcl_bm25.pkl `
  --output_dir result/exp_no_calc/stage3_output.json

# 2. MixRAG Full trên BCTC Việt Nam (VN30)
python src/main.py --lang vi --ablation full `
  --documents_path data/vn_sample_reports.json `
  --qa_path data/vn_test_qa.json `
  --top_n_embedding 3 --top_n_bm25 3 `
  --embedding_corpus_path src/Corpus/vn_embedding_corpus.pkl `
  --bm25_corpus_path src/Corpus/vn_bm25_corpus.pkl `
  --output_dir result/exp_vn_mixrag/stage3_output.json

# 3. Khởi chạy Demo Live Chatbot BCTC Việt Nam
python -m streamlit run app.py
```

**Sản phẩm bàn giao của Người 3:**
* Toàn bộ kết quả thực nghiệm (`result/exp_mixrag_full/`, `exp_no_*`, `exp_vn_mixrag/`).
* Bảng so sánh 6 cấu hình (DocLibRAG) + bảng so sánh 2 cấu hình (VN30), biểu đồ cột, mục **Error Analysis** và kịch bản **Demo Live Streamlit** hoàn chỉnh.

---

## 3. Bảng Tổng Hợp Kết Quả Chung (Người 3 gom từ Người 1 & Người 3)

| Tập dữ liệu | Cấu hình hệ thống | Người chạy | Stage 1 Recall | HiT@1 (%) | EM (%) | F1 (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **DocLibRAG** *(40 câu / 100 docs)* | Traditional RAG (`corpus_type=6`, `naive`) | Người 1 | ... | ... | ... | ... |
| **DocLibRAG** *(40 câu / 100 docs)* | General RCL (`corpus_type=5`, `full`) | Người 1 | ... | ... | ... | ... |
| **DocLibRAG** *(40 câu / 100 docs)* | MixRAG — Bỏ BM25 (`no_bm25`) | Người 3 | ... | ... | ... | ... |
| **DocLibRAG** *(40 câu / 100 docs)* | MixRAG — Bỏ Reranker (`no_rerank`) | Người 3 | ... | ... | ... | ... |
| **DocLibRAG** *(40 câu / 100 docs)* | MixRAG — Bỏ AST Calculator (`no_calc`) | Người 3 | ... | ... | ... | ... |
| **DocLibRAG** *(40 câu / 100 docs)* | **MixRAG Đầy đủ (H-RCL Dual Corpus)** | Người 3 | ... | ... | ... | ... |
| **VN30 BCTC** *(15–20 câu)* | Traditional RAG VN (`naive`) | Người 1 | ... | ... | ... | ... |
| **VN30 BCTC** *(15–20 câu)* | **MixRAG Đầy đủ VN (`full`)** | Người 3 | ... | ... | ... | ... |

---

## 4. Lưu ý xử lý Rate Limit (429) trên Groq Free Tier
* Nếu bước build 100 tài liệu chạm giới hạn token/phút (TPM) của `openai/gpt-oss-120b`, cả nhóm có thể thống nhất đổi sang `LLM_MODEL=openai/gpt-oss-20b` trong `.env` (nhanh gấp đôi, ~1000 tok/s) hoặc giảm nhẹ xuống `--qa_limit 25 --limit 60` (vẫn đảm bảo cùng tập test cho Người 1, 2, 3).
