# Phân Công Công Việc & Hướng Dẫn Chạy Chi Tiết Cho Nhóm 3 Người (MixRAG — DocLibRAG)

> **Phạm vi dự án:** Tái hiện, đánh giá so sánh và xây dựng Demo Live Chatbot QA Phân tích Tài liệu Tài chính & Bảng phân cấp trên **bộ dữ liệu gốc `DocLibRAG` (tiếng Anh)** theo bài báo *Mixture-of-RAG (arXiv:2504.09554v3)*.

---

## 0. Thiết lập chung cho CẢ 3 NGƯỜI (chạy 1 lần trên từng máy)

Mỗi thành viên tạo **1 Groq API Key miễn phí riêng** tại [console.groq.com/keys](https://console.groq.com/keys) (cả nhóm có **3× hạn mức miễn phí**). Cả 3 người dùng **cùng 1 cặp model** để đảm bảo so sánh công bằng tuyệt đối:
* **LLM (Groq Free Tier):** `openai/gpt-oss-120b` *(hoặc cả nhóm thống nhất đổi sang `openai/gpt-oss-20b` nếu muốn tốc độ gấp đôi)*
* **Embedding (Local miễn phí):** `intfloat/multilingual-e5-small` (`EMBEDDING_PROVIDER=local`)

```powershell
cd d:\Slide_Data_Mining_Nhom7\QA_Chat_Bot\Mixture-of-RAG

python -m pip install -r requirements.txt
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -U sentence-transformers

copy .env.example .env
# Mở .env dán Groq API key (gsk_...) vào dòng LLM_API_KEY

# Kiểm tra môi trường offline (phải báo ALL SMOKE TESTS PASSED!)
python tests/test_smoke.py
```

---

## 1. Kiến trúc Phân công & Luồng Bàn giao (3 Người)

```mermaid
flowchart LR
    P1["Người 1: Dataset & Baseline Owner<br/>• Audit DocLibRAG & tập kiểm thử chung<br/>• Chạy Traditional RAG & General RCL"]
    P2["Người 2: Representation Owner (Mô-đun 1)<br/>• Audit src/preprocess/ & H-RCL<br/>• Build Dual Corpus (.pkl) chuẩn MixRAG"]
    P3["Người 3: Pipeline, Eval & Demo Owner (Mô-đun 2–3)<br/>• Chạy MixRAG Full & 3 cấu hình Ablation<br/>• Tổng hợp bảng, Error Analysis & Demo Streamlit"]

    P1 -->|"Chốt phạm vi test (40 câu / 100 docs)"| P2
    P2 -->|"Bàn giao docrag_hrcl_emb.pkl & docrag_hrcl_bm25.pkl"| P3
    P1 -->|"Bàn giao kết quả Naive RAG & General RCL"| P3
```

> **Tập kiểm thử chuẩn chung của nhóm:** **40 câu hỏi đầu của `DocLibRAG/test_qa.json`** trên **100 tài liệu** lấy từ `DocLibRAG/Documents.json` (dùng `--qa_path DocLibRAG/test_qa.json --qa_limit 40 --limit 100` để tự động gom đủ 100% tài liệu gốc chứa đáp án + tài liệu nhiễu).  
> *(Nếu muốn đánh giá mở rộng trên `DocLibRAG/scalability dataset/documents-280.json`, chỉ cần tăng `--limit 280`.)*

---

## 2. Nhiệm vụ & Lệnh chạy chi tiết từng Thành viên

### 👤 Người 1 — Dataset Audit & Traditional RAG *(Baseline Owner)*

**Công việc:**
1. **Audit dữ liệu `DocLibRAG`:**
   * Kiểm tra schema và thống kê số lượng thực tế của `Documents.json`, `train_qa.json`, `dev_qa.json`, `test_qa.json` và thư mục `scalability dataset/` (`documents-280.json`, `documents-1000.json`...).
   * Xác minh 40 câu đầu của `test_qa.json` đều khớp `document_uid` trong `Documents.json` và phân loại nhóm câu hỏi (chỉ text / chỉ bảng / kết hợp text + bảng + tính toán).
2. **Chạy 2 Baseline đối sánh trên CÙNG model Groq + Embedding với MixRAG:**
   * **Baseline 1 — Traditional RAG (`corpus_type=6`, `--ablation naive`):** Phẳng hóa bảng HTML + văn bản thô, chỉ dùng Dense Retrieval (không BM25, không Reranker, không máy tính ngoài).
   * **Baseline 2 — General RCL (`corpus_type=5`, `--ablation full`):** Tóm tắt hàng/cột phẳng (bỏ tiêu đề phân cấp cha) để chứng minh vai trò của H-RCL.

**Lệnh chạy của Người 1:**
```powershell
# 0. Kiểm tra nhanh thống kê bộ dữ liệu DocLibRAG (lấy số liệu chính xác cho báo cáo)
python -c "import json; [print(f, len(json.load(open(f, encoding='utf-8')))) for f in ['DocLibRAG/Documents.json','DocLibRAG/train_qa.json','DocLibRAG/dev_qa.json','DocLibRAG/test_qa.json']]"

# 1. Baseline Traditional RAG (Naive Flat — nhanh, không tốn LLM lúc indexing)
python src/preprocess/corpus_construction.py `
  --doc_path DocLibRAG/Documents.json `
  --qa_path DocLibRAG/test_qa.json --qa_limit 40 --limit 100 `
  --corpus_type 6 `
  --output_embedding_path src/Corpus/docrag_naive_emb.pkl `
  --output_bm25_path src/Corpus/docrag_naive_bm25.pkl

python src/main.py --limit 40 --ablation naive `
  --embedding_corpus_path src/Corpus/docrag_naive_emb.pkl `
  --bm25_corpus_path src/Corpus/docrag_naive_bm25.pkl `
  --output_dir result/exp_baseline_naive/stage3_output.json

# 2. Baseline General RCL (bỏ tầng phân cấp cha)
python src/preprocess/corpus_construction.py `
  --doc_path DocLibRAG/Documents.json `
  --qa_path DocLibRAG/test_qa.json --qa_limit 40 --limit 100 `
  --corpus_type 5 `
  --output_embedding_path src/Corpus/docrag_general_emb.pkl `
  --output_bm25_path src/Corpus/docrag_general_bm25.pkl

python src/main.py --limit 40 --ablation full `
  --embedding_corpus_path src/Corpus/docrag_general_emb.pkl `
  --bm25_corpus_path src/Corpus/docrag_general_bm25.pkl `
  --output_dir result/exp_general_rcl/stage3_output.json
```

**Sản phẩm bàn giao của Người 1:**
* Báo cáo audit dữ liệu `DocLibRAG` (thống kê số lượng & phân loại 40 câu test).
* 2 thư mục kết quả `result/exp_baseline_naive/` và `result/exp_general_rcl/` (gồm đầy đủ tài liệu truy xuất `stage1/stage2` và chấm điểm `stage3_evaluate_output.json`).

---

### 👤 Người 2 — MixRAG: H-RCL & Dual Corpus Preprocessing *(Representation Owner — Mô-đun 1)*

**Công việc:**
1. **Phân tích & kiểm định mã nguồn `src/preprocess/`:**
   * Đọc hiểu `utils.py` (`unmerge_html_table`, `build_path`, `split_and_filter_passages`, `table_row_column_summary`, `table_summary`) và `corpus_construction.py` (`corpus_type=4`).
2. **Xây dựng Dual Corpus chuẩn MixRAG (`corpus_type=4`) trên đúng 40 câu / 100 tài liệu:**
   * Sinh **`Public Corpus`** (tách câu, loại câu `< 5` từ) dùng chung cho cả 2 kho.
   * Sinh **`Embedding Corpus`** (`docrag_hrcl_emb.pkl`) chứa câu **H-RCL** (bảo toàn đường dẫn phân cấp $P_l, P_t$).
   * Sinh **`BM25 Corpus`** (`docrag_hrcl_bm25.pkl`) chỉ chứa **Table-Level Summary** (1 câu/bảng, bảo toàn trọng số IDF).
3. **Kiểm định chất lượng biểu diễn (*Representation Audit*) & Bàn giao:**
   * Kiểm tra 5–10 bảng HTML mẫu trước và sau biến đổi H-RCL để xác minh giữ đúng quan hệ hàng–cột và tiêu đề cha–con.
   * Gửi 2 file `docrag_hrcl_emb.pkl` và `docrag_hrcl_bm25.pkl` cho Người 3 qua Google Drive nhóm.

**Lệnh chạy của Người 2:**
```powershell
# 1. Build MixRAG Dual Corpus (H-RCL + Table-Level Summary + Public Sentences)
python src/preprocess/corpus_construction.py `
  --doc_path DocLibRAG/Documents.json `
  --qa_path DocLibRAG/test_qa.json --qa_limit 40 --limit 100 `
  --corpus_type 4 `
  --output_embedding_path src/Corpus/docrag_hrcl_emb.pkl `
  --output_bm25_path src/Corpus/docrag_hrcl_bm25.pkl

# 2. Kiểm định nhanh nội dung 2 kho vừa tạo (chụp mẫu đưa vào báo cáo Mô-đun 1)
python -c "import pandas as pd; e=pd.read_pickle('src/Corpus/docrag_hrcl_emb.pkl'); b=pd.read_pickle('src/Corpus/docrag_hrcl_bm25.pkl'); print('Embedding chunks:', len(e), '| BM25 chunks:', len(b)); print(e[e['label'].str.contains('H-RCL')][['document_uid','label','content']].head(5).to_string()); print(b[b['label'].str.contains('Summary')][['document_uid','label','content']].head(5).to_string())"
```

**Sản phẩm bàn giao của Người 2:**
* 2 file Dual Corpus hoàn chỉnh: `src/Corpus/docrag_hrcl_emb.pkl` và `src/Corpus/docrag_hrcl_bm25.pkl`.
* Báo cáo phân tích minh họa cách H-RCL chuyển đổi bảng HTML phân cấp trong `DocLibRAG`.

---

### 👤 Người 3 — MixRAG: Retrieval, RECAP Reasoning, Evaluation & Live Demo *(Pipeline & Experiment Owner — Mô-đun 2 & 3)*

**Công việc:**
1. **Kết nối Dual Corpus từ Người 2 & Chạy MixRAG Full + 3 cấu hình Ablation:**
   * Vận hành `src/retriever/retriever.py`, `src/reranker/LLM_reranker.py`, `src/qa/QA_module.py` (`qa_RECAP.md` + AST `safe_eval`) qua `src/main.py`.
   * Thu kết quả cho 4 cấu hình: **`full`**, **`no_bm25`**, **`no_rerank`**, **`no_calc`**.
2. **Tổng hợp Đánh giá & Phân tích lỗi (*Evaluation & Error Analysis*):**
   * Gom số liệu từ Người 1 (**Traditional RAG**, **General RCL**) và Người 3 (**MixRAG Full & 3 Ablations**) thành bảng so sánh 6 cấu hình (`Stage 1 Recall`, `HiT@1`, `EM`, `F1`), vẽ biểu đồ cột cho slide.
   * Phân tích lỗi (*Error Analysis*): chỉ ra 3–5 câu Traditional RAG sai còn MixRAG đúng (sai hàng/cột, sai số học, thiếu thuyết minh) và các ca MixRAG còn sai.
3. **Chủ trì Demo Live tiếng Anh trên Streamlit (`app.py`):**
   * Nạp trực tiếp `docrag_hrcl_emb.pkl` & `docrag_hrcl_bm25.pkl` lên `app.py`.
   * Demo trực tiếp trước giảng viên: chọn câu hỏi từ dropdown `DocLibRAG/test_qa.json` $\rightarrow$ trình diễn **HiT@1 ✅ / EM ✅ đối chiếu trực tiếp với Ground Truth**, xem bảng HTML phân cấp của $D^*$, xem 5 bước **RECAP** + **AST Calculator**, và bật/tắt trực tiếp công tắc **BM25 / Reranker / Calculator** ở sidebar!

**Lệnh chạy của Người 3:**
```powershell
# 1. MixRAG Đầy đủ (H-RCL + BM25 + LLM Reranker + RECAP + AST Calculator)
python src/main.py --limit 40 --ablation full `
  --embedding_corpus_path src/Corpus/docrag_hrcl_emb.pkl `
  --bm25_corpus_path src/Corpus/docrag_hrcl_bm25.pkl `
  --output_dir result/exp_mixrag_full/stage3_output.json

# 2. Ablation: Tắt BM25 (chỉ dùng Dense H-RCL)
python src/main.py --limit 40 --ablation no_bm25 `
  --embedding_corpus_path src/Corpus/docrag_hrcl_emb.pkl `
  --bm25_corpus_path src/Corpus/docrag_hrcl_bm25.pkl `
  --output_dir result/exp_no_bm25/stage3_output.json

# 3. Ablation: Tắt LLM Reranker
python src/main.py --limit 40 --ablation no_rerank `
  --embedding_corpus_path src/Corpus/docrag_hrcl_emb.pkl `
  --bm25_corpus_path src/Corpus/docrag_hrcl_bm25.pkl `
  --output_dir result/exp_no_rerank/stage3_output.json

# 4. Ablation: Tắt Máy tính ngoài AST Calculator
python src/main.py --limit 40 --ablation no_calc `
  --embedding_corpus_path src/Corpus/docrag_hrcl_emb.pkl `
  --bm25_corpus_path src/Corpus/docrag_hrcl_bm25.pkl `
  --output_dir result/exp_no_calc/stage3_output.json

# 5. Khởi chạy Demo Live DocLibRAG trên Streamlit
python -m streamlit run app.py
```

**Sản phẩm bàn giao của Người 3:**
* 4 thư mục kết quả (`result/exp_mixrag_full/`, `exp_no_bm25/`, `exp_no_rerank/`, `exp_no_calc/`).
* Bảng tổng hợp 6 cấu hình, biểu đồ so sánh, báo cáo **Error Analysis** và màn trình diễn **Streamlit Live Demo**.

---

## 3. Bảng Tổng Hợp Kết Quả Chung (DocLibRAG — 40 câu / 100 tài liệu)

| Cấu hình thí nghiệm | Người chạy | Stage 1 Recall | HiT@1 (%) | EM (%) | F1 (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Traditional RAG** (`corpus_type=6`, `naive`) | Người 1 | ... | ... | ... | ... |
| **General RCL** (`corpus_type=5`, `full`) | Người 1 | ... | ... | ... | ... |
| **MixRAG — Bỏ BM25** (`no_bm25`) | Người 3 | ... | ... | ... | ... |
| **MixRAG — Bỏ LLM Reranker** (`no_rerank`) | Người 3 | ... | ... | ... | ... |
| **MixRAG — Bỏ AST Calculator** (`no_calc`) | Người 3 | ... | ... | ... | ... |
| **MixRAG Đầy đủ (H-RCL Dual Corpus)** (`full`) | Người 3 | ... | ... | ... | ... |

---

## 4. Lưu ý xử lý Rate Limit (429) trên Groq Free Tier
* Nếu bước build 100 tài liệu chạm giới hạn token/phút (TPM) của `openai/gpt-oss-120b`, cả nhóm thống nhất đổi `LLM_MODEL=openai/gpt-oss-20b` trong `.env` (nhanh ~1000 tok/s) hoặc hạ nhẹ xuống `--qa_limit 25 --limit 60` (giữ đồng nhất cho cả 3 người).
