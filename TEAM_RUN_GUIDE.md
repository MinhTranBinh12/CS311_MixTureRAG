# Kế Hoạch Triển Khai, Pipeline Tổng Thể & Phân Công 3 Người (Dựa Trên Kết Quả `CS313_Result`)

> **Phạm vi dự án:** Tái hiện, đánh giá đối chứng và xây dựng **Demo 2 Tab (Offline Side-by-Side + Live Query)** cho framework **Mixture-of-RAG (MixRAG, arXiv:2504.09554v3)** trên quy mô đầy đủ **`DocLibRAG` (2,178 tài liệu / 976 câu `dev+test`)** và bộ mở rộng **`TAT-QA` (1,663 câu `test`)**, **tái sử dụng toàn bộ sản phẩm đã chạy sẵn trong [`CS313_Result/`](CS313_Result/)** để giảm chi phí call API về **\$0** cho toàn bộ phần thực nghiệm.

---

## 1. Pipeline Tổng Thể Quá Trình Xây Dựng ("Train" / Indexing), Đánh Giá & Demo

> **Lưu ý kỹ thuật:** MixRAG là kiến trúc **training-free** (không fine-tune trọng số LLM). Toàn bộ quá trình xây dựng hệ thống gồm **4 giai đoạn nối tiếp** — trong đó **Giai đoạn 1–3 đã hoàn tất sẵn trong `CS313_Result/`**, nhóm chỉ cần **nối dữ liệu, chuẩn hóa đánh giá và chạy Demo (Giai đoạn 4)**.

```mermaid
flowchart TD
    RAW["Bộ dữ liệu gốc\nDocLibRAG (2,178 docs, 976 dev+test QA)\nTAT-QA (1,663 test QA)"]

    subgraph P1["Người 1 — Dataset & Traditional RAG Baseline"]
        B1["Documents-chunks (2).zip + TAT-QA.zip\nChuẩn hóa văn bản & chia chunk phẳng (512 tok, overlap 64)"]
        B2["embedding.zip\nVector phẳng text-embedding-3-large (3,072d)\nDocLibRAG: 18,552 chunks | TAT-QA: 3,970 chunks"]
        B3["results_traditionalRAG.zip\nDense Retrieval + LLM (gpt-4.1, gpt-4.1-mini, qwen2.5-7b)\nDocLibRAG (976 câu) & TAT-QA (1,663 câu)"]
        B1 --> B2 --> B3
    end

    subgraph P2["Người 2 — Mô-đun 1: H-RCL & Dual Corpus"]
        H1["Tiền xử lý bảng HTML phân cấp (unmerge + build_path Eq. 4)\nTách câu văn bản (Public Corpus) + H-RCL + Table-Level Summary"]
        H2["HRCL_Corpus_Full.zip (DocLibRAG — 2,178 docs)\n• full_embedding_corpus.pkl (5.44 GB)\n• full_bm25_corpus.pkl (69.3 MB)"]
        H3["TATQA_Corpus_Full.zip (TAT-QA)\n• full_embedding_corpus.pkl (672.7 MB)\n• full_bm25_corpus.pkl (680.7 MB)"]
        H1 --> H2
        H1 --> H3
    end

    subgraph P3["Người 3 — Mô-đun 2–3, Evaluation & Demo 2 Tab"]
        M2["Mô-đun 2 (Stage 2): stage2_output.json\nHybrid BM25 + Dense -> Top-theta -> Recombine -> LLM Reranker\nChọn Top-1 D* (976 câu, HiT@1 = 53.07%)"]
        M3["Mô-đun 3 (Stage 3): stage3_output (1).json & stage3_r_evaluate_output.json\nMở tài liệu gốc D* -> RECAP 5 bước + AST Calculator\n(976 câu, EM = 31.15%; 714/976 có formula_ans)"]
        EV["Unified Evaluation ($0 API)\nChấm đồng nhất 975/976 câu khớp 1-1 + chấm no_calc từ direct_answer"]
        UI["Demo Streamlit 2 Tab (app.py)\n• Tab 1: So sánh Standard RAG vs. MixRAG ($0 API, 975 câu)\n• Tab 2: Live Query trên .pkl local 33 MB + Groq Free"]
        M2 --> M3 --> EV --> UI
    end

    RAW --> B1
    RAW --> H1
    H2 --> M2
    B3 --> EV
```

---

## 2. Phân Công & Bản Đồ File `CS313_Result` Theo Từng Thành Viên

```mermaid
flowchart LR
    N1["Người 1 — Baseline Owner\n• TAT-QA.zip & Documents-chunks (2).zip\n• embedding.zip\n• results_traditionalRAG.zip"]
    N2["Người 2 — Mô-đun 1 Owner\n• HRCL_Corpus_Full.zip (DocLibRAG)\n• TATQA_Corpus_Full.zip (TAT-QA)\n• Vá parser HTML & Audit H-RCL"]
    N3["Người 3 — Mô-đun 2–3 & Demo Owner\n• stage2_output.json (976 câu)\n• stage3_output (1).json (809 câu)\n• stage3_r_evaluate_output.json (976 câu)\n• Unified Eval & Demo 2 Tab app.py"]

    N1 -->|"Baseline predictions (976 + 1,663 câu)"| N3
    N2 -->|"Dual Corpus H-RCL + BM25 (Full)"| N3
```

### 👤 Người 1 — Dataset & Traditional RAG *(Baseline Owner)*
**File sản phẩm sở hữu trong `CS313_Result/`:**
1. `cs313-20261220T165452Z-1-001/cs313/Documents-chunks (2).zip` (`34.15 MB`) — `Documents_chunk_1..3.json`.
2. `cs313-20261220T165452Z-1-001/cs313/TAT-QA.zip` (`3.30 MB`) — bộ dữ liệu tài chính chuẩn hóa (`Documents.json`, `train/dev/test_qa.json`, `answer_annotations.json`).
3. `cs313-20261220T165452Z-1-001/cs313/embedding.zip` (`271.62 MB`) — embeddings phẳng `text-embedding-3-large` (3,072 chiều, `chunk_size=512`, `overlap=64`):
   * `DocLibRAG`: `18,552` chunks corpus + `809` dev queries + `167` test queries (`976` câu).
   * `TAT-QA`: `3,970` chunks corpus + `1,644` dev queries + `1,663` test queries.
4. `cs313-20261220T165452Z-1-001/cs313/results_traditionalRAG.zip` (`3.35 MB`) — kết quả đầy đủ (`api_error = 0`) trên 3 LLM (`gpt-4.1`, `gpt-4.1-mini`, `qwen2.5-7b`) cho cả `DocLibRAG` (`976` câu) và `TAT-QA` (`1,663` câu).

**Nhiệm vụ trình bày & kiểm định của Người 1:**
* Trình bày thống kê 2 bộ dữ liệu (`DocLibRAG` & `TAT-QA`) và quy trình xây dựng **Traditional RAG** (phẳng hóa bảng + fixed chunking `512/64` + Dense Retrieval).
* Phân tích lý do Traditional RAG đạt Hit@1 thấp (`26.84%` trên DocLibRAG, `22.37%` trên TAT-QA) và EM rất thấp (`5.02%–7.38%` trên DocLibRAG).

---

### 👤 Người 2 — MixRAG: H-RCL & Dual Corpus Preprocessing *(Representation Owner — Mô-đun 1)*
**File sản phẩm sở hữu trong `CS313_Result/`:**
1. `cs313-20261220T165452Z-1-001/cs313/HRCL_Corpus_Full/HRCL_Corpus_Full.zip` (`1.56 GB`) — Dual Corpus đầy đủ **2,178/2,178 tài liệu `DocLibRAG`**:
   * `full_embedding_corpus.pkl` (`5.44 GB` giải nén) — chứa văn bản Public + câu tóm tắt **H-RCL** kèm vector embedding.
   * `full_bm25_corpus.pkl` (`69.3 MB` giải nén) — đúng chuẩn cột `['document_uid', 'content', 'label', 'tokenized_content']` khớp thẳng với `src/retriever/retriever.py`.
2. `cs313-20261220T165452Z-1-002/cs313/HRCL_Corpus_Full/TATQA_Corpus_Full.zip` (`396.72 MB`) — Dual Corpus đầy đủ cho **`TAT-QA`** (`full_embedding_corpus.pkl` `672.7 MB` + `full_bm25_corpus.pkl` `680.7 MB`).
3. **Code & Audit đã merge vào `main`:** Bản vá lỗi parser HTML thiếu thẻ đóng `</tr>` trong `src/preprocess/utils.py`, cơ chế checkpoint trong `src/preprocess/corpus_construction.py`, báo cáo `PERSON2_REPRESENTATION_AUDIT.md`, và cặp `.pkl` nhẹ 33 MB (`src/Corpus/docrag_hrcl_emb.pkl` + `docrag_hrcl_bm25.pkl`) phục vụ chế độ Live Query trên máy cá nhân.

**Nhiệm vụ trình bày & bàn giao của Người 2:**
* Giải thích kiến trúc tách 3 kho logic (`Public Corpus` + `Embedding H-RCL` + `BM25 Table-Level Summary` bảo toàn IDF) đóng gói thành 2 file `.pkl`.
* Minh họa trực quan cách H-RCL chuyển đổi bảng HTML phân cấp (giữ đường dẫn $P_l, P_t$) và sửa lỗi bảng thiếu `</tr>`.

---

### 👤 Người 3 — MixRAG: Retrieval, RECAP Reasoning, Evaluation & Demo *(Pipeline & Experiment Owner — Mô-đun 2 & 3)*
**File sản phẩm sở hữu trong `CS313_Result/`:**
1. `CS313_Result/stage2_output.json` (`224 KB`, **976 câu** = `809 dev + 167 test`): Output Mô-đun 2 (**LLM Reranker** chọn Top-1 tài liệu đích $D^*$) $\rightarrow$ **HiT@1 = `518/976 (53.07%)`** *(dev: `373/809 = 46.11%`, test: `145/167 = 86.83%`)*.
2. `CS313_Result/stage3_output (1).json` (`252 KB`, **809 câu `dev`**): Output trung gian Mô-đun 3 (**RECAP** `direct_answer`, `formula`, `formula_ans`, `predict_answer`).
3. `CS313_Result/stage3_r_evaluate_output.json` (`328 KB`, **976 câu**): Output đầy đủ Mô-đun 3 + Chấm điểm `judge` $\rightarrow$ **EM = `304/976 (31.15%)`** *(dev: `258/809`, test: `45/167`; `714/976` câu sử dụng `formula_ans`)*.

**Nhiệm vụ thực thi còn lại của Người 3 (100% tốn \$0 API):**
1. **Chấm điểm đồng nhất & Ablation `no_calc` (\$0 API):**
   * Chạy script offline chấm lại `975/976` câu khớp nhau giữa `results_traditionalRAG.zip` (Người 1) và `stage3_r_evaluate_output.json` (Người 3) bằng cùng 1 hàm `src/evaluate/evaluate.py`.
   * Chấm trực tiếp biến thể **`MixRAG (không AST Calculator)`** từ cột `direct_answer` trong `stage3_r_evaluate_output.json`.
2. **Phân tích lỗi (*Error Analysis*):**
   * Trích 6–10 ca tiêu biểu từ `975` câu chung nơi `Traditional RAG` sai còn `MixRAG` đúng (do giữ cấu trúc H-RCL + Rerank chọn đúng $D^*$ + Calculator tính đúng), và phân tích các ca `MixRAG` vẫn sai (`10` câu `predict_answer` rỗng, lỗi làm tròn/đơn vị, hoặc Stage 2 chọn nhầm doc).
3. **Xây dựng & trình diễn Demo 2 Tab trên Streamlit (`app.py`):**
   * **Tab 1 (Chính — 100% từ `CS313_Result`, \$0 API, không bao giờ lỗi 429):**
     * Dashboard tổng hợp chỉ số 976 câu (`Traditional RAG` vs. `MixRAG` vs. `MixRAG no_calc`).
     * Bộ lọc & Soi song song 2 cột (*Side-by-Side*): Cột trái hiện kết quả `Standard RAG` (tài liệu Top-1 + câu trả lời + ✅/❌); Cột phải hiện kết quả `MixRAG` (tài liệu $D^*$ kèm **văn bản & bảng HTML gốc** từ `DocLibRAG/Documents.json` + `direct_answer` + `formula` + `formula_ans` + ✅/❌).
   * **Tab 2 (Dự phòng Live Query):** Giữ nguyên chế độ hỏi đáp trực tiếp trên cặp `.pkl` 33 MB (`src/Corpus/docrag_hrcl_emb.pkl` + `docrag_hrcl_bm25.pkl`) + Groq Free Key khi giảng viên muốn thử câu hỏi mới hoặc bật/tắt công tắc Ablation.

---

## 3. Bảng Tổng Hợp Kết Quả Chính Thức (Từ `CS313_Result` — Quy Mô Full)

### A. Trên `DocLibRAG` (2,178 tài liệu — `975` câu `dev+test` khớp 1-đối-1, chấm đồng nhất bằng `src/evaluate/evaluate.py`)

| Hệ thống | Nguồn file (`CS313_Result`) | Phụ trách | HiT@1 (%) | HiT@5 (%) | EM (%) | F1 (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Traditional RAG (`qwen2.5-7b`)** | `results_traditionalRAG.zip` | Người 1 | `26.87%` | `45.64%` | `5.33%` | `5.38%` |
| **Traditional RAG (`gpt-4.1`)** | `results_traditionalRAG.zip` | Người 1 | `26.87%` | `45.64%` | `7.90%` | `8.25%` |
| **Traditional RAG (`gpt-4.1-mini`)** | `results_traditionalRAG.zip` | Người 1 | `26.87%` | `45.64%` | `8.21%` | `8.46%` |
| **MixRAG — Tắt Calculator (`no_calc`)** | `stage3_r_evaluate_output.json` (`direct_answer`) | Người 3 | `53.13%` | — | `26.77%` | `26.81%` |
| **MixRAG Đầy đủ (H-RCL + Rerank + RECAP + AST)** | `stage2_output.json` + `stage3_r_evaluate_output.json` | Người 2 & 3 | **`53.13%`** | — | **`31.08%`** | **`31.12%`** |

*(Ghi chú: AST Calculator cứu đúng thêm **46 câu** (`+4.31%` EM); MixRAG thắng Traditional RAG `gpt-4.1-mini` trên **249 câu**. File báo cáo đầy đủ xuất tại `result/cs313_unified_summary.json` qua lệnh `python src/evaluate_cs313.py`.)*

### B. Trên `TAT-QA` (Tập mở rộng — `1,663` câu `test`, đã có sẵn Dual Corpus H-RCL)

| Hệ thống | Nguồn file (`CS313_Result`) | Phụ trách | HiT@1 (%) | HiT@5 (%) | EM (%) | Scale EM (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Traditional RAG (`qwen2.5-7b`)** | `results_traditionalRAG.zip` | Người 1 | `22.37%` | `41.43%` | `11.49%` | `8.72%` |
| **Traditional RAG (`gpt-4.1-mini`)** | `results_traditionalRAG.zip` | Người 1 | `22.37%` | `41.43%` | `14.55%` | `11.97%` |
| **Traditional RAG (`gpt-4.1`)** | `results_traditionalRAG.zip` | Người 1 | `22.37%` | `41.43%` | `15.69%` | `13.41%` |
| **MixRAG H-RCL Corpus** | `TATQA_Corpus_Full.zip` | Người 2 | *(Đã build xong Dual Corpus)* | — | — | Sẵn sàng mở rộng nếu chạy thêm |

---

## 4. Lệnh Kiểm Tra & Chạy Nhanh Cho Nhóm (Tốn \$0 API)

```powershell
cd d:\Slide_Data_Mining_Nhom7\QA_Chat_Bot\Mixture-of-RAG

# 1. Chấm ngay MixRAG Full vs. MixRAG (no_calc) bằng evaluator chuẩn của repo ($0 API)
python -c "import json, sys; sys.path.insert(0,'src'); from evaluate.evaluate import evaluation_prediction_result as ev; s3=json.load(open('CS313_Result/stage3_r_evaluate_output.json', encoding='utf-8')); g=[str(x['true_answer']) for x in s3]; print('MixRAG Full:', ev([str(x['predict_answer']) for x in s3], g)[:2]); print('MixRAG no_calc:', ev([str(x['direct_answer']) for x in s3], g)[:2])"

# 2. Kiểm tra môi trường offline (phải báo ALL SMOKE TESTS PASSED!)
python tests/test_smoke.py

# 3. Chạy giao diện Demo Streamlit
python -m streamlit run app.py
```

---

## 5. Checklist Lưu Ý Trước Khi Báo Cáo & Bảo Vệ
1. **Kiểm tra nguồn gốc 3 file JSON rời (`stage2_output.json`, `stage3_output (1).json`, `stage3_r_evaluate_output.json`):** Đối chiếu lại với nhóm CS313 về tên model đã dùng (vì dữ liệu hiện khớp 100% với `result/MixRAG-result1/` trong repo gốc) và giải thích rõ tại sao `stage3_output (1).json` chỉ chứa `809` câu `dev` còn `stage3_r_evaluate_output.json` chứa đủ `976` câu `dev+test`.
2. **Thống nhất hàm chấm điểm:** Khi đưa bảng so sánh Traditional RAG vs. MixRAG vào slide/báo cáo, chấm lại `predictions.jsonl` trong `results_traditionalRAG.zip` bằng cùng hàm `src/evaluate/evaluate.py` để loại trừ chênh lệch tiêu chí chấm (`answer_em` vs `judge`).
3. **Không commit thư mục `CS313_Result/` lên GitHub:** Tổng dung lượng >2.2 GB (vượt giới hạn 100 MB/file của GitHub) — cần thêm `CS313_Result/` vào `.gitignore` và chia sẻ file nặng qua Google Drive nhóm.
