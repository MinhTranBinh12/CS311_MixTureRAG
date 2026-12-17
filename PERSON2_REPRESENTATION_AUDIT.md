# Báo Cáo Kiểm Định Biểu Diễn Dữ Liệu — Người 2 (MixRAG: Mô-đun 1 H-RCL & Dual Corpus)

> **Vai trò:** Người 2 — *Representation Owner (Mô-đun 1)* theo phân công tại `TEAM_RUN_GUIDE.md`.  
> **Phạm vi thực nghiệm chuẩn chung nhóm:** 40 câu hỏi đầu của `DocLibRAG/test_qa.json` trên **100 tài liệu** chọn từ `DocLibRAG/Documents.json` (`--qa_path DocLibRAG/test_qa.json --qa_limit 40 --limit 100 --corpus_type 4`).  
> **Cặp mô hình thống nhất:** LLM `openai/gpt-oss-120b` (Groq) + Local Embedding `intfloat/multilingual-e5-small` (`EMBEDDING_PROVIDER=local`).

---

## 1. Tóm Tắt Sản Phẩm Bàn Giao Cho Người 3

| Sản phẩm | Đường dẫn | Kích thước | Chi tiết |
| :--- | :--- | :---: | :--- |
| **Embedding Corpus (H-RCL + Public)** | `src/Corpus/docrag_hrcl_emb.pkl` | 29.29 MB | **8,302 chunks** (`5,261` Public Text + `3,041` H-RCL), vector shape `(8302, 384)`, L2-normalized (`1.0000`), `0` NaN |
| **BM25 Corpus (Table Summary + Public)** | `src/Corpus/docrag_hrcl_bm25.pkl` | 2.58 MB | **5,655 chunks** (`5,261` Public Text + `394` Table-Level Summary), `0` token rỗng, bảo toàn IDF |
| **Báo cáo Representation Audit** | `PERSON2_REPRESENTATION_AUDIT.md` | — | Audit mã nguồn `src/preprocess/`, kết quả kiểm định 2 kho `.pkl`, và phân tích 8 bảng HTML mẫu trước/sau H-RCL |

---

## 2. Phân Tích & Cải Tiến Mã Nguồn `src/preprocess/` (Bước 1)

### 2.1. Kiểm định kiến trúc xử lý trong `src/preprocess/utils.py` & `corpus_construction.py`
* **`split_and_filter_passages()` (Public Corpus):** Tách câu từ `paragraphs`, loại bỏ hoàn toàn các thẻ vị trí bảng (`## Table N ##` — loại **283** thẻ trên tập 100 tài liệu) và câu nhiễu quá ngắn (`< 5` từ). Từ **5,274** đoạn thô ban đầu thu được **5,261 câu** dùng chung y hệt nhau cho cả 2 kho Embedding và BM25.
* **`unmerge_html_table()` & `build_path()` (Paper Eq. 4):** Bung toàn bộ ô gộp `rowspan`/`colspan` thành lưới 2 chiều đầy đủ để truy vết đường dẫn phân cấp gốc $\rightarrow$ lá cho tiêu đề cột trên ($P_t$) và tiêu đề hàng trái ($P_l$).
* **`build_dual_corpus(..., corpus_type=4)` (Dual Corpus Separation):**
  * **Embedding Corpus:** chỉ nạp `Public Text` + câu **`H-RCL`** (không chứa `Table Summary`).
  * **BM25 Corpus:** chỉ nạp `Public Text` + **đúng 1 câu `Table-Level Summary` / bảng** (không chứa câu `H-RCL` lặp lại tên thực thể/chỉ tiêu, đảm bảo không làm loãng trọng số **IDF**).

### 2.2. Các phát hiện kỹ thuật & bản vá áp dụng trước khi build
Qua kiểm định thực tế trên 100 tài liệu (394 bảng HTML), phát hiện và xử lý **3 vấn đề quan trọng**:

1. **Lỗi HTML thiếu thẻ đóng `</tr>` trên 96 / 394 bảng (24.4%) trong `DocLibRAG`:**
   * Các bảng nguồn Statistics Canada trong `DocLibRAG` có cấu trúc dạng `<tr><td rowspan="13">canada</td><tr><td>newfoundland...</td></tr>`. Trình phân tích `BeautifulSoup(..., "html.parser")` lồng toàn bộ các `<tr>` sau vào bên trong `<tr>` đầu, khiến lời gọi mặc định `row.find_all(["th", "td"])` (`recursive=True`) gom nhầm toàn bộ ô dữ liệu của bảng vào dòng đầu tiên (`top_headers`).
   * **Bản vá (`src/preprocess/utils.py`):** Chuyển sang `recursive=False` trong `unmerge_html_table`, `extract_left_header`, `extract_top_header`, `extract_relational_top_header`; ưu tiên lấy tiêu đề từ `<thead>` và bổ sung `extract_table_caption()` để giữ ngữ cảnh `<caption>` cho `table_summary()`.
   * **Hiệu quả thực đo:**
     * Bảng `29682deb` Table 0: kích thước lưới sửa từ `15×53` (lỗi lồng) $\rightarrow$ **`15×6`** (chuẩn).
     * Bảng `b9bb0abe` Table 0: kích thước lưới sửa từ `13×78` (lỗi lồng) $\rightarrow$ **`13×12`** (chuẩn).
2. **Trích xuất cấu trúc đường dẫn phân cấp $P_t, P_l$ (Paper Eq. 4) & Gom lô theo tài liệu (`summarize_document_tables_hrcl`):**
   * Gửi toàn bộ HTML số liệu thô kèm prompt mẫu 1,152 tokens hai lần/bảng tiêu tốn ~3,500–6,000 tokens/bảng, vượt xa hạn mức 8,000 TPM và 200,000 TPD của Groq Free Tier.
   * Áp dụng `extract_table_structure()` trích xuất chính xác `caption`, $P_t$, $P_l$ (bao gồm cả tiêu đề phân khu ẩn dạng hàng trống như `Consumer`, `Commercial`), giảm khối lượng đầu vào từ **236,977 tokens HTML thô** xuống còn **48,464 tokens cấu trúc phân cấp**, kết hợp sinh đồng thời `summary` + `hrcl` dạng JSON theo lô tài liệu với `reasoning_effort="low"` và điều tiết TPM chủ động theo header `x-ratelimit-*`.
3. **Checkpoint/Resume nguyên tử theo từng tài liệu & Batch Local Embedding:**
   * Thêm cơ chế lưu checkpoint nguyên tử sau từng tài liệu trong `corpus_construction.py` (tự động resume nếu chạm 429/TPD, tự động dọn dẹp sau khi ghi xong cả 2 file `.pkl`) và hàm `get_embeddings_batch()` trong `src/utils.py` (mã hóa 8,302 chunks qua `intfloat/multilingual-e5-small` bằng 130 batch CPU chỉ mất **1 phút 19 giây**).
   * Kiểm định hồi quy offline `tests/test_smoke.py`: **`ALL SMOKE TESTS PASSED!`**.

---

## 3. Kiểm Định Toàn Vẹn Dual Corpus & Đánh Giá Sơ Bộ Stage 1 (Bước 2–3)

### 3.1. Thống kê toàn vẹn 2 file `.pkl`
| Tiêu chí kiểm định | `docrag_hrcl_emb.pkl` | `docrag_hrcl_bm25.pkl` | Đánh giá |
| :--- | :---: | :---: | :---: |
| Số tài liệu duy nhất (`document_uid`) | **100 / 100** | **100 / 100** | Đạt 100% |
| Độ phủ Gold Docs (40 câu đầu `test_qa.json`) | **31 / 31 (100%)** | **31 / 31 (100%)** | Đạt 100% |
| Public Text Chunks (`Text *`, lọc `< 5` từ) | **5,261** | **5,261** | Khớp tuyệt đối (`True`) |
| Bảng biểu dạng H-RCL (`Table i (H-RCL)`) | **3,041** (TB 7.72 câu/bảng) | **0** | Tách biệt chuẩn MixRAG |
| Bảng biểu dạng Summary (`Table i (Summary)`) | **0** | **394** (đúng 1 câu/bảng) | Bảo toàn IDF |
| **Tổng số Chunks** | **8,302** | **5,655** | Hoàn chỉnh |
| Số chunk rỗng / token rỗng / NaN vector | `0` / — / `0` | `0` / `0` / — | Sạch 100% |
| Kích thước ma trận Embedding & chuẩn L2 | `(8302, 384)`, norm `1.0000` | — | Chuẩn `multilingual-e5-small` |
| Tỷ lệ sinh LLM thuần (`openai/gpt-oss-120b`) | **391 / 394 bảng (99.2%)** | **391 / 394 bảng (99.2%)** | 3/394 dùng fallback cấu trúc Eq. 4 |

### 3.2. Kiểm định tương thích trực tiếp với `src/retriever/retriever.py` (Offline Stage 1 Recall trên 40 câu test)
Nạp trực tiếp `docrag_hrcl_emb.pkl` và `docrag_hrcl_bm25.pkl` vào lớp `Retriever` của Người 3 (không tốn LLM call):

| Kênh truy xuất | Recall@1 (trước Rerank) | Recall@5 | Recall@10 | Recall@20/30 | Stage 1 Hybrid Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Dense Retrieval (H-RCL + Public)** | 31/40 (**77.5%**) | 38/40 (**95.0%**) | 38/40 (**95.0%**) | 39/40 (**97.5%** @30) | — |
| **Sparse Retrieval (BM25 Table Summary + Public)** | 33/40 (**82.5%**) | 35/40 (**87.5%**) | 36/40 (**90.0%**) | 36/40 (**90.0%** @20) | — |
| **Hybrid Ensemble (`top 30 Emb ∪ top 20 BM25`)** | — | — | — | — | **39/40 (97.5%)** |
| **Hybrid Ensemble mặc định (`top 60 Emb ∪ top 40 BM25`)** | — | — | — | — | **40/40 (100.0%)** |

> **Nhận xét:** Hai nhánh Dense (H-RCL) và Sparse (BM25 Table Summary) bổ trợ rõ rệt cho nhau: BM25 đạt Top-1 rất cao (82.5%) nhờ khớp chính xác tên bảng/kỳ báo cáo mà không bị loãng IDF, còn Dense H-RCL đạt 95.0% ngay tại Top-5 nhờ khớp ngữ nghĩa theo đường dẫn phân cấp. Hợp nhất 2 nhánh đạt **100.0% Stage 1 Recall (40/40)** — đảm bảo đầu vào tối ưu cho bước LLM Reranker và RECAP QA của Người 3.

---

## 4. Representation Audit: Phân Tích 8 Bảng HTML Mẫu Trước & Sau Biến Đổi H-RCL

Chọn **8 bảng tiêu biểu** gồm **4 bảng Gold Docs** (nguồn Statistics Canada có `<thead>`, `<caption>`, `rowspan`/`colspan` và lỗi thiếu thẻ `</tr>`) và **4 bảng Báo cáo Tài chính đa tầng** (nguồn MultiHiertt có nhiều tầng `colspan` và hàng phân khu cha–con).

---

### Mẫu 1 — Bảng ngành & loại hình doanh nghiệp (Gold Doc, có lỗi thiếu `</tr>`)
* **Tài liệu:** `425934a0-1a7f-4315-8d69-7954a93fd93d` — `Table 0` | Lưới sau vá: `33 × 3` *(trước vá: `33 × 55`)*
* **Câu hỏi test liên quan:** *"what is the median value of assets held by domestic enterprises in the utilities industry?"* (Đáp án: `0.29`)
* **Cấu trúc HTML gốc (trích đoạn):**
  ```html
  <caption>enterprise size in 2016, by type, for selected industries</caption>
  <thead><tr><th colspan="1">assets</th><th>$ millions</th></tr></thead>
  <tbody>
    <tr><td rowspan="1">construction</td><tr><td rowspan="2">18.6</td>
    <tr><td>mnes</td><td>3.8</td></tr><tr><td>domestic enterprises</td><td>0.13</td></tr>
    ...
    <tr><td rowspan="1">utilities</td><tr><td rowspan="2">53.2</td>
    <tr><td>mnes</td><td>0.57</td></tr><tr><td>domestic enterprises</td><td>19.52</td></tr>
  ```
* **Đường dẫn phân cấp trích xuất ($P_t, P_l$):**
  * $P_t$: `["assets", "$ millions"]`
  * $P_l$ (mẫu): `"construction -> mnes"`, `"construction -> domestic enterprises"`, ..., `"utilities -> mnes"`, `"utilities -> domestic enterprises"`
* **Đầu ra H-RCL (`docrag_hrcl_emb.pkl` — trích 5/26 câu):**
  * `"Table shows construction of enterprise size in 2016, by type, for selected industries."`
  * `"Table shows domestic enterprises of construction of enterprise size in 2016, by type, for selected industries."`
  * `"Table shows utilities of enterprise size in 2016, by type, for selected industries."`
  * `"Table shows mnes of utilities of enterprise size in 2016, by type, for selected industries."`
  * `"Table shows domestic enterprises of utilities of enterprise size in 2016, by type, for selected industries."`
* **Đầu ra Table-Level Summary (`docrag_hrcl_bm25.pkl`):**
  * *"In 2016, domestic enterprises in the selected industries held assets ranging from $18.6 million in construction to $86.5 million in manufacturing, with $60.8 million in distributive trade, $85.2 million in extraction, $72.8 million in finance, $33.0 million in real estate, $62.3 million in transportation and warehousing, and $53.2 million in utilities."*
* **Đánh giá:** Giữ đúng quan hệ 2 tầng `ngành (utilities) -> loại doanh nghiệp (domestic enterprises)` vốn bị lặp giống hệt nhau ở 8 ngành khác nhau nếu phẳng hóa theo kiểu General RCL.

---

### Mẫu 2 — Bảng doanh số bán lẻ theo tỉnh/bang Canada (Gold Doc, `rowspan="13"` + thiếu `</tr>`)
* **Tài liệu:** `29682deb-15af-4fa3-bfcb-8f0a9f254883` — `Table 0` | Lưới sau vá: `15 × 6` *(trước vá: `15 × 53`)*
* **Cấu trúc HTML gốc:** `<caption>total retail sales... canada, provinces and territories</caption>` với `<td rowspan="13">canada</td>` bọc 13 tỉnh/vùng lãnh thổ và 6 cột tiêu đề (`total retail sales at cannabis stores`, `unadjusted dollars`, `july 1st q3 2019 population estimate`, `persons`, `sales per capita`, `dollars`).
* **Đường dẫn phân cấp ($P_l$):** `"canada -> newfoundland and labrador"`, `"canada -> prince edward island"`, ..., `"canada -> nunavut"`.
* **Đầu ra H-RCL (`docrag_hrcl_emb.pkl` — trích 5/20 câu):**
  * `"Table shows Canada total retail sales at cannabis stores."`
  * `"Table shows newfoundland and labrador of Canada."`
  * `"Table shows quebec of Canada."`
  * `"Table shows july 1st q3 2019 population estimate of Canada."`
  * `"Table shows sales per capita of Canada."`
* **Đầu ra Table-Level Summary (`docrag_hrcl_bm25.pkl`):**
  * *"The table reports total unadjusted retail cannabis sales and per-capita sales (in dollars) for Canada and each province/territory for the period October 2018 to September 2019."*
* **Đánh giá:** Bung chính xác `rowspan="13"` gán thực thể cha `Canada` cho từng tỉnh/bang; bản tóm tắt BM25 gọn 1 câu, bảo toàn đầy đủ mốc thời gian (`October 2018 to September 2019`) và đơn vị tính.

---

### Mẫu 3 — Bảng tuyển dụng & sa thải theo 2 nhóm tuổi (Gold Doc, `colspan="3"` + `rowspan="11"`)
* **Tài liệu:** `b9bb0abe-c300-4447-bb3f-791b757b0b20` — `Table 0` | Lưới sau vá: `13 × 12` *(trước vá: `13 × 78`)*
* **Câu hỏi test liên quan:** *"how many dollars did the employees who lived in regions with relatively high layoff rates earned on average during the 2003-to-2013 period?"* (Đáp án: `37602.0`)
* **Cấu trúc HTML gốc:** 2 nhóm tiêu đề cha `<th colspan="3">employees aged 18 to 64</th>` và `<th colspan="3">employees aged 25 to 54</th>`, mỗi nhóm cùng có 3 cột con trùng tên (`number of employees in january`, `hires`, `layoffs`); các hàng trải từ `2003` đến `2013` dưới `<td rowspan="11">thousands</td>`.
* **Đầu ra H-RCL (`docrag_hrcl_emb.pkl` — trích 4/13 câu):**
  * `"Table shows 2003 of employment, hires and layoffs, canada, 2003 to 2013 employees aged 18 to 64 and employees aged 25 to 54."`
  * `"Table shows 2013 of employment, hires and layoffs, canada, 2003 to 2013 employees aged 18 to 64 and employees aged 25 to 54."`
  * `"Table shows employees aged 18 to 64 of employment, hires and layoffs, canada, 2003 to 2013."`
  * `"Table shows employees aged 25 to 54 of employment, hires and layoffs, canada, 2003 to 2013."`
* **Đầu ra Table-Level Summary (`docrag_hrcl_bm25.pkl`):**
  * *"Table 0 details Canada’s January employee totals, hires and layoffs for workers aged 18-64 and 25-54 for each year from 2003 through 2013."*
* **Đánh giá:** Phân biệt rõ 2 nhóm tuổi `18-64` và `25-54` cùng dải năm `2003–2013` (những từ khóa quyết định để khớp câu hỏi test).

---

### Mẫu 4 — Bảng đặc điểm dân số phân tầng sâu 3 nhóm trái × 2 nhóm phải (Gold Doc)
* **Tài liệu:** `3db8eb71-c366-40e0-981d-7b0395fa07be` — `Table 0` | Lưới sau vá: `32 × 18`
* **Cấu trúc HTML gốc:** Tiêu đề trên gồm `<th colspan="3">women</th>` và `<th colspan="3">men</th>`, bên trong mỗi giới lại lồng `<th colspan="2">95% confidence interval</th>` (`from`, `to`). Tiêu đề trái có 3 phân khu lớn (`sociodemographic characteristics`, `personal and family history`, `risk factors`) bọc 27 chỉ tiêu con.
* **Đường dẫn phân cấp trích xuất ($P_l$ mẫu):**
  * `"sociodemographic characteristics -> 20 to 39 years"`, `"personal and family history -> cardiovascular disease"`, `"risk factors -> non-hdl cholesterol 4.3 mmol/l or higher"`.
* **Đầu ra H-RCL (`docrag_hrcl_emb.pkl` — trích 4/7 câu):**
  * `"Table shows women and men sample size and % for hypertensive prevalence over 2007-2015."`
  * `"Table shows sociodemographic characteristics -> age groups (20-39, 40-59, 60-69, 70-79) with % and confidence intervals for each sex."`
  * `"Table shows personal and family history -> has regular doctor, current smoker, cardiovascular disease, family history of high blood pressure, early cardiovascular disease by sex."`
  * `"Table shows risk factors -> less than 150 minutes/week MVPA, eats fruit/veg <5 times/day, overweight/obese, diabetes, chronic kidney disease, non-HDL cholesterol ≥4.3 mmol/L by sex."`
* **Đầu ra Table-Level Summary (`docrag_hrcl_bm25.pkl`):**
  * *"Table 0 describes demographic and health characteristics of the household population aged 20-79 in Canada from 2007 to 2015, split by sex with sample sizes and percentages."*
* **Đánh giá:** Nén một bảng 32×18 phức tạp thành 7 câu H-RCL giàu cấu trúc cha–con mà không làm mất bất kỳ phân khu hay nhóm chỉ tiêu nào.

---

### Mẫu 5 — Bảng tài chính Carrying Value vs. Fair Value (Multi-Level `colspan="2"`)
* **Tài liệu:** `e3e3b4ff-5d38-4a1a-8efb-9d1dc2d9171f` — `Table 0` | Lưới: `5 × 5`
* **Cấu trúc HTML gốc:**
  ```html
  <table>
    <tr><td></td><td colspan="2">December 31, 2007</td><td colspan="2">December 31, 2006</td></tr>
    <tr><td></td><td>Carrying Value</td><td>Fair Value</td><td>Carrying Value</td><td>Fair Value</td></tr>
    <tr><td></td><td colspan="4">(In thousands)</td></tr>
    <tr><td>Mortgages and notes payable</td><td>$584,795</td><td>$603,200</td><td>$420,061</td><td>$449,130</td></tr>
    <tr><td>Senior notes</td><td>$977,556</td><td>$979,562</td><td>$1,127,508</td><td>$1,146,767</td></tr>
  </table>
  ```
* **Đường dẫn phân cấp ($P_t$):**
  * `"December 31, 2007 -> Carrying Value"`, `"December 31, 2007 -> Fair Value"`, `"December 31, 2006 -> Carrying Value"`, `"December 31, 2006 -> Fair Value"`.
* **Đầu ra H-RCL (`docrag_hrcl_emb.pkl` — toàn bộ 4/4 câu):**
  * `"Table shows Mortgages and notes payable -> Carrying Value for December 31, 2007 and 2006."`
  * `"Table shows Mortgages and notes payable -> Fair Value for December 31, 2007 and 2006."`
  * `"Table shows Senior notes -> Carrying Value for December 31, 2007 and 2006."`
  * `"Table shows Senior notes -> Fair Value for December 31, 2007 and 2006."`
* **Đầu ra Table-Level Summary (`docrag_hrcl_bm25.pkl`):**
  * *"Table compares carrying value and fair value of mortgages, notes payable, and senior notes for December 31, 2006 and 2007."*
* **Đánh giá:** Khắc phục triệt để nhược điểm của General RCL (khi bỏ tầng cha `December 31, 2007` / `2006` thì chỉ còn 2 cặp cột `Carrying Value, Fair Value` trùng tên nhau không rõ năm).

---

### Mẫu 6 — Bảng nợ xấu ngân hàng với hàng phân khu ẩn `Consumer` / `Commercial`
* **Tài liệu:** `af56a210-1ed0-4f13-a5e8-d91cd4f3bddf` — `Table 0` | Lưới: `20 × 6`
* **Cấu trúc HTML gốc:** Hàng tiêu đề trên `<td colspan="5">December 31</td>` bọc `2011..2007`. Tiêu đề trái có 2 hàng phân khu không chứa số liệu (`<tr><td>Consumer</td><td></td>...</tr>` và `<tr><td>Commercial</td><td></td>...</tr>`), phía dưới là các chỉ tiêu con (`Residential mortgage`, `Home equity`, `U.S. commercial`, `Commercial real estate`, ...).
* **Đường dẫn phân cấp trích xuất:**
  * $P_t$: `"December 31 -> 2011"`, ..., `"December 31 -> 2007"`
  * $P_l$: `"Consumer -> Residential mortgage"`, `"Consumer -> Home equity"`, `"Commercial -> U.S. commercial"`, `"Commercial -> Commercial real estate"`, ...
* **Đầu ra H-RCL (`docrag_hrcl_emb.pkl` — trích 5/10 câu):**
  * `"Consumer segment includes Residential mortgage, Home equity, Discontinued real estate, Direct/Indirect consumer, Other consumer and totals."`
  * `"Commercial segment includes U.S. commercial, Commercial real estate, Commercial lease financing, Non-U.S. commercial, U.S. small business commercial and totals."`
  * `"Consumer -> Residential mortgage values are shown for 2007-2011."`
  * `"Commercial -> Commercial real estate values are shown for 2007-2011."`
  * `"Commercial -> U.S. small business commercial values are shown for 2007-2011."`
* **Đầu ra Table-Level Summary (`docrag_hrcl_bm25.pkl`):**
  * *"Table shows nonperforming loans, leases and foreclosed properties by consumer and commercial segments for years ending December 31, 2007-2011 (in millions of dollars)."*
* **Đánh giá:** Nhận diện chính xác phân khu cha `Consumer` / `Commercial` dù HTML không dùng `rowspan`, gắn đúng vào từng dòng chỉ tiêu con.

---

### Mẫu 7 — Bảng tiền và tương đương tiền (Multi-Level `colspan="2"` + hàng đơn vị)
* **Tài liệu:** `610db3a9-707a-4e5f-8860-257c2a7c778a` — `Table 0` | Lưới: `4 × 3`
* **Cấu trúc HTML gốc:** `<td colspan="2">December 31,</td>` ở hàng 0, `2015 | 2014` ở hàng 1, `<td colspan="2">(in thousands)</td>` ở hàng 2, `Cash and cash equivalents` ở hàng 3.
* **Đầu ra H-RCL (`docrag_hrcl_emb.pkl` — toàn bộ 2/2 câu):**
  * `"Cash and cash equivalents -> December 31, 2015"`
  * `"Cash and cash equivalents -> December 31, 2014"`
* **Đầu ra Table-Level Summary (`docrag_hrcl_bm25.pkl`):**
  * *"Table shows cash and cash equivalents amounts for December 31, 2015 and 2014."*
* **Đánh giá:** Ngắn gọn, loại bỏ hoàn toàn số liệu ô (`$687,326`, `$240,031`) khỏi vector chỉ mục đúng nguyên lý MixRAG, chỉ giữ cấu trúc ngữ nghĩa để truy xuất.

---

### Mẫu 8 — Bảng dư nợ & tổn thất tín dụng Zions Bank (3 nhóm `colspan` bất đối xứng — ví dụ điển hình H-RCL vs. General RCL)
* **Tài liệu:** `17f8ba03-990e-426c-8692-541ecc567765` — `Table 1` | Lưới: `7 × 8`
* **Cấu trúc HTML gốc:** Hàng 0 có 3 tiêu đề cha bất đối xứng: `<td colspan="2">Principal balance December 31,</td>`, `<td colspan="2">Principal balance of loans past due 30+ days-1 December 31,</td>`, `<td colspan="3">Net credit losses-2</td>`. Hàng 1 là dãy năm lặp lại **3 lần**: `2006 | 2005 | 2006 | 2005 | 2006 | 2005 | 2004`.
* **Đường dẫn phân cấp ($P_t$):**
  * `"Principal balance December 31, -> 2006"`, `"Principal balance December 31, -> 2005"`
  * `"Principal balance of loans past due 30+ days-1 December 31, -> 2006"`, `"Principal balance of loans past due 30+ days-1 December 31, -> 2005"`
  * `"Net credit losses-2 -> 2006"`, `"Net credit losses-2 -> 2005"`, `"Net credit losses-2 -> 2004"`
* **Đầu ra H-RCL (`docrag_hrcl_emb.pkl` — trích 5/7 câu):**
  * `"Home equity loans principal balance as of December 31, 2006 and 2005 is shown."`
  * `"Small business loans principal balance as of December 31, 2006 and 2005 is shown."`
  * `"Total loans managed or securitized – Zions Bank for 2006 and 2005 is presented."`
  * `"Principal balance of loans past due 30+ days as of December 31, 2006 and 2005 is listed."`
  * `"Net credit losses for 2006, 2005, and 2004 are reported."`
* **Đầu ra Table-Level Summary (`docrag_hrcl_bm25.pkl`):**
  * *"Table lists Zions Bank loan balances and credit loss figures for home equity and small business loans in 2005-2006, including securitized amounts and portfolio holdings."*
* **Đánh giá:** Đây là minh chứng trực quan nhất cho giá trị của H-RCL: với General RCL (bỏ hàng tiêu đề cha), cả 3 nhóm chỉ còn dãy năm `2006, 2005, 2006, 2005, 2006, 2005, 2004` làm mất hoàn toàn sự phân biệt giữa *Principal balance*, *Loans past due 30+ days*, và *Net credit losses*; ngược lại H-RCL bảo toàn đầy đủ đường dẫn cha–con $P_t$.

---

## 5. Hướng Dẫn Bàn Giao Cho Người 3

1. Gửi 2 file kho dữ liệu cho Người 3 (đặt vào đúng thư mục `src/Corpus/`):
   * `src/Corpus/docrag_hrcl_emb.pkl` (29.29 MB)
   * `src/Corpus/docrag_hrcl_bm25.pkl` (2.58 MB)
2. Người 3 sử dụng cùng model Embedding `intfloat/multilingual-e5-small` (`EMBEDDING_PROVIDER=local`) và LLM `openai/gpt-oss-120b` trong `.env`, rồi chạy trực tiếp 4 lệnh thí nghiệm (`full`, `no_bm25`, `no_rerank`, `no_calc`) và `streamlit run app.py` theo `TEAM_RUN_GUIDE.md`.
