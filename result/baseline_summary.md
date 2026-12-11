# Báo cáo Dataset Audit và thực nghiệm Baseline — DocLibRAG

**Đồ án:** CS311_MixTureRAG — Mixture-of-RAG  
**Phạm vi:** Người 1 (Dataset & Baseline Owner)  
**Trạng thái:** Dataset Audit và hai baseline đã hoàn thành thực nghiệm; hai artifact đánh giá đã được đối chiếu với CSV audit và nhất quán với các chỉ số Hit@1, số câu đúng trong log. Báo cáo đã hoàn thành phân tích từng câu. Trước khi bàn giao, cần xác nhận tập 100 UID của các corpus pickle, thống kê toàn bộ dataset trên máy chạy và kiểm tra các file chuẩn bị commit. Không cần gọi lại API để thực hiện các kiểm tra này.

## 1. Thiết lập chung

Theo [TEAM_RUN_GUIDE.md](https://github.com/MinhTranBinh12/CS311_MixTureRAG/blob/main/TEAM_RUN_GUIDE.md), nhóm sử dụng 40 câu hỏi đầu tiên trong `DocLibRAG/test_qa.json` và kho 100 tài liệu từ `DocLibRAG/Documents.json`. Kho gồm toàn bộ tài liệu Gold theo thứ tự xuất hiện trong Documents.json, sau đó bổ sung các tài liệu ngoài Gold theo thứ tự gốc đến khi đủ 100.

- LLM dự kiến: `openai/gpt-oss-120b` (Groq).
- Embedding dự kiến: `intfloat/multilingual-e5-small` (local).
- Traditional RAG: `corpus_type=6`, `ablation=naive`.
- General RCL: `corpus_type=5`, `ablation=full`.
- Cả hai dùng cùng tập QA, cùng kho tài liệu và cùng model; giữ nguyên prompt và tham số của nhóm. Cấu hình thực tế cần đối chiếu với log chạy.
- Bản vá Resume lưu phản hồi LLM vào cache cục bộ; các bước xử lý cục bộ có thể chạy lại khi tiếp tục. Ghi nhận thời gian xử lý thực tế và số lần resume khi báo cáo.

## 2. Dataset Audit

### 2.1. Quy mô dữ liệu và kiểm tra tham chiếu

| Chỉ tiêu | Giá trị |
|---|---:|
| Số câu hỏi trong tập kiểm thử đã audit | 40 |
| Số tài liệu Gold khác nhau | 31 |
| Số tham chiếu Gold bị thiếu trong bản trích xuất | 0 |
| Số tài liệu nhiễu cần bổ sung theo thiết kế | 69 |
| Tổng số tài liệu dự kiến index | 100 |
| Tổng số bảng trong 31 tài liệu Gold | 111 |
| Tổng số đoạn văn trong 31 tài liệu Gold | 128 |
| Tài liệu Gold không có đoạn văn | 5 |

Các số liệu đã được kiểm tra từ `audit_raw_documents.json` và CSV nhãn đã rà soát. Bản trích xuất chỉ chứa 31 tài liệu Gold, không phải toàn bộ Documents.json và không bao gồm 69 distractors. Cần đối chiếu kết quả build với `selected_uids.json` để xác nhận đủ 100 tài liệu thực tế.

Thống kê toàn bộ dataset (điền từ output `python audit_dataset.py` trên máy chạy; không suy ra từ bản Gold):

| File / chỉ tiêu | Số lượng thực tế |
|---|---:|
| Documents.json | Chưa nhận log |
| train_qa.json | Chưa nhận log |
| dev_qa.json | Chưa nhận log |
| test_qa.json | Chưa nhận log |
| Các file scalability dataset | Chưa nhận log |
| Bảng và đoạn văn trong 100 tài liệu | Chưa nhận log |

### 2.2. Phân loại câu hỏi

Nhãn dựa trên nguồn bằng chứng tối thiểu đủ để xác minh gold answer: `Text` (đoạn văn), `Table` (bảng), `Both` (bắt buộc kết hợp văn bản và bảng), `Unclear` (chưa đủ căn cứ xác minh). Nếu cả hai nguồn độc lập đủ bằng chứng, chọn một nguồn đủ và ghi chú khi cần. Với trường hợp số liệu bị lệch, nhãn Table chỉ được sử dụng nếu có căn cứ suy luận đủ mạnh; notes ghi rõ hạn chế. Các nhãn là kết quả audit hỗ trợ phân tích, không phải nhãn chính thức từ DocLibRAG.

| Nguồn bằng chứng | Số câu | Tỷ lệ |
|---|---:|---:|
| Text | 12 | 30% |
| Table | 12 | 30% |
| Both | 0 | 0% |
| Unclear | 16 | 40% |
| Tổng | 40 | 100% |

| Yêu cầu tính toán | Số câu | Tỷ lệ |
|---|---:|---:|
| Yes | 7 | 17,5% |
| No | 31 | 77,5% |
| Unclear | 2 | 5% |

| Nguồn bằng chứng | Yes | No | Unclear | Tổng |
|---|---:|---:|---:|---:|
| Text | 1 | 11 | 0 | 12 |
| Table | 2 | 10 | 0 | 12 |
| Both | 0 | 0 | 0 | 0 |
| Unclear | 4 | 10 | 2 | 16 |
| Tổng | 7 | 31 | 2 | 40 |

Phép tính gồm các thao tác số học hoặc đếm cần thiết, không tính việc đọc trực tiếp giá trị thống kê đã cho hay so sánh đơn giản để chọn giá trị. Một số câu thiếu bằng chứng vẫn xác định được dạng phép tính dự kiến từ câu hỏi. Không xác nhận được câu Both trong mẫu này theo định nghĩa trên; không suy rộng ra toàn bộ benchmark, đặc biệt khi 16 câu còn Unclear.

Danh sách Unclear: Q03, Q04, Q06, Q08, Q09, Q15, Q16, Q17, Q18, Q25, Q26, Q27, Q28, Q33, Q35, Q40.

### 2.3. Kiểm tra chất lượng dữ liệu

Đối chiếu dữ liệu gốc của 31 tài liệu với file HTML review theo từng câu hỏi, từng bảng và thứ tự các ô `th/td` (gồm nội dung text, rowspan, colspan): 163/163 lượt bảng khớp. Số lượt bảng lớn hơn 111 vì nhiều câu hỏi dùng chung tài liệu.

| Dấu hiệu kiểm tra trong 111 bảng Gold | Số bảng | Tỷ lệ |
|---|---:|---:|
| Có ít nhất một ô td rỗng (kiểm tra thẻ td chỉ chứa khoảng trắng hoặc không có nội dung) | 81 | 73,0% |
| Số thẻ mở tr khác số thẻ đóng tr | 96 | 86,5% |

Đây là dấu hiệu cấu trúc, không phải số bảng sai nội dung. HTML cho phép lược bỏ một số thẻ đóng tr; ô trống cũng có thể hợp lệ. Hai thống kê trên có thể chồng lấp. Dù vậy, các mâu thuẫn và thiếu dữ liệu cụ thể đã có trong bản JSON gốc được trích xuất, không phải do script review tự đổi số liệu.

| Câu | Gold answer | Quan sát trong JSON | Nhận định |
|---|---:|---|---|
| Q01 | 0.29 | P0 ghi 0.29 triệu; T0 gắn 19.52 với hàng domestic enterprises thuộc utilities | Bảng không khớp văn bản |
| Q03 | 37602 | T2: hàng average annual wages per employee trống | Không xác minh được |
| Q07 | 13.2 | P2 ghi khoảng 13%; T1: construction trống, 13.2 ở hàng kế | Có dấu hiệu lệch hàng |
| Q09 | 13.8 | T1: university degree có mức thay đổi -3.0 | Mâu thuẫn với gold |
| Q15 | -2.27 | P0 ghi khoảng +2.3%; T0 ghi +2.31% | Mâu thuẫn về giá trị và dấu |
| Q17 | 8.1 | T0: hàng cohort 2009 trống | Thiếu bằng chứng |
| Q18 | 9150 | Không tìm thấy giá trị 9150 trong tài liệu Gold | Không xác minh được |

Giới hạn: chưa đối chiếu các bảng với trang Statistics Canada nguyên thủy; chưa xác định công đoạn làm phát sinh sai lệch trong quá trình tạo DocLibRAG. Chưa thể khẳng định 16 câu Unclear đều không có đáp án hoặc gold sai. Việc audit chỉ dựa trên tài liệu Gold được tham chiếu; không đánh giá mọi tài liệu nhiễu.

### 2.4. Quyết định thực nghiệm

Giữ nguyên `Documents.json`, `test_qa.json`, gold answer và toàn bộ 40 câu hỏi trong đánh giá chính. Không sửa hoặc bổ sung dữ liệu theo gold answer, không loại câu Unclear để nâng điểm. Các nhãn audit chỉ dùng cho phân tích sau dự đoán, không đưa vào input của RAG. Chất lượng bảng có thể ảnh hưởng đến retrieval, representation và QA; khi phân tích lỗi cần tách trường hợp thiếu/sai bằng chứng khỏi lỗi truy xuất và suy luận của mô hình.

## 3. Traditional RAG — Baseline 1

Cấu hình: `corpus_type=6`, `ablation=naive`. Đoạn văn thô và bảng làm phẳng được embedding; chương trình cũng xuất BM25 pickle để đáp ứng giao diện nạp corpus, nhưng không sử dụng BM25 trong truy xuất. Dense retrieval chọn tài liệu; không dùng LLM reranker hoặc AST calculator. Bước sinh đáp án vẫn dùng prompt QA RECAP của repo.

Corpus:
- `src/Corpus/docrag_naive_emb.pkl`
- `src/Corpus/docrag_naive_bm25.pkl`

Chạy thử 3 câu thành công (Recall = Hit@1 = 100%; EM = F1 = 66,67%); không dùng kết quả thử làm kết quả chính thức. Sau đó chạy đủ 40 câu. Log xác nhận cấu hình `embedding_provider=local`, `embedding_model=intfloat/multilingual-e5-small`, LLM `openai/gpt-oss-120b`, `top_n_embedding=60`, `use_bm25=false`, `use_reranker=false`, `use_calculator=false`, `prompt_file=qa_RECAP.md`.

### 3.1. Kết quả và tình trạng thực thi

| Chỉ tiêu | Kết quả |
|---|---:|
| Số câu đánh giá | 40 |
| Stage 1 Recall | 39/40 (97,5%) |
| Top 1 Hit Rate (no rerank) | 29/40 (72,5%) |
| Correct | 11/40 |
| Exact Match | 27,5% |
| F1 | 27,5% |
| Thời gian retrieval của lượt hoàn thành | Khoảng 40 giây |
| Thời gian toàn bộ lượt chạy hoàn thành (có cache) | 131,76 giây |
| Tổng thời gian 3 lượt thực nghiệm chính có ghi log | 210,84 giây |
| Thời gian build corpus | Chưa nhận log |

Thời gian 210,84 giây là tổng 61,514 + 17,563 + 131,762 giây của ba lượt thực nghiệm chính (gồm hai lượt dừng do HTTP 413 và lượt hoàn thành); không gồm thời gian gián đoạn giữa các lượt, chạy thử, nâng cấp dịch vụ hay build corpus. Lượt hoàn thành có cache và không đại diện cho một lần chạy hoàn toàn từ đầu. Lần lỗi đường dẫn 0,313 giây không được tính vào tổng này.

### 3.2. API và khả năng resume

Lượt chính thức đầu tiên lưu được 3 phản hồi rồi gặp HTTP 413: Groq báo giới hạn TPM 8.000, request cần 10.146 token. Lượt chẩn đoán tiếp theo khôi phục cả 3 phản hồi nhưng vẫn gặp 413. Sau khi nâng cấp Developer theo xác nhận của người chạy, chạy lại cùng cấu hình và cache; không cần giới hạn context hoặc đổi model để xử lý lỗi này. Log lượt hoàn thành không ghi nhận lỗi 413 hoặc 429.

| Token/API | Lượt đầu (3 phản hồi) | Lượt hoàn thành (37 phản hồi mới) | Tổng usage được báo cáo |
|---|---:|---:|---:|
| Prompt tokens | 11.396 | 231.035 | 242.431 |
| Completion tokens | 1.548 | 28.017 | 29.565 |
| Tổng tokens | 12.944 | 259.052 | 271.996 |
| Phản hồi mới lưu | 3 | 37 | 40 |

Lượt hoàn thành: `cache_hits=3`, `new_saved=37`, `api_attempts=37`, `usage_missing=0`. Lượt chẩn đoán không có usage token được báo cáo. Tổng usage trên không bao gồm trial và không phải số tiền thực tế trên hóa đơn. Việc resume được xác nhận qua ba cache hit và 37 phản hồi mới.

Nguồn số liệu: log terminal thực nghiệm chính thức do người chạy cung cấp. Đã đối chiếu trực tiếp file `result/exp_baseline_naive/stage3_evaluate_output.json` với CSV audit (mục 6.2). Chưa có Stage 1/2 để xác định câu nào không xuất hiện trong tập ứng viên retrieval. Chưa có log xác nhận số chunk và `UID match: True` của hai pickle.

## 4. General RCL — Baseline 2

Cấu hình: `corpus_type=5`, `ablation=full`. General RCL biểu diễn bảng bằng tóm tắt hàng/cột không bảo toàn phân cấp cha như H-RCL. Dùng dense + BM25, LLM reranker, QA RECAP và AST calculator theo repo. Cấu hình dữ liệu và model phải giống baseline 1.

Corpus:
- `src/Corpus/docrag_general_emb.pkl`
- `src/Corpus/docrag_general_bm25.pkl`

Kết quả chính thức: `result/exp_general_rcl/stage3_evaluate_output.json`. Bản gửi để đối chiếu là `general_rcl_evaluate.json`; 40 câu hỏi, gold answer, số câu đúng và Hit@1 đều nhất quán với CSV audit và log (mục 6.4–6.6).

### 4.1. Xây dựng corpus

Log xác nhận chọn 31 tài liệu Gold và 69 distractors. Lượt build đầu dừng sau 2/100 tài liệu do phản hồi LLM không hoàn chỉnh (`finish_reason=length`); 5 phản hồi hợp lệ đã lưu cache. Sau đó thêm `max_completion_tokens=16384` vào hàm `_chat_with_retry()` trong `src/preprocess/utils.py` theo hướng dẫn sửa lỗi, rồi chạy lại. Lượt build hoàn thành báo `Finished building corpus!`. Thay đổi này cần được ghi lại và thống nhất với nhóm nếu dùng chung hàm sinh mô tả bảng; chưa có bản diff local để xác minh độc lập. Lượt hoàn thành không tái sử dụng cache của lượt thất bại (`cache_hits=0`). Không thay đổi tập QA hay gold answer.

| Chỉ tiêu | Lượt build dừng | Lượt build hoàn thành |
|---|---:|---:|
| Thời gian | 31,47 s | 1.696,34 s (28 phút 16,34 s) |
| API attempts | 6 | 394 |
| Phản hồi mới lưu | 5 | 394 |
| Prompt tokens | 13.790 | 764.973 |
| Completion tokens | 12.818 | 539.313 |
| Tổng token được báo cáo | 26.608 | 1.304.286 |

394 là số phản hồi LLM được lưu, không mặc định đồng nhất với số bảng. Chưa nhận output kiểm tra `UID match: True` và số chunk của hai file pickle.

### 4.2. Retrieval, reranking và QA

Log xác nhận `embedding_provider=local`, `embedding_model=intfloat/multilingual-e5-small`, các model LLM đều là `openai/gpt-oss-120b`, `top_n_embedding=60`, `top_n_bm25=40`, `max_rerank_tokens=4000`, `use_bm25=true`, `use_reranker=true`, `use_calculator=true`, `prompt_file=qa_RECAP.md`, `limit=40`, `ablation=full`.

| Chỉ tiêu | General RCL |
|---|---:|
| Stage 1 Recall | 38/40 (95%) |
| Hit@1 sau LLM reranking | 32/40 (80%) |
| Correct | 11/40 |
| Exact Match | 27,5% |
| F1 | 27,5% |
| Retrieval (theo progress bar) | Khoảng 12 s |
| LLM reranking (theo progress bar) | Khoảng 50 s |
| Toàn bộ lượt inference + eval | 162,07 s |
| API attempts / new_saved | 80 / 80 |
| Cache hits | 0 |
| Prompt tokens | 444.053 |
| Completion tokens | 49.941 |
| Tổng tokens | 493.994 |

Lượt build và inference thành công có tổng thời gian 1.858,41 s (30 phút 58,41 s), tổng usage 1.798.280 tokens. Nếu cộng lượt build thất bại, tổng thời gian các lượt có log là 1.889,87 s và usage được báo cáo là 1.824.888 tokens, không gồm thời gian nghỉ hoặc kiểm tra thủ công.

Chi phí ước tính theo đơn giá dùng trong trao đổi thực nghiệm ($0,33/triệu input, $0,71/triệu output, chưa xét provider prompt caching, thuế, phí hoặc hóa đơn thực tế): build thành công khoảng $0,6354; inference khoảng $0,1820; cộng hai lượt thành công khoảng $0,8174; cộng cả usage của lượt build thất bại khoảng $0,8310. Không coi số tiền này là hóa đơn Groq.

## 5. Kết quả thực nghiệm

| Cấu hình | Số QA đánh giá | Stage 1 Recall | Hit@1 | EM | F1 | Thời gian build | Thời gian inference + eval |
|---|---:|---|---|---|---|---|---|
| Traditional RAG | 40 | 97,5% | 72,5% | 27,5% | 27,5% | Chưa nhận log | 131,76 s (lượt resume); 210,84 s (tổng 3 lượt) |
| General RCL | 40 | 95% | 80% | 27,5% | 27,5% | 1.696,34 s (lượt thành công) | 162,07 s (không cache) |

So với Traditional RAG, General RCL giảm Stage 1 Recall 2,5 điểm phần trăm (39 xuống 38 câu), tăng Hit@1 7,5 điểm phần trăm (29 lên 32 câu), giữ nguyên EM/F1 và tổng 11 câu đúng. Hit@1 của Traditional là không reranking; Hit@1 của General là sau reranking. Log General không cung cấp Hit@1 trước reranking, nên chưa thể tách riêng tác động của reranker. Không so sánh trực tiếp thời gian lượt resume với một lượt chạy hoàn toàn mới mà không chú thích. Hai file đánh giá đã được đối chiếu với CSV audit. Chưa nhận xác nhận UID và số chunk của các corpus pickle; không có danh sách ứng viên Stage 1/2 để xác định chính xác từng lỗi recall.

## 6. Phân tích lỗi

### 6.1. Nhận xét sơ bộ Traditional RAG từ metrics tổng hợp

- 39 câu có tài liệu Gold trong tập ứng viên, trong đó 29 câu có Gold ở Top 1; 10 câu còn lại không có Gold ở Top 1 và 1 câu không truy xuất được Gold.
- Có 11/40 đáp án được chấm đúng. Vì chỉ có 11 câu đúng trên toàn bộ tập, ít nhất 18/29 câu có Gold ở Top 1 vẫn bị chấm sai. Đây là cận dưới, chưa phải số lỗi QA chính xác có điều kiện trên Top 1 đúng.
- Khoảng cách giữa Recall, Hit@1 và EM cho thấy chỉ truy xuất đúng tài liệu chưa đủ để đảm bảo câu trả lời đúng. Các yếu tố có thể liên quan: bảng phẳng, bằng chứng bị thiếu hoặc lệch hàng, suy luận, định dạng hoặc evaluator. Chưa thể quy lỗi riêng cho từng nguyên nhân từ số liệu tổng hợp.

### 6.2. Phân tích chi tiết Traditional RAG

Đối chiếu 40 dòng của `stage3_evaluate_output.json` với `result/dataset_audit/audit_40_questions.csv` (bản đã rà soát): toàn bộ câu hỏi và gold answer khớp. Dùng trường `judge` của evaluator gốc; không thay đổi nhãn đúng/sai. Đối chiếu trường `document_uid` của kết quả với UID Gold cho 29/40 khớp, trùng Hit@1 trong log; coi đây là tài liệu đã chọn cho QA. Không có danh sách ứng viên Stage 1/2 để xác định chính xác câu nào không được truy xuất trong top ứng viên.

| Nhãn bằng chứng | Tổng | UID khớp Gold | Hit@1 | Đúng | Sai | EM |
|---|---:|---:|---:|---:|---:|---:|
| Text | 12 | 12 | 100,00% | 8 | 4 | 66,67% |
| Table | 12 | 7 | 58,33% | 3 | 9 | 25,00% |
| Both | 0 | 0 | — | 0 | 0 | — |
| Unclear | 16 | 10 | 62,50% | 0 | 16 | 0,00% |
| Tổng | 40 | 29 | 72,5% | 11 | 29 | 27,5% |

| Cần tính toán | Tổng | UID khớp Gold | Đúng | EM |
|---|---:|---:|---:|---:|
| No | 31 | 24 | 11 | 35,48% |
| Yes | 7 | 4 | 0 | 0,00% |
| Unclear | 2 | 1 | 0 | 0,00% |

| Kết quả theo UID tài liệu được chọn | Đúng | Sai | Tổng |
|---|---:|---:|---:|
| UID khớp Gold | 11 | 18 | 29 |
| UID khác Gold | 0 | 11 | 11 |
| Tổng | 11 | 29 | 40 |

EM có điều kiện trên UID khớp Gold = 11/29 = 37,93%. 11 câu có UID khác Gold gồm Q05, Q06, Q10, Q14, Q16, Q17, Q18, Q19, Q23, Q27 và Q40; tất cả bị chấm sai. 18 câu UID khớp nhưng sai gồm Q03, Q04, Q07, Q08, Q09, Q11, Q12, Q13, Q15, Q20, Q22, Q24, Q25, Q26, Q28, Q33, Q35, Q36. 11 câu đúng gồm Q01, Q02, Q21, Q29, Q30, Q31, Q32, Q34, Q37, Q38, Q39.

Nhóm Text có 8/12 đúng, Table 3/12 đúng, Unclear 0/16 đúng. Trong 24 câu có nhãn Text hoặc Table, EM phân tích là 11/24 = 45,83%; đây chỉ là thống kê phân nhóm, không thay thế EM chính thức trên 40 câu. So sánh theo loại bằng chứng có thể bị ảnh hưởng bởi retrieval (12/12 Text nhưng chỉ 7/12 Table khớp UID Gold). Cả 7 câu cần tính toán bị chấm sai, gồm 4 câu đã chọn đúng tài liệu. Không thể quy toàn bộ lỗi nhóm tính toán cho thiếu calculator vì còn lỗi dữ liệu, chọn bằng chứng và truy xuất.

### 6.3. Ví dụ lỗi và hạn chế đánh giá

| Câu | Dự đoán | Gold | Quan sát |
|---|---|---|---|
| Q10 | 0.025 | 47.6 | UID khác Gold; tài liệu được chọn nói về MFP, không phải tăng trưởng đóng cửa doanh nghiệp. |
| Q03 | 23.8 | 37602 | UID đúng; hàng thu nhập trung bình thiếu số liệu, 23.8 là giá trị không phù hợp với đại lượng tiền. |
| Q12 | 0.88 (88%) | 88.2 | Văn bản P2 ghi 88%; dự đoán gần gold nhưng bị evaluator chấm sai. |
| Q13 | 0.82990 (82.990%) | 83.0 | Văn bản P3 ghi 83%; công thức 37315/44970 cho khoảng 82.978%, không hoàn toàn bằng direct answer. Sai theo evaluator gốc dù gần gold. |
| Q15 | 0.023 (2.3%) | -2.27 | P0 ghi tăng trưởng dương khoảng 2.3%; T0 ghi 2.31. Mâu thuẫn gold và tài liệu, chưa đối chiếu nguồn nguyên thủy. |
| Q20 | 3.637 | 7.680985 | Dùng 7535/2072 từ bảng có lệch hàng; đối chiếu tỷ lệ nắm giữ ở T1 gợi ý giá trị 15915/2072, nhưng cần thận trọng vì T0 có lỗi cấu trúc. |
| Q22 | -0.324 | 0.25 | Hai bảng mô hình khác nhau: T1 so CE với Canadian-born, T2 so CE với FE; câu hỏi không nêu rõ nhóm so sánh. |
| Q24 | 1.41860 | 0.6 | P2 ghi giảm 0.61 điểm phần trăm; mô hình lại chia 0.61/0.43, tính mức giảm tương đối. |
| Q35 | 0.122 (12.2%) | 25.4 | P1 ghi 12.2% cho nhóm Canadian-born owners; gold không khớp. |
| Q36 | 0.007 | 26.2 | P3 có đủ dữ liệu: 48.4% - 22.2% = 26.2 điểm phần trăm; dự đoán dùng sai hai giá trị (20.5 và 19.8). |

Evaluator có chấp nhận một số trường hợp khác định dạng phần trăm: Q02 dự đoán 0.019, gold 1.9, `judge=True`; nhưng Q12 và Q13 không được chấp nhận. Chưa kiểm tra chi tiết quy tắc chuẩn hóa/tolerance của mã evaluator, không kết luận evaluator sai chỉ dựa trên chênh lệch nhỏ. Giữ nguyên 11/40, EM=F1=27,5% trong báo cáo; không chấm lại hoặc sửa gold. Những ví dụ trên là chẩn đoán dựa trên prediction, UID, formula, tài liệu Gold và nhãn audit, không phải bằng chứng xác định chính xác quá trình suy luận của LLM. Các nhóm nguyên nhân có thể chồng lấp. Phân tích General RCL bên dưới áp dụng cùng cách đối chiếu để xác định thay đổi retrieval và QA; do nhiều thành phần pipeline thay đổi cùng lúc, không quy mọi cải thiện cho General RCL hoặc AST riêng lẻ.

### 6.4. Phân tích chi tiết General RCL và so sánh theo nhóm

Đối chiếu hai artifact với cùng CSV audit đã rà soát (`verified_audit/audit_40_questions.csv` trong bản phân tích; đường dẫn trên repo là `result/dataset_audit/audit_40_questions.csv`). So khớp theo thứ tự câu hỏi, văn bản câu hỏi và giá trị gold answer. Cả hai đều có 40/40 khớp. Dùng nguyên trường `judge` của evaluator; Hit@1 theo nhóm được tính bằng tỷ lệ `document_uid` của kết quả khớp UID Gold trong CSV. Số đúng/tổng dưới đây là EM theo nhóm, không phải F1 theo nhóm.

| Nhãn bằng chứng | Tổng | Traditional: UID đúng | Traditional: Đúng (EM) | General: UID đúng | General: Đúng (EM) | Chênh lệch EM |
|---|---:|---:|---:|---:|---:|---:|
| Text | 12 | 12/12 | 8/12 (66,67%) | 11/12 | 6/12 (50,00%) | -16,67 đpt |
| Table | 12 | 7/12 | 3/12 (25,00%) | 10/12 | 5/12 (41,67%) | +16,67 đpt |
| Both | 0 | — | — | — | — | — |
| Unclear | 16 | 10/16 | 0/16 (0%) | 11/16 | 0/16 (0%) | 0 đpt |
| Tổng | 40 | 29/40 | 11/40 (27,50%) | 32/40 | 11/40 (27,50%) | 0 đpt |

General RCL tăng Hit@1 của nhóm Table từ 58,33% lên 83,33% và tăng EM từ 25% lên 41,67%. Hai câu Table được sửa đúng là Q05, Q14, đều chuyển từ UID sai sang UID đúng. Hai câu Text mất điểm là Q02, Q39. Do đó, cải thiện ở Table được bù trừ bởi suy giảm ở Text. Không thể quy sự thay đổi riêng cho cách biểu diễn RCL vì cấu hình còn thay đổi BM25, reranking và calculator. Với 24 câu có nhãn Text hoặc Table, cả hai đạt 11/24 = 45,83%; đây chỉ là phân tích theo nhóm, không thay thế EM chính thức trên 40 câu. 16/16 câu Unclear đều bị chấm sai ở cả hai cấu hình; điều này không chứng minh cả 16 câu đều không thể trả lời hoặc gold đều sai.

| Cần tính toán | Tổng | Traditional: UID đúng | Traditional: Đúng | General: UID đúng | General: Đúng |
|---|---:|---:|---:|---:|---:|
| No | 31 | 24 | 11 (35,48%) | 27 | 11 (35,48%) |
| Yes | 7 | 4 | 0 (0%) | 3 | 0 (0%) |
| Unclear | 2 | 1 | 0 (0%) | 2 | 0 (0%) |

Không quan sát được mức cải thiện ở 7 câu cần tính toán theo nhãn audit. Trong General RCL có 34/40 bản ghi có `formula_ans` kiểu số; cả 34 đều có `predict_answer` bằng giá trị này. Tuy nhiên, có công thức được thực hiện không đồng nghĩa chọn đúng toán hạng hoặc đúng phép tính. Không suy ra calculator vô ích: kết quả còn phụ thuộc retrieval, dữ liệu và đơn vị, cỡ mẫu rất nhỏ.

### 6.5. So sánh từng câu (paired analysis)

| Chuyển đổi kết quả Judge | Số câu | ID |
|---|---:|---|
| Cả hai đúng | 9 | Q01, Q21, Q29, Q30, Q31, Q32, Q34, Q37, Q38 |
| Traditional sai → General đúng | 2 | Q05, Q14 |
| Traditional đúng → General sai | 2 | Q02, Q39 |
| Cả hai sai | 27 | Các câu còn lại |
| Tổng | 40 | — |

Hai baseline có 36/40 cùng trạng thái đúng/sai, 4/40 thay đổi; số câu được sửa đúng bằng số câu mất điểm. Không kết luận hai phương pháp có chất lượng hoàn toàn tương đương trên toàn bộ benchmark từ mẫu 40 câu này.

| Chuyển đổi UID tài liệu Top 1 | Số câu | ID (nếu đổi trạng thái) |
|---|---:|---|
| Cả hai khớp Gold | 26 | — |
| Traditional sai UID → General đúng UID | 6 | Q05, Q10, Q14, Q17, Q27, Q40 |
| Traditional đúng UID → General sai UID | 3 | Q04, Q08, Q39 |
| Cả hai khác Gold | 5 | — |
| Tổng | 40 | — |

Có 13/40 câu thay đổi UID được chọn, trong đó 9 câu đổi trạng thái khớp Gold và 4 câu đổi giữa các UID khác Gold. Hit@1 tăng ròng 3 câu (+7,5 đpt). Trong 6 câu được sửa UID đúng, chỉ Q05 và Q14 chuyển sang đáp án đúng.

| Kết quả theo UID | Traditional đúng | Traditional sai | General đúng | General sai |
|---|---:|---:|---:|---:|
| UID khớp Gold | 11 | 18 | 11 | 21 |
| UID khác Gold | 0 | 11 | 0 | 8 |
| Tổng | 11 | 29 | 11 | 29 |

EM có điều kiện trên UID khớp Gold lần lượt là 11/29 = 37,93% và 11/32 = 34,38%. Các tập câu có UID khớp không hoàn toàn giống nhau, nên không dùng chênh lệch này để kết luận QA General kém hơn một cách nhân quả. General RCL vẫn có 21/32 câu bị chấm sai khi đã chọn đúng tài liệu Gold. Không quy 21 lỗi này hoàn toàn cho LLM vì dữ liệu và quy tắc evaluator cũng có ảnh hưởng. Không có danh sách ứng viên Stage 1 để xác định chính xác từng câu bị thiếu Gold trong retrieval.

| Câu | Gold answer | Traditional | General | Quan sát |
|---|---|---|---|---|
| Q05 | 2000 | cannot determine (sai) | 2000 (đúng) | General chọn đúng UID theo audit. |
| Q14 | -0.605 | NA (sai) | 0.605 (đúng) | General chọn đúng UID; evaluator chấp nhận giá trị dương trong câu hỏi về mức độ thấp hơn. |
| Q02 | 1.9 | 0.019 (đúng) | 0.01896 (sai) | Cùng UID đúng; General dùng 17541/925374 ≈ 1.896% thay vì đọc 1.9% đã có. Gợi ý ảnh hưởng của độ chính xác làm tròn/chuẩn hóa khi chấm. |
| Q39 | 3.13 | 0.0313 (đúng) | 3.18788 (sai) | General chọn UID khác Gold; tính trung bình có trọng số từ số liệu không tương ứng câu hỏi. |
| Q10 | 47.6 | 0.025 (sai) | 0.47518 (sai) | UID đã được sửa; General tính (416−282)/282 ≈ 47.518%, gần 47.6% trong bảng, nhưng không được chấp nhận. |
| Q17 | 8.1 | none (sai) | none\ (sai) | UID được sửa, song dòng cohort 2009 của bảng Gold bị trống. |
| Q36 | 26.2 | 0.007 (sai) | 0.007 (sai) | Cùng UID đúng, cùng chọn sai toán hạng (20.5−19.8)/100 thay vì 48.4−22.2 điểm phần trăm. |

Q02, Q10 và Q13 cho thấy gần đúng về số học có thể vẫn bị chấm sai; Q14 cho thấy evaluator chấp nhận khác dấu trong một trường hợp. Chưa kiểm tra chi tiết implementation của evaluator nên không khẳng định quy tắc tolerance cụ thể hoặc mọi khác dấu đều được chấp nhận. Không thay đổi `judge`, không sửa gold, không lấy kết quả chấm thủ công thay cho metric chính thức. Các ví dụ chỉ minh họa quan sát từ output và audit, không phải truy vết suy luận nội bộ của mô hình.

### 6.6. Xác minh artifact và tính tái lập

Lần gửi file đầu tiên sau General RCL (`stage3_evaluate_output(1).json`) trùng từng byte với Traditional RAG, có 29 UID khớp Gold nên không nhất quán với Hit@1 32/40 của General. File mới `general_rcl_evaluate.json` đã giải quyết vấn đề: khác mã SHA-256, khớp đủ 40 câu hỏi và gold answer với CSV audit, đúng 11/40 và 32/40 UID khớp Gold. Không còn dùng bản gửi trùng để tính phân nhóm. Chưa xác định nguyên nhân cụ thể của việc gửi file trùng, nhưng artifact mới nhất quán với log.

| Kiểm tra | Traditional RAG | General RCL (file mới) |
|---|---:|---:|
| Số bản ghi | 40 | 40 |
| Câu hỏi/gold khớp audit | 40 | 40 |
| UID khớp Gold | 29 | 32 |
| Judge=True | 11 | 11 |
| Kích thước file (byte) | 16029 | 16091 |

SHA-256 Traditional RAG: `9121e631655f1f588e4622dc40d62b5e0efd879905a7516f8bdf41d8fdc1b41b`

SHA-256 General RCL: `bb3580acc64a2cfb99dc3a16c6083105ee264d3b2f6eddb3321b5de9bf6797d1`

Giữ nguyên dữ liệu đầu vào, cấu hình đã chạy và file kết quả. Các chỉ số Recall/F1 lấy từ log terminal; EM và Hit@1 được đối chiếu trực tiếp với JSON và CSV audit. Chưa xác nhận độc lập hash của file trên máy người chạy sau khi copy, số chunk và toàn bộ 100 UID của các pickle. Không cần chạy lại API để xác nhận các điểm này.

## 7. Kết luận và bàn giao

Trên mẫu 40 câu hỏi, General RCL (cấu hình full) có Hit@1 cao hơn Traditional RAG (80% so với 72,5%), đặc biệt ở nhóm Table; Recall giảm nhẹ (95% so với 97,5%). Hai cấu hình đạt EM và F1 giống nhau (27,5%), nhưng có hai câu được sửa đúng và hai câu mất điểm. Nhóm Table cải thiện từ 3/12 lên 5/12; nhóm Text giảm từ 8/12 xuống 6/12. Cả hai chưa giải quyết được nhóm Calculation Yes (0/7) và Unclear (0/16). Kết quả cho thấy cải thiện xếp hạng tài liệu chưa đủ để đảm bảo độ chính xác QA. Chất lượng bằng chứng, lựa chọn số liệu, cách tính và quy tắc đánh giá là các yếu tố cần xem xét. Không kết luận về hiệu quả riêng của từng module vì đây không phải ablation đơn biến; cỡ mẫu nhỏ và nhiều câu Unclear giới hạn khả năng khái quát hóa.

Trước khi commit: xác nhận bốn pickle chứa cùng 100 UID theo `selected_uids.json`, bổ sung log thống kê dataset và số chunk nếu có; kiểm tra bản CSV đã rà soát được lưu đúng vị trí; kiểm tra hash hai JSON trên máy tương ứng với artifact đã phân tích. Ghi nhận và thống nhất với nhóm thay đổi `max_completion_tokens=16384` trong `src/preprocess/utils.py` và bản vá resume phục vụ tái lập. Không tự commit các thay đổi source dùng chung nếu nhóm chưa thống nhất.

Danh sách file bàn giao dự kiến:

- `audit_dataset.py`
- `result/dataset_audit/audit_40_questions.csv`
- `result/dataset_audit/selected_uids.json`
- `result/baseline_summary.md`
- `result/exp_baseline_naive/stage3_evaluate_output.json`
- `result/exp_general_rcl/stage3_evaluate_output.json`

Giữ stage1/stage2/stage3 raw, log và corpus ở máy để có thể truy vết hoặc chia sẻ riêng cho nhóm khi cần; không commit API key, `.env`, `.mixrag_resume/`, `.venv/`, file pickle, file audit raw hay trial. Các file code dùng chung được review theo quy trình Git của nhóm. Chỉ stage các file dự kiến, kiểm tra `git diff --cached --stat` và nội dung trước khi commit.
