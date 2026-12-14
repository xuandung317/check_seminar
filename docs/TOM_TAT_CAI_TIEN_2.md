# Cải tiến 2 · Phân bổ ngân sách ngữ cảnh theo cấu trúc pháp lý

*Legal Structure-Aware Context Budgeting*

**Mục tiêu.** Trong hệ thống sinh câu trả lời có hỗ trợ truy xuất (RAG), Cải tiến 2 chọn các đoạn luật sau truy xuất và trước khi sinh câu trả lời. Mục tiêu là giảm số token đầu vào mà vẫn giữ đủ căn cứ pháp lý, kể cả phạm vi áp dụng và ngoại lệ.

## Xử lý một câu hỏi với B2-ViT5

```mermaid
flowchart TD
    Q["Câu hỏi"] --> R["Truy xuất và xếp hạng top-K Điều"]
    Q --> V["ViT5 dự đoán độ khó"]
    R --> K["Adaptive-k chọn số Điều khởi đầu"]
    V --> B["Tra ngân sách token đã hiệu chỉnh"]
    K --> S["ContextSelector chọn nhóm bằng chứng"]
    B --> S
    S --> P["Tạo prompt và kiểm tra giới hạn đầu vào"]
```

### 1. Truy xuất các Điều ứng viên

Qdrant hợp nhất hai bảng xếp hạng theo ngữ nghĩa (BGE-M3) và từ khóa (BM25) bằng Reciprocal Rank Fusion (RRF). Hệ thống gom tối đa 40 đoạn theo Điều, dùng BGE-reranker-v2-m3 xếp hạng lại tối đa 20 Điều rồi giữ **K Điều đứng đầu** (hiện tại K = 5).

### 2. Xác định phạm vi và ngân sách

**ViT5 Router.** Dự án vận dụng ý tưởng phân luồng theo độ khó của Adaptive-RAG [1] để chọn ngân sách token. ViT5 [2] nhận câu hỏi và chọn nhãn có xác suất cao nhất trong ba nhãn dễ, vừa, khó ở bước giải mã đầu tiên. Mỗi nhãn tương ứng với một ngân sách đã hiệu chỉnh trên tập validation, chỉ áp dụng cho phần căn cứ pháp lý.

**Adaptive-k** [3] chọn số Điều khởi đầu tại vị trí điểm xếp hạng giảm mạnh nhất. Ví dụ giả định, nếu khoảng giảm lớn nhất nằm giữa hạng 2 và hạng 3, bộ chọn bắt đầu với k = 2 và vẫn có thể xét các Điều xếp sau.

### 3. Ghép nhóm bằng chứng và tạo prompt

Dựa trên nguyên tắc bảo toàn cấu trúc pháp lý của StrucChunk [4], **ContextSelector** bắt đầu từ đoạn có điểm cao nhất của Điều đứng đầu, ghép thêm nội dung cha và các ngoại lệ được dẫn chiếu rõ ràng. Khi thiếu điều kiện, nghĩa vụ, chế tài hoặc ngoại lệ, bộ chọn xét các đoạn đã truy xuất, cùng Khoản, cùng Điều rồi các Điều xếp sau.

Bộ chọn chỉ thêm cả nhóm nếu vừa ngân sách và toàn bộ prompt không vượt **4.096 token**. Nếu chưa chọn được đoạn nào, B2-ViT5 thử mức ngân sách cao hơn nếu còn. Đầu ra là prompt gồm chỉ dẫn, câu hỏi và căn cứ đã chọn.

> **Ví dụ Q003 hỏi về trình tự đánh giá Kiểm soát viên.** Theo nhãn bằng chứng trong Golden QA, cần giữ cả câu dẫn Khoản 2, Điểm a và b của Khoản 2 cùng Khoản 4. Câu dẫn giúp xác định hai Điểm này áp dụng cho đối tượng nào.

---

## Chuẩn bị mô hình và đánh giá

### 1. Cố định đầu vào và chia dữ liệu

Truy xuất một lần cho **500 câu Golden QA**, lưu danh sách Điều và các đoạn luật tương ứng thành tập ứng viên cố định (frozen pool). Mọi phương án dùng chung tập này. Bằng chứng chuẩn chỉ dùng để chấm, không được bổ sung vào danh sách ứng viên.

Chia theo 430 nhóm Điều luật chính để các câu cùng Điều chính nằm trong cùng một tập. Giữ cân đối độ khó và số câu có ngoại lệ.

| Tập | Số câu | Mục đích |
|---|---:|---|
| Train | 350 | Tinh chỉnh khối cuối của bộ giải mã ViT5 để phân loại độ khó. |
| Validation | 50 | Chọn checkpoint có macro-F1 cao nhất và hiệu chỉnh ngân sách. |
| Test | 100 | Khóa cấu hình đã chọn rồi so sánh các phương án trên cùng câu hỏi. |

### 2. Hiệu chỉnh ngân sách token

**CER** là tỷ lệ đoạn bắt buộc còn nguyên, tính từng câu rồi lấy trung bình. **MEC** là tỷ lệ câu giữ đủ tất cả đoạn bắt buộc. Tokenizer Qwen đếm số token của toàn bộ đầu vào, gồm cả mẫu hội thoại.

Trên 50 câu validation, thử 22 mức từ 256 đến 2.048 token và 1.540 bộ ba tăng dần cho dễ, vừa, khó. Chọn cấu hình dùng ít token đầu vào trung bình nhất mà cả CER và MEC đều đạt ít nhất **95% mức tốt nhất của từng chỉ số**. B0, B1 và B2-no-router dùng chung một mức ngân sách cố định thỏa ngưỡng của từng phương án.

### 3. Thiết kế đánh giá

**E1** so sánh ba phương án trên cùng 100 câu kiểm thử và cùng tập ứng viên. Các chỉ số cần đo gồm CER, MEC và số token đầu vào trung bình mỗi câu.

| Phương án | Cách chọn ngữ cảnh | Ngân sách token |
|---|---|---|
| B0 | Xếp các đoạn theo điểm, chọn từ tối đa 3 Điều | Cố định |
| B1 | Chọn theo cấu trúc pháp lý, bắt đầu với tối đa 2 Điều | Cố định |
| B2-ViT5 | Chọn theo cấu trúc pháp lý, dùng Adaptive-k | Theo độ khó do ViT5 dự đoán |

**E2** đánh giá đóng góp của từng thành phần bằng cách lần lượt tắt chúng. Ví dụ, B2-no-router giữ Adaptive-k và cách chọn theo cấu trúc của B2-ViT5 nhưng dùng ngân sách cố định. So sánh hai phương án này giúp đánh giá tác động của việc cấp ngân sách theo độ khó.

Phạm vi đánh giá dừng ở mức bảo toàn bằng chứng trong prompt và số token đầu vào. Độ chính xác của câu trả lời do mô hình sinh ra nằm ngoài phạm vi thử nghiệm này.

---

## Cơ sở nghiên cứu và cách áp dụng

Các mốc token, ngưỡng 95% và cách chia dữ liệu là lựa chọn thực nghiệm của dự án.

### Adaptive-RAG — Phân bổ ngân sách theo độ khó

[1] S. Jeong, J. Baek, S. Cho, S. J. Hwang, and J. C. Park, “Adaptive-RAG: Learning to adapt retrieval-augmented large language models through question complexity,” in *Proc. 2024 Conf. North Amer. Chapter Assoc. Comput. Linguistics: Human Language Technologies (NAACL-HLT)*, vol. 1, Mexico City, Mexico, Jun. 2024, pp. 7036–7050, doi: [10.18653/v1/2024.naacl-long.389](https://doi.org/10.18653/v1/2024.naacl-long.389).

Adaptive-RAG dùng độ phức tạp của câu hỏi để chọn chiến lược truy xuất. **Cải tiến 2** giữ nguyên tập ứng viên đã truy xuất và dùng độ khó để chọn ngân sách token cho phần căn cứ pháp lý.

### ViT5 — Phân loại câu hỏi tiếng Việt

[2] L. Phan, H. Tran, H. Nguyen, and T. H. Trinh, “ViT5: Pretrained text-to-text transformer for Vietnamese language generation,” in *Proc. 2022 Conf. North Amer. Chapter Assoc. Comput. Linguistics: Human Language Technologies, Student Research Workshop*, Seattle, WA, USA, Jul. 2022, pp. 136–142, doi: [10.18653/v1/2022.naacl-srw.18](https://doi.org/10.18653/v1/2022.naacl-srw.18).

ViT5 là mô hình mã hóa và giải mã được huấn luyện trước trên văn bản tiếng Việt. **Cải tiến 2** tinh chỉnh khối cuối của bộ giải mã với nhãn độ khó từ Golden QA. Ở bước giải mã đầu tiên, mô hình chọn nhãn có xác suất cao nhất trong ba nhãn dễ, vừa và khó.

### Adaptive-k — Chọn số Điều luật khởi đầu

[3] C. Taguchi, S. Maekawa, and N. Bhutani, “Efficient context selection for long-context QA: No tuning, no iteration, just Adaptive-k,” in *Proc. 2025 Conf. Empirical Methods in Natural Language Processing (EMNLP)*, Suzhou, China, Nov. 2025, pp. 20105–20130, doi: [10.18653/v1/2025.emnlp-main.1017](https://doi.org/10.18653/v1/2025.emnlp-main.1017).

Adaptive-k tìm khoảng giảm lớn nhất giữa hai điểm tương đồng liên tiếp trong danh sách đã xếp hạng. **Cải tiến 2** áp dụng quy tắc này cho điểm xếp hạng của các Điều luật. Nếu còn thiếu căn cứ, bộ chọn có thể xét thêm các Điều xếp sau.

### StrucChunk — Giữ cấu trúc và dẫn chiếu pháp lý

[4] S. D. Singh, A. Tripathi, and G. D. Singh, “StrucChunk: Structure-aware retrieval for legal document RAG,” 2026, arXiv:2610.26313, doi: [10.48550/arXiv.2610.26313](https://doi.org/10.48550/arXiv.2610.26313).

StrucChunk bảo toàn ranh giới điều khoản và xử lý dẫn chiếu trước khi mã hóa. **Cải tiến 2** vận dụng nguyên tắc này sau truy xuất. Khi chọn một Điểm, bộ chọn xét cả câu dẫn của Khoản cha và các ngoại lệ được dẫn chiếu rõ ràng, rồi kiểm tra ngân sách cho cả nhóm.

### LegalBench-RAG — Đánh giá bằng chứng

[5] N. Pipitone and G. Houir Alami, “LegalBench-RAG: A benchmark for retrieval-augmented generation in the legal domain,” 2024, arXiv:2408.10343, doi: [10.48550/arXiv.2408.10343](https://doi.org/10.48550/arXiv.2408.10343).

LegalBench-RAG đánh giá khả năng truy xuất chính xác các đoạn văn bản pháp lý liên quan. **Cải tiến 2** dùng nhãn bằng chứng của Golden QA để đo tỷ lệ đoạn bắt buộc còn nguyên trong prompt (CER) và tỷ lệ câu giữ đủ bằng chứng (MEC).

### Lost in the Middle — Giới hạn của ngữ cảnh dài

[6] N. F. Liu *et al.*, “Lost in the middle: How language models use long contexts,” *Trans. Assoc. Comput. Linguistics*, vol. 12, pp. 157–173, 2024, doi: [10.1162/tacl_a_00638](https://doi.org/10.1162/tacl_a_00638).

Nghiên cứu cho thấy mô hình có thể khó khai thác thông tin nằm giữa ngữ cảnh dài. **Cải tiến 2** vì vậy theo dõi đồng thời số token đầu vào và mức bảo toàn bằng chứng. Thí nghiệm E1 chưa đo ảnh hưởng của vị trí thông tin đến câu trả lời.
