# Cải tiến 2: Phân bổ ngân sách ngữ cảnh theo cấu trúc pháp lý

> **Bản lưu lịch sử** dùng bộ định tuyến theo luật và tập test 400 câu. Phiên bản dùng ViT5 và bộ chọn ngữ cảnh theo cấu trúc pháp lý có tập test 100 câu. Xem [hướng dẫn hiện tại](../HUONG_DAN_CAI_TIEN_2.md).

## Mục tiêu

Phân bổ ngân sách context theo cấu trúc pháp lý nhằm giảm token đầu vào và bảo toàn bằng chứng cần thiết, bao gồm nội dung cha và ngoại lệ.

## Workflow xử lý

Cải tiến nằm giữa retrieval và generation: nhận câu hỏi, các điều luật hoặc chunk ứng viên và bảng tra cứu chunk trong knowledge base (KB); trả về context, prompt và thông tin chẩn đoán.

`Query + retrieval candidates + KB → chuẩn hóa → scoring → chọn budget → exception guardrail → packing → prompt + diagnostics`

1. **Chuẩn hóa ứng viên:** làm phẳng kết quả từ cấp điều luật xuống chunk, loại trùng theo `chunk_id` và xây dựng bảng tra cứu chunk. Với nhiều điều luật, điểm chunk kết hợp điểm tương đối của chunk và độ liên quan cấp điều để giữ ảnh hưởng của article ranking.
2. **Evidence scoring:** chấm điểm ứng viên bằng điểm retrieval đã chuẩn hóa, độ khớp từ vựng giữa câu hỏi và chunk (có xét nội dung cha), cùng các tín hiệu pháp lý như ngoại lệ, xử phạt và nghĩa vụ. B0 chỉ dùng điểm retrieval; B1 và B2 bật legal priority.
3. **Budget selection:** B0 và B1 dùng fixed context budget. B2 dùng bộ ước lượng dựa trên luật (*rule-based*) để phân loại `easy` / `medium` / `hard`, dựa vào câu hỏi và cấu trúc tập ứng viên; mỗi mức có context budget, giới hạn số điều luật và ngưỡng điểm truy xuất tương ứng.
4. **Exception guardrail:** với B1/B2, bổ sung hoặc tăng ưu tiên cho chunk có ngoại lệ trong hai điều luật dẫn đầu nếu chunk có trong bảng tra cứu. Các quy tắc liên quan khi packing hạn chế việc loại bỏ ngoại lệ phù hợp; guardrail không bảo đảm giữ được mọi ngoại lệ.
5. **Structure-aware packing:** sắp xếp và chọn chunk theo điểm, đồng thời mở rộng chuỗi cha–con khi chính sách cho phép. Nếu đơn vị pháp lý không vừa, hệ thống có thể trích xuất span theo ranh giới pháp lý hoặc áp dụng *soft overflow* có kiểm soát; không âm thầm giữ chunk con bằng cách bỏ chunk cha trong đơn vị đã mở rộng.
6. **Render và kiểm tra hard cap:** định dạng context theo điều luật và tạo prompt. Context budget là ngân sách mục tiêu cho phần căn cứ pháp lý; *model input hard cap* giới hạn toàn bộ prompt, gồm system prompt, câu hỏi và chat template. Nếu prompt vượt hard cap, hệ thống đóng gói lại với ngân sách chặt hơn; trường hợp vẫn vượt, thử context rỗng hoặc báo lỗi nếu ngay cả prompt rỗng cũng không vừa. Kết quả lưu thêm token count, chunk/span được chọn, overflow và trạng thái hard cap.

Ba chính sách được so sánh trên cùng tập ứng viên truy xuất:

- **B0 – Fixed Top-K:** chọn theo thứ hạng truy xuất với ngân sách cố định, không mở rộng cấu trúc cha–con hay ưu tiên pháp lý.
- **B1 – Structure-Aware Fixed:** dùng ngân sách cố định; nhóm theo cấu trúc pháp lý, mở rộng nội dung cha, ưu tiên bằng chứng và bảo vệ ngoại lệ.
- **B2 – Structure-Aware Adaptive:** dùng các cơ chế của B1 và điều chỉnh ngân sách theo độ khó ước lượng của câu hỏi: dễ, trung bình hoặc khó.

## Thiết lập thí nghiệm E1

1. Truy xuất và lưu cố định tập ứng viên E0 (*frozen retrieval pools*) cho các câu dev và test.
2. Dùng 100 câu dev để hiệu chỉnh ngân sách theo tỷ lệ token Qwen so với ước lượng theo từ. Ngân sách context thu được: cố định **630 token**; B2 dễ/trung bình/khó tương ứng **370/520/660 token**.
3. Đánh giá B0, B1 và B2 trên cùng pools bằng tokenizer `Qwen/Qwen2.5-7B-Instruct`, giới hạn đầu vào 4.096 token, với 1.000 lần lấy mẫu bootstrap. Kết quả chính dùng **400 câu test**; tập 500 câu gồm cả dev và test chỉ dùng để mô tả tổng hợp.

| Metric | Ý nghĩa | Chiều tốt hơn |
|---|---|---|
| **CER** | Tỷ lệ trung bình các chunk bằng chứng bắt buộc được giữ nguyên trong context của mỗi câu. | Cao hơn |
| **MEC** | Tỷ lệ câu giữ đủ mọi chunk bằng chứng bắt buộc. | Cao hơn |
| **ParRec** | Tỷ lệ giữ nội dung cha, tính trên các câu có yêu cầu nội dung cha. | Cao hơn |
| **EOR** | Tỷ lệ bỏ sót ngoại lệ trong nhóm được đánh giá ngoại lệ. | Thấp hơn |
| **CtxTok** | Số token trung bình của phần context được đếm bằng tokenizer. | Thấp hơn |
| **InTok** | Số token trung bình của prompt được đếm bằng tokenizer; không bao gồm token sinh đầu ra. | Thấp hơn |
| **Save%** | Tỷ lệ giảm InTok trung bình so với B0 trên cùng tập dữ liệu. | Cao hơn |

## Kết quả E1

Kết quả chính trên **test 400 câu**; E0 article recall của tập ứng viên là **89,5%**.

| Policy | CER | MEC | ParRec | EOR ↓ | CtxTok ↓ | InTok ↓ | Save% |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0 | 0,5722 | 0,3800 | 0,139 | 0,267 | 576,0 | 834,6 | 0,0% |
| B1 | 0,6988 | 0,5850 | 0,696 | 0,333 | 572,6 | 831,2 | 0,4% |
| B2 | 0,6890 | 0,5775 | 0,681 | 0,267 | 523,6 | 782,2 | 5,9% |

### Phân tích kết quả test

- **B1 so với B0:** tổ hợp cơ chế structure-aware giữ được nhiều bằng chứng và nội dung cha hơn.
- **B2 so với B1:** giảm token đầu vào và đạt điều kiện không kém hơn theo CER trong kiểm định RQ3, dù CER và MEC trung bình giảm nhẹ.
- **Hạn chế:** B2 vẫn bỏ sót một số ngoại lệ và bộ ước lượng độ khó còn có thể cải thiện. Kết quả chỉ phản ánh chất lượng context, chưa đánh giá câu trả lời sinh ra.

## Phạm vi và hạn chế

Đây là đánh giá bảo toàn bằng chứng trong context, với pool E0 thực tế được cố định; không chạy sinh câu trả lời hay chấm chất lượng câu trả lời. Vì vậy, kết quả RQ3 là **proxy theo CER**, chưa chứng minh chất lượng trả lời hoặc hiệu năng phục vụ đầu cuối. EOR của B2 trên test vẫn là **26,7%** trong nhóm được đánh giá ngoại lệ; khả năng giữ ngoại lệ còn cần cải thiện.
