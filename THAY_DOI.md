# Cải tiến 2 · ViT5 và lựa chọn ngữ cảnh theo cấu trúc pháp lý

- Bộ chọn ngữ cảnh chỉ ghi nhận vai trò pháp lý khi nhóm bằng chứng vừa ngân sách. Nhóm con vẫn có thể được xét khi nhóm lớn bị loại. Khi còn thiếu bằng chứng, bộ chọn tìm trong KB truy xuất của các Điều khởi đầu.
- Dẫn chiếu cả Khoản lấy kèm các Điểm con có trong KB. Nếu nhiều chunk cùng khớp, bộ chọn ghi nhận dẫn chiếu mơ hồ. Bộ chấm trích dẫn đối chiếu chính xác Điều, Khoản và Điểm ở mức granular.
- Thêm ablation `B2-no-role-priority`, giữ bảo vệ dẫn chiếu. Báo cáo thêm Parent Recall, EOR, mẫu số, token context, tỷ lệ context rỗng, tăng ngân sách, thiếu bằng chứng, vượt ngân sách và tiết kiệm token.
- Hiệu chỉnh ngân sách trên validation cho từng checkpoint. Kiểm tra mã băm pool và checkpoint trước khi áp dụng ngân sách đã lưu. Thử thêm các ngưỡng 90%, 97,5% và 100% để đánh giá độ nhạy.
- Hai lần chạy dùng cùng frozen pool top-4 từ kho lưu trữ. [Checkpoint tham chiếu](results/vit5/reference/recalibrated/test/summary.csv) chọn epoch 4. [Lần huấn luyện lại](results/vit5/recalibrated/test/summary.csv) chọn epoch 6. Cấu hình xuất pool mới mặc định vẫn là top-5.

Xem [hướng dẫn chạy và cách đọc kết quả](HUONG_DAN_CAI_TIEN_2.md).
