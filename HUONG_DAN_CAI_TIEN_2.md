# Cải tiến 2 · Phân bổ ngân sách ngữ cảnh theo cấu trúc pháp lý

Trong phương pháp **Legal Structure-Aware Context Budgeting**, [ViT5Router](src/context_budgeting/vit5_router.py) dự đoán độ khó của câu hỏi để cấp ngân sách token. [ContextSelector](src/context_budgeting/context_selector.py) chọn bằng chứng theo cấu trúc Điều, Khoản, Điểm trong ngân sách đó. Bước lựa chọn này gọi là **Structure-Aware Context Selection**.

Đây là đánh giá bảo toàn bằng chứng trong prompt. Mỗi policy dùng cùng tập ứng viên truy xuất đã lưu. Số token đầu vào gồm system prompt, câu hỏi, ngữ cảnh và chat template Qwen. Chi phí ViT5, thời gian sinh và độ chính xác của câu trả lời nằm ngoài thí nghiệm.

## Chạy lại từ checkpoint và frozen pool

Dùng Python 3.12 hoặc 3.13 tại thư mục gốc. Cần tệp `results/e1_real_retrieval/frozen_pools_all_500.json`, `vit5.safetensors` và `vit5.json` trong thư mục model tương ứng. Git bỏ qua frozen pool và trọng số. Gói `results/vit5/replay_inputs.zip` của lần chạy này chứa các đầu vào cần thiết cho hai checkpoint. Nếu dùng gói này, giải nén ở thư mục gốc của một bản mã nguồn sạch.

```bash
python -m pip install -c requirements.txt pydantic pyyaml numpy jinja2 torch transformers safetensors sentencepiece protobuf
python -m script.split_vit5
python -m script.evaluate_context_budgeting --calibration results/vit5/budget_calibration.json --out results/replay
python -m script.evaluate_context_budgeting --routers results/vit5/reference/models --calibration results/vit5/reference/budget_calibration.json --out results/replay_reference
```

Lần đầu cần tải `VietAI/vit5-base` và tokenizer `Qwen/Qwen2.5-7B-Instruct`. Khi chạy offline, dùng cache có sẵn hoặc truyền `--base` và `--tokenizer` trỏ tới thư mục cục bộ. Checkpoint chỉ chứa block decoder cuối. Phiên bản base được ghim trong `src/context_budgeting/vit5_router.py`. Checkpoint tham chiếu cũ có revision và thiếu mã băm trọng số base nên loader phát cảnh báo. Cả hai lần replay đều kiểm tra SHA-256 của pool và checkpoint theo tệp hiệu chỉnh.

## Chạy từ đầu

Có thể dùng [notebook Kaggle đầy đủ](notebook/run_e1_final_benchmark_kaggle.ipynb) với chỉ mục KB v3 hoặc [notebook chạy từ pool](notebook/run_vit5.ipynb). Notebook đầy đủ cài thư viện bằng `-r requirements.txt` và cài thêm `gdown`. Notebook chạy từ pool dùng `-c requirements.txt` để giới hạn phiên bản của các thư viện cần thiết. Khi đóng gói mã nguồn, đặt `requirements.txt` cùng cấp với thư mục `script/`.

Để chạy cục bộ, cài thư viện và chia tập theo các lệnh ở trên. Khi chưa có frozen pool, cần Qdrant với collection `vietnamese_legal_kb_v3` đã nạp và biến môi trường `QDRANT_URL`. Chỉ chạy bước xuất pool trong thư mục mới hoặc sau khi lưu riêng pool cũ.

```bash
python -m pip install -c requirements.txt qdrant-client sentence-transformers fastembed pyvi accelerate tqdm python-dotenv
python -m script.run_e1_kaggle_benchmark export-pools --config configs/export_pools.yaml --out-json results/e1_real_retrieval/frozen_pools_all_500.json
```

Cấu hình xuất mặc định dùng top-5. Hai báo cáo bên dưới dùng pool top-4 lưu trong `seminar.rar`. Khi cần tạo một pool mới với cùng K, thêm `--top-k-articles 4`. K giống nhau vẫn có thể cho tập ứng viên khác nhau. Nếu thay index, hãy dùng checkpoint truy xuất mới.

```bash
python -m script.train_vit5 --out results/retrain/models
python -m script.calibrate_context_budgets --routers results/retrain/models --out results/retrain/budget_calibration.json
python -m script.evaluate_context_budgeting --routers results/retrain/models --calibration results/retrain/budget_calibration.json
```

Khi không chỉ định ngân sách, script tìm `budget_calibration.json` cạnh thư mục models. Các lần chạy có hiệu chỉnh ghi vào `recalibrated/<split>`. Nếu dùng ngân sách thủ công hoặc không có tệp hiệu chỉnh, script ghi vào `manual/<split>`. Có thể đổi thư mục đầu ra bằng `--out`.

## Dữ liệu và phương pháp

Ghép dev 100 và test 400, kiểm tra trùng câu, ID và đối chiếu nội dung pool theo từng qid. Phân nhóm theo cặp ground_truth_law_id và ground_truth_article_id, ưu tiên nhóm lớn, lấy mẫu với seed 42 và hạn ngạch theo nhãn. 430 nhóm điều luật chính không giao nhau giữa các tập. Điều phụ và văn bản có thể lặp. Dữ liệu cũ đã được dùng để phát triển hệ thống nên đây là đánh giá nội bộ.

| Tập | Dễ | Vừa | Khó | Trong số khó có ngoại lệ | Tổng |
|---|---:|---:|---:|---:|---:|
| Train | 58 | 172 | 120 | 13 | 350 |
| Validation | 8 | 25 | 17 | 2 | 50 |
| Test | 17 | 49 | 34 | 4 | 100 |

ViT5 nhận tiền tố “độ khó” cùng câu hỏi, giới hạn 96 token. Ở bước giải mã đầu, lấy softmax trên ba token dễ, vừa, khó. Chọn nhãn có xác suất cao nhất và cấp lần lượt 768, 832 hoặc 1.792 token context. Dùng difficulty có sẵn làm nhãn. Đóng băng encoder và các trọng số ngoài khối decoder cuối. Cache biểu diễn encoder khi train. AdamW, lr 5e-5, batch 16, cross-entropy có trọng số nghịch đảo căn bậc hai tần số lớp. Chọn epoch có macro-F1 validation cao nhất trong 6 epoch. Ngân sách nêu trên thuộc checkpoint tham chiếu.

B0 giữ cơ chế cho phép chunk đầu vượt ngân sách context nếu toàn bộ prompt vẫn vừa giới hạn 4.096 token. B1 dùng hai Điều khởi đầu, B2-no-router dùng Adaptive-k. B2-ViT5 chọn ngân sách theo nhãn dự đoán và chỉ tăng mức khi chưa chọn được chunk nào.

Bộ chọn ngữ cảnh kiểm tra chi phí của cả nhóm phụ thuộc trước khi ghi nhận các vai trò đã có. Khi còn thiếu, bộ chọn xét ứng viên retrieval, các đoạn cùng Khoản, cùng Điều trong KB truy xuất rồi các Điều xếp sau. Dẫn chiếu đến cả Khoản đi kèm các Điểm con có trong KB. Nếu một khóa có nhiều đích, bộ chọn bỏ nhóm chưa phân giải được và ghi `ambiguous_reference`. Các danh sách dẫn chiếu phức tạp vẫn có thể cần kiểm tra thủ công qua trường `review`.

E2 gồm các biến thể tắt gom nhóm, nội dung cha, ưu tiên pháp lý, bảo vệ ngoại lệ, Adaptive-k và router. `B2-no-role-priority` chỉ tắt ưu tiên vai trò, còn `B2-no-legal` tắt cả ưu tiên vai trò và bảo vệ ngoại lệ.

## Chọn ngân sách trên validation

Adaptive-RAG dùng độ khó để chọn chiến lược truy xuất. LegalBench-RAG tập trung đo độ chính xác của các đoạn bằng chứng truy xuất trong miền pháp lý. Lost in the Middle quan sát thấy chất lượng trả lời có thể bão hòa khi tăng số tài liệu dù độ bao phủ của truy xuất còn tăng. Các kết quả này dẫn tới việc đo đồng thời CER, MEC và token đầu vào trên dữ liệu của dự án. [Adaptive-RAG](https://aclanthology.org/2024.naacl-long.389/) · [LegalBench-RAG](https://arxiv.org/abs/2408.10343) · [Lost in the Middle](https://aclanthology.org/2024.tacl-1.9/)

Trên 50 câu validation, dùng frozen pools, dự đoán thực tế từ checkpoint ViT5 và tokenizer Qwen. Quét 22 mốc từ 256 đến 2.048 token, gồm các mốc cũ, và thử 1.540 bộ ba tăng dần cho B2-ViT5. Với mỗi cách phân bổ, chọn ứng viên tốn ít token đầu vào nhất trong số các ứng viên đạt ít nhất 95% giá trị CER cao nhất và 95% giá trị MEC cao nhất quan sát trong phép quét. Ngân sách cố định phải đạt các ngưỡng đó cho từng policy B0, B1 và B2-no-router, rồi tối thiểu hóa trung bình token của cả ba. Mức 95% là tiêu chí đánh đổi được chọn cho phép hiệu chỉnh này. Tập test được dùng sau khi chốt mốc.

Mục `sensitivity` trong JSON còn ghi nghiệm ở các ngưỡng 90%, 95%, 97,5% và 100%. Giá trị null nghĩa là không có cấu hình đồng thời đạt các ngưỡng. Ngưỡng chính được giữ ở 95% cho cả hai lần chạy.

## Kết quả sau khi sửa bộ chọn ngữ cảnh

Hai lần chạy cùng sử dụng 100 câu test nội bộ và một frozen pool top-4. Ba tập khớp với dữ liệu lưu trữ theo ID, câu hỏi và nhãn độ khó. Mỗi checkpoint được hiệu chỉnh riêng trên 50 câu validation.

| Policy | Ngân sách context | CER | MEC | Token đầu vào TB | Bỏ sót ngoại lệ |
|---|---|---:|---:|---:|---:|
| B0 | 1.536 | 60,40% | 40% | 1.502,31 | 0/4 |
| B1 | 1.536 | 73,10% | 66% | 1.089,67 | 1/4 |
| B2-no-router | 1.536 | 73,10% | 66% | 1.065,18 | 1/4 |
| B2-ViT5 tham chiếu, epoch 4 | 768 / 832 / 1.792 | 70,98% | 61% | 893,85 | 1/4 |
| B2-ViT5 huấn luyện lại, epoch 6 | 448 / 1.792 / 2.048 | 71,93% | 64% | 1.006,60 | 0/4 |

[Báo cáo tham chiếu](results/vit5/reference/recalibrated/test/report.json) · [Hiệu chỉnh tham chiếu](results/vit5/reference/budget_calibration.json) · [Báo cáo huấn luyện lại](results/vit5/recalibrated/test/report.json) · [Hiệu chỉnh huấn luyện lại](results/vit5/budget_calibration.json)

So với B2-no-router, bản huấn luyện lại giảm trung bình 58,58 token/câu. Khoảng tin cậy bootstrap ghép cặp 95% cho chênh lệch token là [−109,36, −11,84]. MEC giảm 2 điểm phần trăm, với khoảng tin cậy [−7, +3] điểm phần trăm. Chỉ có 4 câu ngoại lệ, nên mỗi câu làm EOR thay đổi 25 điểm phần trăm. Việc đổi checkpoint đồng thời thay đổi dự đoán và ngân sách hiệu chỉnh, do đó không thể quy toàn bộ chênh lệch cho riêng bộ chọn ngữ cảnh.

`E1.csv` so sánh ba policy chính. `E2.csv` ghi các ablation. `per_question.jsonl` ghi từng câu và `routers.json` ghi ma trận nhầm lẫn theo thứ tự dễ, vừa, khó với hàng là nhãn thật. `report.json` phân nhóm theo K và trạng thái annotation. CER là tỷ lệ chunk bắt buộc còn nguyên, MEC là tỷ lệ câu giữ đủ toàn bộ bằng chứng. Parent recall và EOR chỉ tính trên các câu có yêu cầu tương ứng. Mức tiết kiệm token trong CSV lấy B0 làm mốc.

## Kiểm thử

Các test chạy offline. Bài kiểm tra E1/E2 dùng pool mẫu, giả lập mô hình và tokenizer, giữ nguyên bước chọn ngân sách, chọn bằng chứng, chấm điểm và xuất báo cáo. Test chấm LLM dùng câu trả lời mẫu. Test tra cứu điều luật cần `qdrant-client` và dùng client giả lập.

| File test Cải tiến 2 | Nội dung |
| --- | --- |
| `test_context_budgeting.py` | Baseline, bộ chọn ngữ cảnh, định tuyến ViT5 và hiệu chỉnh ngân sách |
| `test_e1_kaggle_benchmark.py` | Golden QA, chia tập, dữ liệu truy xuất và chạy E1/E2 |
| `test_improvement2_metrics.py` | Bảo toàn bằng chứng, trích dẫn LLM và thống kê báo cáo |

Lệnh sau chạy cả ba file cùng các test dùng chung trong `test_improvement2_common.py`.

```bash
python -m pip install -c requirements.txt pytest qdrant-client
python -m pytest -q tests/test_context_budgeting.py tests/test_e1_kaggle_benchmark.py tests/test_improvement2_metrics.py tests/test_improvement2_common.py
```

## Nguồn

- Long Phan, Hieu Tran, Hieu Nguyen, Trieu H. Trinh (2022). [ViT5: Pretrained Text-to-Text Transformer for Vietnamese Language Generation](https://aclanthology.org/2022.naacl-srw.18/). NAACL Student Research Workshop. [Checkpoint](https://huggingface.co/VietAI/vit5-base).
- Soyeong Jeong, Jinheon Baek, Sukmin Cho, Sung Ju Hwang, Jong Park (2024). [Adaptive-RAG: Learning to Adapt Retrieval-Augmented Large Language Models through Question Complexity](https://aclanthology.org/2024.naacl-long.389/). NAACL. Kế thừa ý tưởng định tuyến theo độ khó. Nhãn, cách tinh chỉnh, ngưỡng ngân sách và cách chọn context là thiết kế cho ParetoServe.
