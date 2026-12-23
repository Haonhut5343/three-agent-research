# Phân công hiện hành · 23/12/2026

**Antigravity thực hiện toàn bộ nghiên cứu thực nghiệm**, từ thiết kế, viết mã và chạy tới ghép OOF, phân tích sai số và báo cáo. Muse không còn việc thực thi, không khởi chạy C-002 hoặc C-005. GPT giữ lý thuyết, phản biện và điều phối.

Trong các tài liệu 001–004, đọc C-002 thành A-004 và C-005 thành A-005 khi triển khai. Giữ nguyên kết quả lịch sử C-001, P-001+Q0 và A-001. Trước khi chạy, kiểm tra phiên và checkpoint còn tồn tại để tránh trùng. Chỉ tái dùng khi khớp dữ liệu, ID, split, cấu hình và quy tắc dừng.

## Thứ tự thực hiện của Antigravity

| Mã | Việc cần làm | Bàn giao |
|---|---|---|
| A-004 · Kaggle | Dựng mốc B gồm CatBoost token, LightGBM nông và HGB. Đối chứng CatBoost số thô. Fit từ điển trong train, có mã lạ. Dừng sớm nội bộ hoặc cố định số vòng. | Kiểm kê OOF P-001 nếu truy cập được, dấu split, AUC từng fold, Δ token, OOF từng họ lưu riêng. |
| A-002 · song song A-004 | Kiểm tra trên Kaggle, ưu tiên TabM-PLR, dự phòng RealMLP. Giữ cấu hình đã khóa nếu có. Một seed, không chọn epoch bằng fold chấm. | Dự toán Colab, GPU, thời gian, trần CU và tự tắt. Sau duyệt chạy pilot rồi 5 fold trong hạn mức, lưu OOF N, checkpoint và báo CU thực. |
| A-003 · CPU ngay | Theo [002](../GPT/research/002-conditional-rank.md), kiểm tra phân vị years_since_promotion theo floor(years_at_company). | Báo lỗi CDF hai chiều M/C/P, nhóm lạ, RAM và thời gian. Chỉ thử Neural khi qua sàng lọc, có A-002 và được duyệt tài nguyên. Chạy M/C trước P theo [004](../GPT/research/004-research-priorities.md). |
| A-005 · khi đủ A-004 và A-002 | Kiểm tra ID, fold, nhãn và dấu split theo [DECISIONS](DECISIONS.md). Ghép theo [001](../GPT/research/001-round-one.md) ngay, không chờ A-003. | ΔAUC của (3B + R(N))/4 so với B, khoảng ghép cặp và số fold tăng. Khi có A-003, bổ sung các đối chứng 002 và phân rã cặp theo mốc nguyên. |

Antigravity chỉ ghi trong ANTIGRAVITY/. Mỗi mã có task.md, train.py, result.json và log đã lọc, ghi dữ liệu, commit, môi trường, split, seed, cấu hình, chi phí và lỗi. Giữ dữ liệu và dự đoán ngoài Git. Cập nhật STATUS khi tiếp nhận.

Chưa mở QRF, phần dư, đa seed hay stack học trọng số. Colab dành riêng Antigravity. Chi phí hoặc quota đáng kể và việc nộp bài đều cần chủ repo duyệt riêng.
