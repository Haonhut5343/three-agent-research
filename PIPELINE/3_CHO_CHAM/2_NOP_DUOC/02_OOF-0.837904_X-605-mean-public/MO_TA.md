# X-605-mean-public

**Trạng thái:** chờ chấm (chưa nộp)

**Giả thuyết:** Mỗi cách ghép (ridge, tối ưu AUC, tham lam, có cổng, nhiều túi) có nhiễu riêng. Trung bình của chúng ít nhất bằng cách tốt nhất và an toàn hơn trên private.

**Cách làm:** Mỗi cách ghép góp một file, chọn file trên 4 fold còn lại, rồi lấy trung bình đều cùng với file gốc. Không học trọng số. Cấu hình: equal mean of base, x602 auc_all_half_u6, x606 bag_all_half_u6.

**Model đã dùng:** P-513-u6 (hoặc P-11 riêng) cùng file tốt nhất của X-601, X-602, X-603, X-606

| | |
|---|---|
| Điểm OOF | 0.837904 |
| So với file gốc | +0.000004 so với P-513-u6, 5/5 fold tăng, cận dưới 95% +0.000000 |
| File gốc trên Kaggle | kernel mytivi268/x605-s6e12, file x605_mean_public_test.csv |
| sha256 | 1ec97b73d186a6c5db52e5c388cfe8a6b9b907816f26a5c9767db3b8c0d4279c |
| Mã nguồn | EXEC/kernels/x605_mean.py |

Trong thư mục này: `submission.csv` (nộp thẳng được) và `model.py` (mã đã tạo ra file). Bản sao trên Kaggle, có thêm `result.json`: https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `3_CHO_CHAM/X-605-mean-public`.
