# X-605-mean-own

**Trạng thái:** chờ chấm (chưa nộp)

**Giả thuyết:** Mỗi cách ghép (ridge, tối ưu AUC, tham lam, có cổng, nhiều túi) có nhiễu riêng. Trung bình của chúng ít nhất bằng cách tốt nhất và an toàn hơn trên private.

**Cách làm:** Mỗi cách ghép góp một file, chọn file trên 4 fold còn lại, rồi lấy trung bình đều cùng với file gốc. Không học trọng số. Cấu hình: equal mean of base, x601 greedy_own_half_p11, x602 auc_own_half_p11, x606 bag_own_members.

**Model đã dùng:** P-513-u6 (hoặc P-11 riêng) cùng file tốt nhất của X-601, X-602, X-603, X-606

| | |
|---|---|
| Điểm OOF | 0.837716 |
| So với file gốc | +0.000001 so với P-11 riêng, 3/5 fold tăng, cận dưới 95% -0.000004 |
| File gốc trên Kaggle | kernel mytivi268/x605-s6e12, file x605_mean_own_test.csv |
| sha256 | ae45efbdb40a5cae250e35fb98cc4664e339e6aec076e3e37301bd245fdff240 |
| Mã nguồn | EXEC/kernels/x605_mean.py |

Trong thư mục này: `submission.csv` (nộp thẳng được) và `model.py` (mã đã tạo ra file). Bản sao trên Kaggle, có thêm `result.json`: https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `3_CHO_CHAM/X-605-mean-own`.
