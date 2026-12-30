# X-611-x610-own-w10

**Trạng thái:** chờ chấm (chưa nộp)

**Giả thuyết:** Người đọc mới chỉ đáng giữ nếu ghép 0.1 hoặc 0.2 vào file tốt nhất làm AUC tăng ở mọi fold đã xong.

**Cách làm:** Trộn trọng số cố định 0.1 và 0.2 vào P-11 riêng và P-513-u6, đo trên các fold đã xong. Cấu hình: 0.9 base + 0.1 x610_small_cpu_s1001, folds [0, 1, 2, 3, 4], alone [0.83609, 0.836081, 0.836001, 0.836918, 0.835538].

**Model đã dùng:** P-11 riêng hoặc P-513-u6 cùng X-610

| | |
|---|---|
| Điểm OOF | không có (học trên mọi dòng hoặc chưa đủ 5 fold) |
| So với file gốc | -0.000002 so với P-11 riêng, 3/5 fold tăng, cận dưới 95% -0.000018 |
| File gốc trên Kaggle | kernel mytivi268/x611-s6e12, file x611_x610_own_w10_test.csv |
| sha256 | c4021cbeac2a79e1c6627c90b22e0383ec4e82f37fe281e8f11642bdc6626ef8 |
| Mã nguồn | EXEC/kernels/x611_harvest.py |

Trong thư mục này: `submission.csv` (nộp thẳng được) và `model.py` (mã đã tạo ra file). Bản sao trên Kaggle, có thêm `result.json`: https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `3_CHO_CHAM/X-611-x610-own-w10`.
