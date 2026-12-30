# X-611-x610-u6-w20

**Trạng thái:** chờ chấm (chưa nộp)

**Giả thuyết:** Người đọc mới chỉ đáng giữ nếu ghép 0.1 hoặc 0.2 vào file tốt nhất làm AUC tăng ở mọi fold đã xong.

**Cách làm:** Trộn trọng số cố định 0.1 và 0.2 vào P-11 riêng và P-513-u6, đo trên các fold đã xong. Cấu hình: 0.8 base + 0.2 x610_small_cpu_s1001, folds [0, 1, 2, 3, 4], alone [0.83609, 0.836081, 0.836001, 0.836918, 0.835538].

**Model đã dùng:** P-11 riêng hoặc P-513-u6 cùng X-610

| | |
|---|---|
| Điểm OOF | không có (học trên mọi dòng hoặc chưa đủ 5 fold) |
| So với file gốc | -0.000062 so với P-513-u6, 0/5 fold tăng, cận dưới 95% -0.000094 |
| Lưu ý | kém file gốc, không nên nộp |
| File gốc trên Kaggle | kernel mytivi268/x611-s6e12, file x611_x610_u6_w20_test.csv |
| sha256 | 7f698eec9e7bf9fd08f38a2fdc749b1e61cbcbb4c7cce70137fa35b5eac40905 |
| Mã nguồn | EXEC/kernels/x611_harvest.py |

Trong thư mục này: `submission.csv` (nộp thẳng được) và `model.py` (mã đã tạo ra file). Bản sao trên Kaggle, có thêm `result.json`: https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `3_CHO_CHAM/X-611-x610-u6-w20`.
