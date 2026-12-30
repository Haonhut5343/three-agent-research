# X-612-x431s10010-u6-w20

**Trạng thái:** chờ chấm (chưa nộp)

**Giả thuyết:** Người đọc mới chỉ đáng giữ nếu ghép 0.1 hoặc 0.2 vào file tốt nhất làm AUC tăng ở mọi fold đã xong.

**Cách làm:** Trộn trọng số cố định 0.1 và 0.2 vào P-11 riêng và P-513-u6, đo trên các fold đã xong. Cấu hình: 0.8 base + 0.2 x431_gpt2_fast_s10010, folds [0, 1], alone [0.836791, 0.837173].

**Model đã dùng:** P-11 riêng hoặc P-513-u6 cùng GPT-2 X-461

| | |
|---|---|
| Điểm OOF | không có (học trên mọi dòng hoặc chưa đủ 5 fold) |
| So với file gốc | -0.000042 so với P-513-u6, 0/5 fold tăng, cận dưới 95% -0.000082 |
| Lưu ý | kém file gốc, không nên nộp |
| File gốc trên Kaggle | kernel mytivi268/x612-s6e12, file x612_x431s10010_u6_w20_test.csv |
| sha256 | 23c020c9db40840b0e0b3f6eb85e62bd1742ab2d2bd3bd5a2d5b303fef0d0e51 |
| Mã nguồn | EXEC/kernels/x612_harvest.py |

Trong thư mục này: `submission.csv` (nộp thẳng được) và `model.py` (mã đã tạo ra file). Bản sao trên Kaggle, có thêm `result.json`: https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `3_CHO_CHAM/X-612-x431s10010-u6-w20`.
