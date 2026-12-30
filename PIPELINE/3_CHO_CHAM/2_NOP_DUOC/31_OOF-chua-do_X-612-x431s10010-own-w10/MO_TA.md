# X-612-x431s10010-own-w10

**Trạng thái:** chờ chấm (chưa nộp)

**Giả thuyết:** Người đọc mới chỉ đáng giữ nếu ghép 0.1 hoặc 0.2 vào file tốt nhất làm AUC tăng ở mọi fold đã xong.

**Cách làm:** Trộn trọng số cố định 0.1 và 0.2 vào P-11 riêng và P-513-u6, đo trên các fold đã xong. Cấu hình: 0.9 base + 0.1 x431_gpt2_fast_s10010, folds [0, 1], alone [0.836791, 0.837173].

**Model đã dùng:** P-11 riêng hoặc P-513-u6 cùng GPT-2 X-461

| | |
|---|---|
| Điểm OOF | không có (học trên mọi dòng hoặc chưa đủ 5 fold) |
| So với file gốc | +0.000005 so với P-11 riêng, 2/5 fold tăng, cận dưới 95% -0.000015 |
| File gốc trên Kaggle | kernel mytivi268/x612-s6e12, file x612_x431s10010_own_w10_test.csv |
| sha256 | 9fd4170d2f8605d648d5df284c77640cd3d7fc7fe04edc3c857ea5db48eddcaa |
| Mã nguồn | EXEC/kernels/x612_harvest.py |

Trong thư mục này: `submission.csv` (nộp thẳng được) và `model.py` (mã đã tạo ra file). Bản sao trên Kaggle, có thêm `result.json`: https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `3_CHO_CHAM/X-612-x431s10010-own-w10`.
