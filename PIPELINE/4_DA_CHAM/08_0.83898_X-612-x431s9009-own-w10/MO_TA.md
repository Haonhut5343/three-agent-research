# X-612-x431s9009-own-w10

**Trạng thái:** đã chấm, public **0.83898**, private **0.83891** (lượt S-40, 31/12 05:46)

**Giả thuyết:** Người đọc mới chỉ đáng giữ nếu ghép 0.1 hoặc 0.2 vào file tốt nhất làm AUC tăng ở mọi fold đã xong.

**Cách làm:** Trộn trọng số cố định 0.1 và 0.2 vào P-11 riêng và P-513-u6, đo trên các fold đã xong. Cấu hình: 0.9 base + 0.1 x431_gpt2_fast_s9009, folds [0, 1, 2, 3, 4], alone [0.83684, 0.837652, 0.836113, 0.837549, 0.836686].

**Model đã dùng:** P-11 riêng hoặc P-513-u6 cùng GPT-2 X-461

| | |
|---|---|
| Điểm OOF | không có (học trên mọi dòng hoặc chưa đủ 5 fold) |
| So với file gốc | +0.000022 so với P-11 riêng, 5/5 fold tăng, cận dưới 95% +0.000009 |
| File gốc trên Kaggle | kernel mytivi268/x612-s6e12, file x612_x431s9009_own_w10_test.csv |
| sha256 | 757a0db9a9baa346b36936a97aa31c97cff1b5a60a98ff5c5f5056cb35f01105 |
| Mã nguồn | EXEC/kernels/x612_harvest.py |

Trong thư mục này: `submission.csv` (nộp thẳng được) và `model.py` (mã đã tạo ra file). Bản sao trên Kaggle, có thêm `result.json`: https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `4_DA_CHAM/X-612-x431s9009-own-w10`.
