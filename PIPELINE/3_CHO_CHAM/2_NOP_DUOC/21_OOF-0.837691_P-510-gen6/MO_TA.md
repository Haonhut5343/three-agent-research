# P-510-gen6

**Trạng thái:** chờ chấm (chưa nộp)

**Giả thuyết:** Sáu model sinh tốt nhất (của mình và công khai) với trọng số cố định, không học gì.

**Cách làm:** 0.2 x X-63, X-64, gentf_fixed_bag4; 0.133 x X-71, gpt2_own, GPT-2 của vedant26s.

**Model đã dùng:** 6 model sinh

| | |
|---|---|
| Điểm OOF | 0.837691 |
| So với file gốc | +0.000036 so với P-10 riêng, -0.000171 so với P-10 có model công khai |
| File gốc trên Kaggle | kernel mytivi268/x501-s6e12, file p501_gen6_test.csv |
| sha256 | 0ba88d5c19dd334bc8ad5c42693706154fad1f198aa6823dd5073929f4b92ff9 |
| Mã nguồn | EXEC/kernels/x501_public_readers.py |

Trong thư mục này: `submission.csv` (nộp thẳng được) và `model.py` (mã đã tạo ra file). Bản sao trên Kaggle, có thêm `result.json`: https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `3_CHO_CHAM/P-510-gen6`.
