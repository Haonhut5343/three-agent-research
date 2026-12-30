# P-510-own50

**Trạng thái:** chờ chấm (chưa nộp)

**Giả thuyết:** Trộn stack riêng với 6 model sinh để bớt phụ thuộc trọng số đã học.

**Cách làm:** 0.5 P-10 riêng + 0.5 P-510-gen6.

**Model đã dùng:** P-10 riêng và 6 model sinh

| | |
|---|---|
| Điểm OOF | 0.837707 |
| So với file gốc | +0.000052 so với P-10 riêng (5/5 folds), -0.000155 so với P-10 có model công khai |
| File gốc trên Kaggle | kernel mytivi268/x501-s6e12, file p501_own50_gen6_test.csv |
| sha256 | 3268392b84c0f6a557c43c0bc5be26f7a4182d27229b209cdfb5264e15ed0c5e |
| Mã nguồn | EXEC/kernels/x501_public_readers.py |

Trong thư mục này: `submission.csv` (nộp thẳng được) và `model.py` (mã đã tạo ra file). Bản sao trên Kaggle, có thêm `result.json`: https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `3_CHO_CHAM/P-510-own50`.
