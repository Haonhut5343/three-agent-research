# S-12-P-09-own

**Trạng thái:** đã chấm, public **0.83882**, private **0.8387** (lượt S-12, 26/12 14:21)

**Giả thuyết:** Thêm một túi thứ hai của X-63 với thứ tự cột khác để giảm nhiễu.

**Cách làm:** Ridge 0.0001, chỉ model tự train.

**Model đã dùng:** 35 model tự train, có X-63 và X-64

| | |
|---|---|
| Điểm OOF | 0.837528 |
| So với file gốc | không đo |
| File gốc trên Kaggle | kernel mytivi268/p09-s6e12, file p09_own_0.0001_test.csv |
| sha256 | 7c93f9867f9f80d8043aeae945da21b7f36588bb079aea6ed2236cb97640ce28 |
| Mã nguồn | EXEC/kernels/p09.py |

Trong thư mục này: `submission.csv` (nộp thẳng được) và `model.py` (mã đã tạo ra file). Bản sao trên Kaggle, có thêm `result.json`: https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `4_DA_CHAM/S-12-P-09-own`.
