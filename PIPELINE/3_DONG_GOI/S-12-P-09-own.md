# S-12-P-09-own

**Giả thuyết:** Thêm một túi thứ hai của X-63 với thứ tự cột khác để giảm nhiễu.

**Cách làm:** Ridge 0.0001, chỉ model tự train.

**Model đã dùng:** 35 model tự train, có X-63 và X-64

| | |
|---|---|
| Điểm OOF | 0.837528 |
| So với file gốc | không đo |
| Đã nộp chưa | S-12, public 0.83882 |
| File gốc trên Kaggle | kernel mytivi268/p09-s6e12, file p09_own_0.0001_test.csv |
| sha256 | 7c93f9867f9f80d8043aeae945da21b7f36588bb079aea6ed2236cb97640ce28 |
| Mã nguồn | EXEC/kernels/p09.py |

Trong gói: `submission.csv` (nộp thẳng được), `model.py` (mã đã tạo ra file), `MO_TA.md`, và `result.json` nếu có (trọng số, điểm từng fold).
