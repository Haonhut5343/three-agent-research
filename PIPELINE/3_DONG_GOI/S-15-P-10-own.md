# S-15-P-10-own

**Giả thuyết:** GPT-2 đã học sẵn đọc dữ liệu theo cách khác hẳn, nên thêm vào stack sẽ nâng điểm.

**Cách làm:** Ridge 0.0001, chỉ model tự train.

**Model đã dùng:** 36 model tự train, có X-71 (GPT-2 thứ tự 1)

| | |
|---|---|
| Điểm OOF | 0.837654 |
| So với file gốc | không đo |
| Đã nộp chưa | S-15, public 0.83891 |
| File gốc trên Kaggle | kernel mytivi268/p10-s6e12, file p10_own_0.0001_test.csv |
| sha256 |  |
| Mã nguồn | EXEC/kernels/p10.py |

Trong gói: `submission.csv` (nộp thẳng được), `model.py` (mã đã tạo ra file), `MO_TA.md`, và `result.json` nếu có (trọng số, điểm từng fold).
