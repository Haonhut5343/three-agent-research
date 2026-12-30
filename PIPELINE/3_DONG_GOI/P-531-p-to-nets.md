# P-531-p-to-nets

**Giả thuyết:** File tốt nhất gần như đứng yên khi thêm model, nên để có cơ hội khác trên private cần file cố ý lệch một chút về một phía mà OOF chỉ mất không quá 0.00003.

**Cách làm:** 0.88 P-513-u6 + 0.12 ba mạng nhỏ.

**Model đã dùng:** P-513-u6 và ba mạng nơ-ron nhỏ

| | |
|---|---|
| Điểm OOF | 0.837876 |
| So với file gốc | -0.000024 on its base, on purpose (limit 0.00003) |
| Đã nộp chưa | S-23, public 0.83896 |
| File gốc trên Kaggle | kernel mytivi268/x531-s6e12, file p531_p_to_nets_test.csv |
| sha256 | 2be0406832be4461cdf7469d2fc2f13eae342e032e71f892859303a0bae49f94 |
| Mã nguồn | EXEC/kernels/x531_directions.py |

Trong gói: `submission.csv` (nộp thẳng được), `model.py` (mã đã tạo ra file), `MO_TA.md`, và `result.json` nếu có (trọng số, điểm từng fold).
