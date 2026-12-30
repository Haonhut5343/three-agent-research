# P-531-o-to-split

**Giả thuyết:** File tốt nhất gần như đứng yên khi thêm model, nên để có cơ hội khác trên private cần file cố ý lệch một chút về một phía mà OOF chỉ mất không quá 0.00003.

**Cách làm:** 0.68 P-11 riêng + 0.32 trung bình X-63 và X-64.

**Model đã dùng:** P-11 riêng và hai transformer sinh

| | |
|---|---|
| Điểm OOF | 0.837687 |
| So với file gốc | -0.000028 on its base, on purpose (limit 0.00003) |
| Đã nộp chưa | chưa nộp |
| File gốc trên Kaggle | kernel mytivi268/x531-s6e12, file p531_o_to_split_test.csv |
| sha256 | 61a384c87de64d750ad8777ab16d9c699f5a45abfc2324e11cde6dcc3fa34966 |
| Mã nguồn | EXEC/kernels/x531_directions.py |

Trong gói: `submission.csv` (nộp thẳng được), `model.py` (mã đã tạo ra file), `MO_TA.md`, và `result.json` nếu có (trọng số, điểm từng fold).
