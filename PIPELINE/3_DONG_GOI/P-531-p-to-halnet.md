# P-531-p-to-halnet

**Giả thuyết:** File tốt nhất gần như đứng yên khi thêm model, nên để có cơ hội khác trên private cần file cố ý lệch một chút về một phía mà OOF chỉ mất không quá 0.00003.

**Cách làm:** 0.84 P-513-u6 + 0.16 HALNet và HALNet-G (công khai).

**Model đã dùng:** P-513-u6 và HALNet

| | |
|---|---|
| Điểm OOF | 0.837873 |
| So với file gốc | -0.000026 on its base, on purpose (limit 0.00003) |
| Đã nộp chưa | S-24, public 0.83895 |
| File gốc trên Kaggle | kernel mytivi268/x531-s6e12, file p531_p_to_halnet_test.csv |
| sha256 | a954b9cf7a1916642219b6e684c20f59e6d517300bc73eb75c52069a8133904d |
| Mã nguồn | EXEC/kernels/x531_directions.py |

Trong gói: `submission.csv` (nộp thẳng được), `model.py` (mã đã tạo ra file), `MO_TA.md`, và `result.json` nếu có (trọng số, điểm từng fold).
