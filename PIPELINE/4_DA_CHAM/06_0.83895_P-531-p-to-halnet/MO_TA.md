# P-531-p-to-halnet

**Trạng thái:** đã chấm, public **0.83895**, private **0.83892** (lượt S-24, 30/12 06:02)

**Giả thuyết:** File tốt nhất gần như đứng yên khi thêm model, nên để có cơ hội khác trên private cần file cố ý lệch một chút về một phía mà OOF chỉ mất không quá 0.00003.

**Cách làm:** 0.84 P-513-u6 + 0.16 HALNet và HALNet-G (công khai).

**Model đã dùng:** P-513-u6 và HALNet

| | |
|---|---|
| Điểm OOF | 0.837873 |
| So với file gốc | -0.000026 so với file gốc, cố ý lệch |
| File gốc trên Kaggle | kernel mytivi268/x531-s6e12, file p531_p_to_halnet_test.csv |
| sha256 | a954b9cf7a1916642219b6e684c20f59e6d517300bc73eb75c52069a8133904d |
| Mã nguồn | EXEC/kernels/x531_directions.py |

Trong thư mục này: `submission.csv` (nộp thẳng được) và `model.py` (mã đã tạo ra file). Bản sao trên Kaggle, có thêm `result.json`: https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `4_DA_CHAM/P-531-p-to-halnet`.
