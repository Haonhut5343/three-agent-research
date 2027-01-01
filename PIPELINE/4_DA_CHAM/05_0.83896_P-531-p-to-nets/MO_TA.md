# P-531-p-to-nets

**Trạng thái:** đã chấm, public **0.83896**, private **0.83892** (lượt S-23, 29/12 06:02)

**Giả thuyết:** File tốt nhất gần như đứng yên khi thêm model, nên để có cơ hội khác trên private cần file cố ý lệch một chút về một phía mà OOF chỉ mất không quá 0.00003.

**Cách làm:** 0.88 P-513-u6 + 0.12 ba mạng nhỏ.

**Model đã dùng:** P-513-u6 và ba mạng nơ-ron nhỏ

| | |
|---|---|
| Điểm OOF | 0.837876 |
| So với file gốc | -0.000024 so với file gốc, cố ý lệch |
| File gốc trên Kaggle | kernel mytivi268/x531-s6e12, file p531_p_to_nets_test.csv |
| sha256 | 2be0406832be4461cdf7469d2fc2f13eae342e032e71f892859303a0bae49f94 |
| Mã nguồn | EXEC/kernels/x531_directions.py |

Trong thư mục này: `submission.csv` (nộp thẳng được) và `model.py` (mã đã tạo ra file). Bản sao trên Kaggle, có thêm `result.json`: https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `4_DA_CHAM/P-531-p-to-nets`.
