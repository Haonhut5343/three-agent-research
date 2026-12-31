# P-531-o-to-early

**Trạng thái:** chờ chấm (chưa nộp)

**Chú thích:** Vẫn so sánh bình thường, nhưng không dùng model này để nộp.

**Giả thuyết:** File tốt nhất gần như đứng yên khi thêm model, nên để có cơ hội khác trên private cần file cố ý lệch một chút về một phía mà OOF chỉ mất không quá 0.00003.

**Cách làm:** 0.88 P-11 riêng + 0.12 tám transformer nhỏ đời đầu.

**Model đã dùng:** P-11 riêng và 8 transformer nhỏ

| | |
|---|---|
| Điểm OOF | 0.837686 |
| So với file gốc | -0.000029 so với file gốc, cố ý lệch |
| File gốc trên Kaggle | kernel mytivi268/x531-s6e12, file p531_o_to_early_test.csv |
| sha256 | 62b8bead50b5c0e6227f2e1cede4bd3d0caa4c52ac9986010843fb43c06d413d |
| Mã nguồn | EXEC/kernels/x531_directions.py |

Trong thư mục này: `submission.csv` (nộp thẳng được) và `model.py` (mã đã tạo ra file). Bản sao trên Kaggle, có thêm `result.json`: https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `3_CHO_CHAM/P-531-o-to-early`.
