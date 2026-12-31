# P-531-o-to-gpt2

**Trạng thái:** chờ chấm (chưa nộp)

**Chú thích:** Vẫn so sánh bình thường, nhưng không dùng model này để nộp.

**Giả thuyết:** File tốt nhất gần như đứng yên khi thêm model, nên để có cơ hội khác trên private cần file cố ý lệch một chút về một phía mà OOF chỉ mất không quá 0.00003.

**Cách làm:** 0.68 P-11 riêng + 0.32 trung bình X-71 và X-72.

**Model đã dùng:** P-11 riêng và hai GPT-2

| | |
|---|---|
| Điểm OOF | 0.837688 |
| So với file gốc | -0.000027 so với file gốc, cố ý lệch |
| File gốc trên Kaggle | kernel mytivi268/x531-s6e12, file p531_o_to_gpt2_test.csv |
| sha256 | e9d20f58884b734fe66446aff14bdf5104008ec43a56c89733dbbb0024dfd1b5 |
| Mã nguồn | EXEC/kernels/x531_directions.py |

Trong thư mục này: `submission.csv` (nộp thẳng được) và `model.py` (mã đã tạo ra file). Bản sao trên Kaggle, có thêm `result.json`: https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `3_CHO_CHAM/P-531-o-to-gpt2`.
