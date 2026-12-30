# P-531-o-to-gpt2

**Giả thuyết:** File tốt nhất gần như đứng yên khi thêm model, nên để có cơ hội khác trên private cần file cố ý lệch một chút về một phía mà OOF chỉ mất không quá 0.00003.

**Cách làm:** 0.68 P-11 riêng + 0.32 trung bình X-71 và X-72.

**Model đã dùng:** P-11 riêng và hai GPT-2

| | |
|---|---|
| Điểm OOF | 0.837688 |
| So với file gốc | -0.000027 on its base, on purpose (limit 0.00003) |
| Đã nộp chưa | chưa nộp |
| File gốc trên Kaggle | kernel mytivi268/x531-s6e12, file p531_o_to_gpt2_test.csv |
| sha256 | e9d20f58884b734fe66446aff14bdf5104008ec43a56c89733dbbb0024dfd1b5 |
| Mã nguồn | EXEC/kernels/x531_directions.py |

Trong gói: `submission.csv` (nộp thẳng được), `model.py` (mã đã tạo ra file), `MO_TA.md`, và `result.json` nếu có (trọng số, điểm từng fold).
