# P-531-o-to-early

**Giả thuyết:** File tốt nhất gần như đứng yên khi thêm model, nên để có cơ hội khác trên private cần file cố ý lệch một chút về một phía mà OOF chỉ mất không quá 0.00003.

**Cách làm:** 0.88 P-11 riêng + 0.12 tám transformer nhỏ đời đầu.

**Model đã dùng:** P-11 riêng và 8 transformer nhỏ

| | |
|---|---|
| Điểm OOF | 0.837686 |
| So với file gốc | -0.000029 on its base, on purpose (limit 0.00003) |
| Đã nộp chưa | chưa nộp |
| File gốc trên Kaggle | kernel mytivi268/x531-s6e12, file p531_o_to_early_test.csv |
| sha256 | 62b8bead50b5c0e6227f2e1cede4bd3d0caa4c52ac9986010843fb43c06d413d |
| Mã nguồn | EXEC/kernels/x531_directions.py |

Trong gói: `submission.csv` (nộp thẳng được), `model.py` (mã đã tạo ra file), `MO_TA.md`, và `result.json` nếu có (trọng số, điểm từng fold).
