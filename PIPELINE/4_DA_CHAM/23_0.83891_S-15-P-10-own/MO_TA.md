# S-15-P-10-own

**Trạng thái:** đã chấm, public **0.83891**, private **0.83879** (lượt S-15, 27/12 07:06)

**Giả thuyết:** GPT-2 đã học sẵn đọc dữ liệu theo cách khác hẳn, nên thêm vào stack sẽ nâng điểm.

**Cách làm:** Ridge 0.0001, chỉ model tự train.

**Model đã dùng:** 36 model tự train, có X-71 (GPT-2 thứ tự 1)

| | |
|---|---|
| Điểm OOF | 0.837654 |
| So với file gốc | không đo |
| File gốc trên Kaggle | kernel mytivi268/p10-s6e12, file p10_own_0.0001_test.csv |
| sha256 | bb29b26a83e34366df8ebfed2dac723185dda590de3d5b841100be225b73b42b |
| Mã nguồn | EXEC/kernels/p10.py |

Trong thư mục này: `submission.csv` (nộp thẳng được) và `model.py` (mã đã tạo ra file). Bản sao trên Kaggle, có thêm `result.json`: https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `4_DA_CHAM/S-15-P-10-own`.
