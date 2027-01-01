# S-16-M3-generative

**Trạng thái:** đã chấm, public **0.83891**, private **0.83884** (lượt S-16, 27/12 17:18)

**Giả thuyết:** Chỉ cần 4 model sinh tốt nhất với trọng số cố định là bằng cả stack, ít nguy cơ học thuộc.

**Cách làm:** Trọng số cố định 0.3 / 0.3 / 0.2 / 0.2, không học gì thêm.

**Model đã dùng:** X-63, X-64, X-71, X-72

| | |
|---|---|
| Điểm OOF | 0.837811 |
| So với file gốc | không đo |
| File gốc trên Kaggle | kernel mytivi268/mix27-s6e12, file m3_generative_test.csv |
| sha256 | 0d3bb065caec3eaace9fd61f497f92f553b761a1f501cf4171fcaac2148d9b46 |
| Mã nguồn | EXEC/fixed_mix.py |

Trong thư mục này: `submission.csv` (nộp thẳng được) và `model.py` (mã đã tạo ra file). Bản sao trên Kaggle, có thêm `result.json`: https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `4_DA_CHAM/S-16-M3-generative`.
