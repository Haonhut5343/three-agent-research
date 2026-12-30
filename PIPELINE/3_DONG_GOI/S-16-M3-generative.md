# S-16-M3-generative

**Giả thuyết:** Chỉ cần 4 model sinh tốt nhất với trọng số cố định là bằng cả stack, ít nguy cơ học thuộc.

**Cách làm:** Trọng số cố định 0.3 / 0.3 / 0.2 / 0.2, không học gì thêm.

**Model đã dùng:** X-63, X-64, X-71, X-72

| | |
|---|---|
| Điểm OOF | 0.837811 |
| So với file gốc | không đo |
| Đã nộp chưa | S-16, public 0.83891 |
| File gốc trên Kaggle | kernel mytivi268/mix27-s6e12, file m3_generative_test.csv |
| sha256 | 0d3bb065caec3eaace9fd61f497f92f553b761a1f501cf4171fcaac2148d9b46 |
| Mã nguồn | EXEC/fixed_mix.py |

Trong gói: `submission.csv` (nộp thẳng được), `model.py` (mã đã tạo ra file), `MO_TA.md`, và `result.json` nếu có (trọng số, điểm từng fold).
