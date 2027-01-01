# S-17-M2-P10-GPT2

**Trạng thái:** đã chấm, public **0.83895**, private **0.83891** (lượt S-17, 28/12 05:52)

**Giả thuyết:** Thứ tự cột GPT-2 thứ hai có lỗi khác thứ tự thứ nhất.

**Cách làm:** 0.9 P-10 (có model công khai) + 0.1 X-72 (4 fold). OOF chỉ tính trên 4 fold.

**Model đã dùng:** P-10 và X-72

| | |
|---|---|
| Điểm OOF | 0.838114 |
| So với file gốc | không đo |
| Lưu ý | OOF chỉ tính trên 4 fold, không so được |
| File gốc trên Kaggle | kernel mytivi268/mix27-s6e12, file m2_all09_gpt01_test.csv |
| sha256 | 060b9cd888d6e776b2accb8f9c0714c3597e38ce5824d59ebf320533a7b7bf2c |
| Mã nguồn | EXEC/fixed_mix.py |

Trong thư mục này: `submission.csv` (nộp thẳng được) và `model.py` (mã đã tạo ra file). Bản sao trên Kaggle, có thêm `result.json`: https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `4_DA_CHAM/S-17-M2-P10-GPT2`.
