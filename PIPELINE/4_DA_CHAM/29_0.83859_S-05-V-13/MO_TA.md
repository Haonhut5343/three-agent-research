# S-05-V-13

**Trạng thái:** đã chấm, public **0.83859**, private **0.83822** (lượt S-05, 25/12 11:03)

**Giả thuyết:** Model sinh có kiểu lỗi khác cây nên đáng được học trọng số riêng.

**Cách làm:** Stack ridge.

**Model đã dùng:** 13 model của V-10 cùng X-30, X-31 (transformer sinh)

| | |
|---|---|
| Điểm OOF | 0.837055 |
| So với file gốc | không đo |
| File gốc trên Kaggle | data set mytivi268/s6e12-private-bank, file v13ridge_test.csv |
| sha256 | db2c1f173b982f6fc110d545095511794e27e4358e50a2411f9f98a24f120ce7 |
| Mã nguồn | EXEC/stack.py |

Trong thư mục này: `submission.csv` (nộp thẳng được) và `model.py` (mã đã tạo ra file). Bản sao trên Kaggle, có thêm `result.json`: https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `4_DA_CHAM/S-05-V-13`.
