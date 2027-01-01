# S-02-X-01

**Trạng thái:** đã chấm, public **0.83803**, private **0.83771** (lượt S-02, 24/12 11:48)

**Giả thuyết:** Logit cộng tính trên giá trị chính xác và mã hóa mục tiêu lồng trong fold cho ba kiểu cây khác nhau, trung bình lại tốt hơn từng cây.

**Cách làm:** Trung bình hạng của ba LightGBM.

**Model đã dùng:** lgb_raw, lgb_te, lgb_res (X-01)

| | |
|---|---|
| Điểm OOF | 0.836531 |
| So với file gốc | không đo |
| File gốc trên Kaggle | kernel mytivi268/x01-s6e12-cpu, file x01_test_blend.csv |
| sha256 | e863b511c504437102b4fb3247be799e5b1f2c0338913576cde878c6ea9f2676 |
| Mã nguồn | EXEC/X-01/x01.py |

Trong thư mục này: `submission.csv` (nộp thẳng được) và `model.py` (mã đã tạo ra file). Bản sao trên Kaggle, có thêm `result.json`: https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `4_DA_CHAM/S-02-X-01`.
