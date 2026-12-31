# x444-1orders-own

**Trạng thái:** chờ chấm (chưa nộp)

**Giả thuyết:** Một mạng đã học sẵn khác họ sẽ sai ở chỗ khác với GPT-2 small, nên ghép vào có lợi dù đứng một mình yếu hơn. DistilGPT2 nhỏ và nhanh hơn 2 lần.

**Cách làm:** 0.90 x P-11 riêng + 0.1 x trung bình 1 thứ tự cột GPT-2 mới (8008).

**Model đã dùng:** P-11 riêng và GPT-2 X-470/X-431, thứ tự 8008

| | |
|---|---|
| Điểm OOF | không có (học trên mọi dòng hoặc chưa đủ 5 fold) |
| So với file gốc | +0.000029 trên các fold đã xong {'8008.0': 2.9e-05} |
| File gốc trên Kaggle | data set mytivi268/s6e12-x444-code-s8008-fold0, file x444_1orders_own_submission.csv |
| sha256 | 7ee0f0226b6c6f5a1c863fb4c1d1a0e7e39fdcb7d57f1307be12b7faf34ebd44 |
| Mã nguồn | EXEC/kernels/x444.py |

Trong thư mục này: `submission.csv` (nộp thẳng được) và `model.py` (mã đã tạo ra file). Bản sao trên Kaggle, có thêm `result.json`: https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `3_CHO_CHAM/x444-1orders-own`.
