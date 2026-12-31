# x444-1orders-public

**Trạng thái:** chờ chấm (chưa nộp)

**Giả thuyết:** Một mạng đã học sẵn khác họ sẽ sai ở chỗ khác với GPT-2 small, nên ghép vào có lợi dù đứng một mình yếu hơn. DistilGPT2 nhỏ và nhanh hơn 2 lần.

**Cách làm:** 0.90 x P-11 có model công khai + 0.1 x trung bình 1 thứ tự cột GPT-2 mới (8008).

**Model đã dùng:** P-11 có model công khai và GPT-2 X-470/X-431, thứ tự 8008

| | |
|---|---|
| Điểm OOF | không có (học trên mọi dòng hoặc chưa đủ 5 fold) |
| So với file gốc | +0.000015 trên các fold đã xong {'8008.0': 1.5e-05} |
| File gốc trên Kaggle | data set mytivi268/s6e12-x444-code-s8008-fold0, file x444_1orders_public_submission.csv |
| sha256 | 1f9fc80b93febceb49f8f3848a65424365cce8db5f9fcf6aef65f77d32d41df4 |
| Mã nguồn | EXEC/kernels/x444.py |

Trong thư mục này: `submission.csv` (nộp thẳng được) và `model.py` (mã đã tạo ra file). Bản sao trên Kaggle, có thêm `result.json`: https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `3_CHO_CHAM/x444-1orders-public`.
