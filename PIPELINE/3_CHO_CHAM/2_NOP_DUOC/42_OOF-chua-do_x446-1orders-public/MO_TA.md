# x446-1orders-public

**Trạng thái:** chờ chấm (chưa nộp)

**Giả thuyết:** Một mạng đã học sẵn khác họ sẽ sai ở chỗ khác với GPT-2 small, nên ghép vào có lợi dù đứng một mình yếu hơn. Pythia có cách tách từ và dữ liệu học khác hẳn GPT-2.

**Cách làm:** 0.90 x P-11 có model công khai + 0.1 x trung bình 1 thứ tự cột GPT-2 mới (16016).

**Model đã dùng:** P-11 có model công khai và GPT-2 X-470/X-431, thứ tự 16016

| | |
|---|---|
| Điểm OOF | không có (học trên mọi dòng hoặc chưa đủ 5 fold) |
| So với file gốc | -0.000061 trên các fold đã xong {'16016.0': -6.1e-05} |
| File gốc trên Kaggle | data set mytivi268/s6e12-x446-code-s16016-fold0, file x446_1orders_public_submission.csv |
| sha256 | 5a5c18334377f835baca008f8245e338d2c2ef41820b8fb1d9b3c1c6475a3270 |
| Mã nguồn | EXEC/kernels/x446.py |

Trong thư mục này: `submission.csv` (nộp thẳng được) và `model.py` (mã đã tạo ra file). Bản sao trên Kaggle, có thêm `result.json`: https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `3_CHO_CHAM/x446-1orders-public`.
