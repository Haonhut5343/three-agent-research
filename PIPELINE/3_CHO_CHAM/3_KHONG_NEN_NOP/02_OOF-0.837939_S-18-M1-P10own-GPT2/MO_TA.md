# S-18-M1-P10own-GPT2

**Trạng thái:** chờ chấm (chưa nộp)

**Giả thuyết:** Thứ tự cột GPT-2 thứ hai có lỗi khác thứ tự thứ nhất.

**Cách làm:** 0.8 P-10 riêng + 0.2 X-72 (4 fold). OOF chỉ tính trên 4 fold.

**Model đã dùng:** P-10 riêng và X-72

| | |
|---|---|
| Điểm OOF | 0.837939 |
| So với file gốc | không đo |
| Lưu ý | OOF chỉ tính trên 4 fold, không so được |
| File gốc trên Kaggle | kernel mytivi268/mix27-s6e12, file m1_own08_gpt02_test.csv |
| sha256 | 577fdb98b5bc029137d290ccc7db4642c4a43955e36ac9dae66089747307ded9 |
| Mã nguồn | EXEC/fixed_mix.py |

Trong thư mục này: `submission.csv` (nộp thẳng được) và `model.py` (mã đã tạo ra file). Bản sao trên Kaggle, có thêm `result.json`: https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `3_CHO_CHAM/S-18-M1-P10own-GPT2`.
