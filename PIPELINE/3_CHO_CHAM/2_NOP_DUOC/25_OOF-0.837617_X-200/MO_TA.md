# X-200

**Trạng thái:** chờ chấm (chưa nộp)

**Giả thuyết:** Trong mỗi model sinh, bằng chứng của từng cột có độ tin cậy khác nhau, nên cho mỗi cột một trọng số.

**Cách làm:** Ridge trên bằng chứng từng cột, lồng trong fold.

**Model đã dùng:** X-63, X-64, X-71

| | |
|---|---|
| Điểm OOF | 0.837617 |
| So với file gốc | +0.000013 so với P-10 riêng, trọng số 0.3, 5/5 fold tăng, cận dưới +0.000001 |
| File gốc trên Kaggle | kernel mytivi268/x200-s6e12, file x200_cols_test.csv |
| sha256 | 5652cbe3cefb98b9ee688b7d2de975e9bf4de829c358f83a7ef31a8b95061bf7 |
| Mã nguồn | EXEC/kernels/x200.py |

Trong thư mục này: `submission.csv` (nộp thẳng được) và `model.py` (mã đã tạo ra file). Bản sao trên Kaggle, có thêm `result.json`: https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `3_CHO_CHAM/X-200`.
