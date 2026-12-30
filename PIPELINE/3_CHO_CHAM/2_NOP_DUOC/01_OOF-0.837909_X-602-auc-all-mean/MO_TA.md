# X-602-auc-all-mean

**Trạng thái:** chờ chấm (chưa nộp)

**Giả thuyết:** Stack thường tối ưu log loss, còn cuộc thi chấm AUC. Tối ưu thẳng một AUC trơn sẽ xếp hạng tốt hơn một chút.

**Cách làm:** Học trọng số trên mọi cặp (một người nghỉ, một người ở lại), kéo về trọng số ridge. Bốn cấu hình rồi lấy trung bình. Cấu hình: mean of the four settings.

**Model đã dùng:** kho model tự train và công khai như P-513-u6

| | |
|---|---|
| Điểm OOF | 0.837909 |
| So với file gốc | +0.000009 so với P-513-u6, 3/5 fold tăng, cận dưới 95% -0.000015 |
| File gốc trên Kaggle | kernel mytivi268/x602-s6e12, file x602_auc_all_mean_test.csv |
| sha256 | 789dfa8a63ce2f12ec86a2241a4055abc395d6ac361a5550baec87b96bfb8775 |
| Mã nguồn | EXEC/kernels/x602_meta.py |

Trong thư mục này: `submission.csv` (nộp thẳng được) và `model.py` (mã đã tạo ra file). Bản sao trên Kaggle, có thêm `result.json`: https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `3_CHO_CHAM/X-602-auc-all-mean`.
