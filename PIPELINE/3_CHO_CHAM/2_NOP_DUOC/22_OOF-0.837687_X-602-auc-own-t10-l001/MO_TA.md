# X-602-auc-own-t10-l001

**Trạng thái:** chờ chấm (chưa nộp)

**Giả thuyết:** Stack thường tối ưu log loss, còn cuộc thi chấm AUC. Tối ưu thẳng một AUC trơn sẽ xếp hạng tốt hơn một chút.

**Cách làm:** Học trọng số trên mọi cặp (một người nghỉ, một người ở lại), kéo về trọng số ridge. Bốn cấu hình rồi lấy trung bình. Cấu hình: smooth AUC stack, temperature 1.0, pull 0.01 towards the ridge weights. Log loss stack on the same columns 0.837716.

**Model đã dùng:** các model tự train như P-11 riêng

| | |
|---|---|
| Điểm OOF | 0.837687 |
| So với file gốc | -0.000028 so với P-11 riêng, 0/5 fold tăng, cận dưới 95% -0.000045 |
| File gốc trên Kaggle | kernel mytivi268/x602-s6e12, file x602_auc_own_t1.0_l0.01_test.csv |
| sha256 | 785d116ba566ee637fd95a97452a0503ec8efdbaf1b78628c669e8a5d0a47cb5 |
| Mã nguồn | EXEC/kernels/x602_meta.py |

Trong thư mục này: `submission.csv` (nộp thẳng được) và `model.py` (mã đã tạo ra file). Bản sao trên Kaggle, có thêm `result.json`: https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `3_CHO_CHAM/X-602-auc-own-t10-l001`.
