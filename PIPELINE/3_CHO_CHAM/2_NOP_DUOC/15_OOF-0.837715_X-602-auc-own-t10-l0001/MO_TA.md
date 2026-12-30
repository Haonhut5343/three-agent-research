# X-602-auc-own-t10-l0001

**Trạng thái:** chờ chấm (chưa nộp)

**Giả thuyết:** Stack thường tối ưu log loss, còn cuộc thi chấm AUC. Tối ưu thẳng một AUC trơn sẽ xếp hạng tốt hơn một chút.

**Cách làm:** Học trọng số trên mọi cặp (một người nghỉ, một người ở lại), kéo về trọng số ridge. Bốn cấu hình rồi lấy trung bình. Cấu hình: smooth AUC stack, temperature 1.0, pull 0.001 towards the ridge weights. Log loss stack on the same columns 0.837716.

**Model đã dùng:** các model tự train như P-11 riêng

| | |
|---|---|
| Điểm OOF | 0.837715 |
| So với file gốc | +0.000001 so với P-11 riêng, 2/5 fold tăng, cận dưới 95% -0.000008 |
| File gốc trên Kaggle | kernel mytivi268/x602-s6e12, file x602_auc_own_t1.0_l0.001_test.csv |
| sha256 | a226a6436166afa13f2e8adfe82d1dba15f506a8c9f8faadc1663567914506d5 |
| Mã nguồn | EXEC/kernels/x602_meta.py |

Trong thư mục này: `submission.csv` (nộp thẳng được) và `model.py` (mã đã tạo ra file). Bản sao trên Kaggle, có thêm `result.json`: https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `3_CHO_CHAM/X-602-auc-own-t10-l0001`.
