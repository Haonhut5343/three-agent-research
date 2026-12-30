# X-602-auc-own-t04-l001

**Trạng thái:** chờ chấm (chưa nộp)

**Giả thuyết:** Stack thường tối ưu log loss, còn cuộc thi chấm AUC. Tối ưu thẳng một AUC trơn sẽ xếp hạng tốt hơn một chút.

**Cách làm:** Học trọng số trên mọi cặp (một người nghỉ, một người ở lại), kéo về trọng số ridge. Bốn cấu hình rồi lấy trung bình. Cấu hình: smooth AUC stack, temperature 0.4, pull 0.01 towards the ridge weights. Log loss stack on the same columns 0.837716.

**Model đã dùng:** các model tự train như P-11 riêng

| | |
|---|---|
| Điểm OOF | 0.837704 |
| So với file gốc | -0.000011 so với P-11 riêng, 1/5 fold tăng, cận dưới 95% -0.000028 |
| File gốc trên Kaggle | kernel mytivi268/x602-s6e12, file x602_auc_own_t0.4_l0.01_test.csv |
| sha256 | 01ff9ab6ca4ca0d6b091bee290aff9ef6d331c4b4ac5821334bd1f873a4969d0 |
| Mã nguồn | EXEC/kernels/x602_meta.py |

Trong thư mục này: `submission.csv` (nộp thẳng được) và `model.py` (mã đã tạo ra file). Bản sao trên Kaggle, có thêm `result.json`: https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `3_CHO_CHAM/X-602-auc-own-t04-l001`.
