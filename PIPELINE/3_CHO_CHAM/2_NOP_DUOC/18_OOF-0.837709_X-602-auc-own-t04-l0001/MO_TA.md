# X-602-auc-own-t04-l0001

**Trạng thái:** chờ chấm (chưa nộp)

**Giả thuyết:** Stack thường tối ưu log loss, còn cuộc thi chấm AUC. Tối ưu thẳng một AUC trơn sẽ xếp hạng tốt hơn một chút.

**Cách làm:** Học trọng số trên mọi cặp (một người nghỉ, một người ở lại), kéo về trọng số ridge. Bốn cấu hình rồi lấy trung bình. Cấu hình: smooth AUC stack, temperature 0.4, pull 0.001 towards the ridge weights. Log loss stack on the same columns 0.837716.

**Model đã dùng:** các model tự train như P-11 riêng

| | |
|---|---|
| Điểm OOF | 0.837709 |
| So với file gốc | -0.000006 so với P-11 riêng, 3/5 fold tăng, cận dưới 95% -0.000020 |
| File gốc trên Kaggle | kernel mytivi268/x602-s6e12, file x602_auc_own_t0.4_l0.001_test.csv |
| sha256 | 3bb06e5d83702c5274c93bd0f0aa066576d4a3abb7789c5c94c21e4e74feec0b |
| Mã nguồn | EXEC/kernels/x602_meta.py |

Trong thư mục này: `submission.csv` (nộp thẳng được) và `model.py` (mã đã tạo ra file). Bản sao trên Kaggle, có thêm `result.json`: https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `3_CHO_CHAM/X-602-auc-own-t04-l0001`.
