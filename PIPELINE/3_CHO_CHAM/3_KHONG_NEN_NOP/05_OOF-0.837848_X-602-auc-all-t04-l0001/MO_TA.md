# X-602-auc-all-t04-l0001

**Trạng thái:** chờ chấm (chưa nộp)

**Giả thuyết:** Stack thường tối ưu log loss, còn cuộc thi chấm AUC. Tối ưu thẳng một AUC trơn sẽ xếp hạng tốt hơn một chút.

**Cách làm:** Học trọng số trên mọi cặp (một người nghỉ, một người ở lại), kéo về trọng số ridge. Bốn cấu hình rồi lấy trung bình. Cấu hình: smooth AUC stack, temperature 0.4, pull 0.001 towards the ridge weights. Log loss stack on the same columns 0.837884.

**Model đã dùng:** kho model tự train và công khai như P-513-u6

| | |
|---|---|
| Điểm OOF | 0.837848 |
| So với file gốc | -0.000051 so với P-513-u6, 1/5 fold tăng, cận dưới 95% -0.000096 |
| Lưu ý | kém file gốc, không nên nộp |
| File gốc trên Kaggle | kernel mytivi268/x602-s6e12, file x602_auc_all_t0.4_l0.001_test.csv |
| sha256 | 2cfd66ce8903854f0bcfed9d4d6668f1e293cbbec9d9ed39a175bd375614255b |
| Mã nguồn | EXEC/kernels/x602_meta.py |

Trong thư mục này: `submission.csv` (nộp thẳng được) và `model.py` (mã đã tạo ra file). Bản sao trên Kaggle, có thêm `result.json`: https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `3_CHO_CHAM/X-602-auc-all-t04-l0001`.
