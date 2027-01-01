# X-602-auc-all-half-u6

**Trạng thái:** đã chấm, public **0.83895**, private **0.83893** (lượt S-39, 30/12 16:58)

**Giả thuyết:** Stack thường tối ưu log loss, còn cuộc thi chấm AUC. Tối ưu thẳng một AUC trơn sẽ xếp hạng tốt hơn một chút.

**Cách làm:** Học trọng số trên mọi cặp (một người nghỉ, một người ở lại), kéo về trọng số ridge. Bốn cấu hình rồi lấy trung bình.

**Model đã dùng:** kho model tự train và công khai như P-513-u6

| | |
|---|---|
| Điểm OOF | 0.837914 |
| So với file gốc | +0.000015 so với P-513-u6, 4/5 fold tăng, cận dưới 95% +0.000003 |
| File gốc trên Kaggle | kernel mytivi268/x602-s6e12, file x602_auc_all_half_u6_test.csv |
| sha256 | 37f0f4b192a79e7c1eb430537c04c7add549dee971ff6b6df98854bd37670c0a |
| Mã nguồn | EXEC/kernels/x602_meta.py |

Trong thư mục này: `submission.csv` (nộp thẳng được) và `model.py` (mã đã tạo ra file). Bản sao trên Kaggle, có thêm `result.json`: https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `4_DA_CHAM/X-602-auc-all-half-u6`.
