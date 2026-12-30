# X-602-auc-own-half-p11

**Giả thuyết:** Stack thường tối ưu log loss, còn cuộc thi chấm AUC. Tối ưu thẳng một AUC trơn sẽ xếp hạng tốt hơn một chút.

**Cách làm:** Học trọng số trên mọi cặp (một người nghỉ, một người ở lại), kéo về trọng số ridge. Bốn cấu hình rồi lấy trung bình.

**Model đã dùng:** kho model tự train và công khai như P-513-u6

| | |
|---|---|
| Điểm OOF | 0.837716 |
| So với file gốc | +0.000001 so với P-11 riêng, 3/5 fold tăng, cận dưới 95% -0.000003 |
| Đã nộp chưa | chưa nộp |
| File gốc trên Kaggle | kernel mytivi268/x602-s6e12, file x602_auc_own_half_p11_test.csv |
| sha256 | ceac025dd099cafb06d93aed959de7c1616d5d999335fd8b9b70f1dff99379fa |
| Mã nguồn | EXEC/kernels/x602_meta.py |

Trong gói: `submission.csv` (nộp thẳng được), `model.py` (mã đã tạo ra file), `MO_TA.md`, và `result.json` nếu có (trọng số, điểm từng fold).
