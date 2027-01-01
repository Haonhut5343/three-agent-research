# S-07-P-04

**Trạng thái:** đã chấm, public **0.83888**, private **0.83882** (lượt S-07, 25/12 14:12)

**Giả thuyết:** Mỗi model sai ở chỗ khác nhau. Một hồi quy logistic có phạt (ridge) học trọng số cho từng model trên 4 fold, chấm ở fold thứ 5, cho kết quả tốt hơn trung bình đều. Thêm kho model công khai để có nhiều kiểu lỗi hơn.

**Cách làm:** Ridge 0.003 trên điểm chuẩn hóa từng fold.

**Model đã dùng:** 21 model tự train và 419 model công khai

| | |
|---|---|
| Điểm OOF | 0.837832 |
| So với file gốc | không đo |
| File gốc trên Kaggle | kernel mytivi268/p04-s6e12, file p04_0.003_test.csv |
| sha256 | f1d9bde879c20a19b6fc0e21b43d432a8623773f4a51eb4ef2772a5e37b26063 |
| Mã nguồn | EXEC/kernels/p04.py |

Trong thư mục này: `submission.csv` (nộp thẳng được) và `model.py` (mã đã tạo ra file). Bản sao trên Kaggle, có thêm `result.json`: https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `4_DA_CHAM/S-07-P-04`.
