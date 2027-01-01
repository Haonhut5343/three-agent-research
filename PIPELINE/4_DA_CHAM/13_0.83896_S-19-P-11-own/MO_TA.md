# S-19-P-11-own

**Trạng thái:** đã chấm, public **0.83896**, private **0.83888** (lượt S-19, 28/12 06:44)

**Giả thuyết:** Mỗi model sai ở chỗ khác nhau. Một hồi quy logistic có phạt (ridge) học trọng số cho từng model trên 4 fold, chấm ở fold thứ 5, cho kết quả tốt hơn trung bình đều. Có hai thứ tự cột GPT-2 đủ 5 fold.

**Cách làm:** Ridge 0.0001, chỉ model tự train. Đây là file riêng gốc để so sánh.

**Model đã dùng:** 37 model tự train, có X-63, X-64, X-71, X-72

| | |
|---|---|
| Điểm OOF | 0.837714 |
| So với file gốc | không đo |
| File gốc trên Kaggle | kernel mytivi268/p11-s6e12, file p11_own_0.0001_test.csv |
| sha256 | 96da159d2a8d0fe84c1bc4cab1fa4b72af9dd95133a129f0b8af572d29c48945 |
| Mã nguồn | EXEC/kernels/p11.py |

Trong thư mục này: `submission.csv` (nộp thẳng được) và `model.py` (mã đã tạo ra file). Bản sao trên Kaggle, có thêm `result.json`: https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `4_DA_CHAM/S-19-P-11-own`.
