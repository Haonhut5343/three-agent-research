# S-09-P-06

**Trạng thái:** đã chấm, public **0.83887**, private **0.83884** (lượt S-09, 26/12 11:27)

**Giả thuyết:** Mỗi model sai ở chỗ khác nhau. Một hồi quy logistic có phạt (ridge) học trọng số cho từng model trên 4 fold, chấm ở fold thứ 5, cho kết quả tốt hơn trung bình đều. Bỏ các model công khai có dấu hiệu dính nhãn hoặc chia fold khác.

**Cách làm:** Ridge 0.001 trên kho đã lọc còn 348 model.

**Model đã dùng:** 30 model tự train và 348 model công khai

| | |
|---|---|
| Điểm OOF | 0.837831 |
| So với file gốc | không đo |
| File gốc trên Kaggle | kernel mytivi268/p06-s6e12, file p06_0.001_test.csv |
| sha256 | edde1c08783c99d0789c6e2ee4730dbb5122e5abd630b1f45b3843be37d8d687 |
| Mã nguồn | EXEC/kernels/p06.py |

Trong thư mục này: `submission.csv` (nộp thẳng được) và `model.py` (mã đã tạo ra file). Bản sao trên Kaggle, có thêm `result.json`: https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `4_DA_CHAM/S-09-P-06`.
