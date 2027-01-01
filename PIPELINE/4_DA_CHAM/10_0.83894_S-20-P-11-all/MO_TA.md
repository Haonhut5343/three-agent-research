# S-20-P-11-all

**Trạng thái:** đã chấm, public **0.83894**, private **0.8389** (lượt S-20, 28/12 07:07)

**Giả thuyết:** Mỗi model sai ở chỗ khác nhau. Một hồi quy logistic có phạt (ridge) học trọng số cho từng model trên 4 fold, chấm ở fold thứ 5, cho kết quả tốt hơn trung bình đều. Có hai thứ tự cột GPT-2 đủ 5 fold.

**Cách làm:** Ridge 0.001.

**Model đã dùng:** 37 model tự train và 348 model công khai

| | |
|---|---|
| Điểm OOF | 0.837879 |
| So với file gốc | không đo |
| File gốc trên Kaggle | kernel mytivi268/p11-s6e12, file p11_0.001_test.csv |
| sha256 | fa2b71cd02074b49f9e08cb041b4c30e8ba9c3c2fae6d48aa4f8932179adabef |
| Mã nguồn | EXEC/kernels/p11.py |

Trong thư mục này: `submission.csv` (nộp thẳng được) và `model.py` (mã đã tạo ra file). Bản sao trên Kaggle, có thêm `result.json`: https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `4_DA_CHAM/S-20-P-11-all`.
