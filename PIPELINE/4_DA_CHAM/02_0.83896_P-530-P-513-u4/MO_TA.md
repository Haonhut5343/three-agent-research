# P-530-P-513-u4

**Trạng thái:** đã chấm, public **0.83896**, private **0.83895** (lượt S-21, 28/12 15:58)

**Giả thuyết:** Mỗi model sai ở chỗ khác nhau. Một hồi quy logistic có phạt (ridge) học trọng số cho từng model trên 4 fold, chấm ở fold thứ 5, cho kết quả tốt hơn trung bình đều. Bản sinh đôi của P-513-u6 với một cách phạt duy nhất.

**Cách làm:** Cột GEN7 không phạt, ridge 0.001.

**Model đã dùng:** 395 model

| | |
|---|---|
| Điểm OOF | 0.8379 |
| So với file gốc | +0.000000 so với P-513-u6 |
| File gốc trên Kaggle | kernel mytivi268/x530-s6e12, file p530_P513u4_test.csv |
| sha256 | 45c444d6d19dac40477f82aa2a0af2485add6f0da212bfd0d521bd66323c340c |
| Mã nguồn | EXEC/kernels/x530_candidates.py |

Trong thư mục này: `submission.csv` (nộp thẳng được) và `model.py` (mã đã tạo ra file). Bản sao trên Kaggle, có thêm `result.json`: https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `4_DA_CHAM/P-530-P-513-u4`.
