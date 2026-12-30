# P-511-v4

**Trạng thái:** chờ chấm (chưa nộp)

**Giả thuyết:** Mỗi model sai ở chỗ khác nhau. Một hồi quy logistic có phạt (ridge) học trọng số cho từng model trên 4 fold, chấm ở fold thứ 5, cho kết quả tốt hơn trung bình đều. Ridge co về trung bình 6 model sinh thay vì co về 0.

**Cách làm:** Thêm một cột GEN6 không bị phạt, ridge 0.001.

**Model đã dùng:** 394 model

| | |
|---|---|
| Điểm OOF | 0.837887 |
| So với file gốc | +0.000025 so với P-10 có model công khai (khoảng 95%: 0.000006 đến 0.000045, 4/5 folds) |
| File gốc trên Kaggle | kernel mytivi268/x502-s6e12, file p511_v4_0.001_test.csv |
| sha256 | 57618916aceaa798146effb9c1b16b76f242c92df6bc4dc20288861eeb8ee61d |
| Mã nguồn | EXEC/kernels/x502_stack_penalties.py |

Trong thư mục này: `submission.csv` (nộp thẳng được) và `model.py` (mã đã tạo ra file). Bản sao trên Kaggle, có thêm `result.json`: https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `3_CHO_CHAM/P-511-v4`.
