# P-513-u6

**Trạng thái:** chờ chấm (chưa nộp)

**Giả thuyết:** Mỗi model sai ở chỗ khác nhau. Một hồi quy logistic có phạt (ridge) học trọng số cho từng model trên 4 fold, chấm ở fold thứ 5, cho kết quả tốt hơn trung bình đều. Các cột sinh được phạt nhẹ hơn vì đáng tin hơn. Đây là file OOF gốc cao nhất của nhánh có model công khai.

**Cách làm:** Trung bình hai cách phạt (cột sinh nhân 2; một cột GEN7 không phạt).

**Model đã dùng:** 395 model: toàn bộ model tự train, X-72 và kho công khai

| | |
|---|---|
| Điểm OOF | 0.8379 |
| So với file gốc | +0.000013 so với P-511-v4 (khoảng 95%: 0.000001 đến 0.000025, 5/5 folds), +0.000039 so với P-10 có model công khai (5 of 5) |
| File gốc trên Kaggle | kernel mytivi268/x504-s6e12, file p513_u6_test.csv |
| sha256 | 3e8f1abfb603dabfce9e2e64e4008289b86fabd36369ed05eedd0f2d7ed1859b |
| Mã nguồn | EXEC/kernels/x504_stack_x72.py |

Trong thư mục này: `submission.csv` (nộp thẳng được) và `model.py` (mã đã tạo ra file). Bản sao trên Kaggle, có thêm `result.json`: https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `3_CHO_CHAM/P-513-u6`.
