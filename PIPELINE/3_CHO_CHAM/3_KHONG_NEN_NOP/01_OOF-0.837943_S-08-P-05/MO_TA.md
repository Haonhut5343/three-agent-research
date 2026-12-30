# S-08-P-05

**Trạng thái:** chờ chấm (chưa nộp)

**Giả thuyết:** Mỗi model sai ở chỗ khác nhau. Một hồi quy logistic có phạt (ridge) học trọng số cho từng model trên 4 fold, chấm ở fold thứ 5, cho kết quả tốt hơn trung bình đều. Phạt nhẹ hơn thì OOF cao hơn, nhưng một phần là do vài model công khai có dính nhãn (đã kiểm tra), nên điểm OOF này hơi ảo.

**Cách làm:** Ridge 0.001.

**Model đã dùng:** 27 model tự train và 419 model công khai (chưa lọc)

| | |
|---|---|
| Điểm OOF | 0.837943 |
| So với file gốc | không đo |
| Lưu ý | OOF hơi ảo, có model công khai dính nhãn |
| File gốc trên Kaggle | kernel mytivi268/p05-s6e12, file p05_0.001_test.csv |
| sha256 | bb6ec464ca52eb5891c698e225ba1818bcc6c3e61c960fa6c72d0d4a40871426 |
| Mã nguồn | EXEC/kernels/p05.py |

Trong thư mục này: `submission.csv` (nộp thẳng được) và `model.py` (mã đã tạo ra file). Bản sao trên Kaggle, có thêm `result.json`: https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `3_CHO_CHAM/S-08-P-05`.
