# S-13-X-63-full

**Trạng thái:** đã chấm, public **0.83864**, private **0.83861** (lượt S-13, 26/12 17:49)

**Giả thuyết:** Học trên 100% dòng có nhãn thay vì 80% có thể tốt hơn.

**Cách làm:** Transformer sinh nhỏ trên token tách phần nguyên và phần lẻ, 12 mạng, không có OOF.

**Model đã dùng:** X-74 (thiết kế của X-63)

| | |
|---|---|
| Điểm OOF | không có (học trên mọi dòng hoặc chưa đủ 5 fold) |
| So với file gốc | không đo |
| File gốc trên Kaggle | kernel mytivi268/x63full-s6e12, file x63_gentf_split_s5005_full_test.csv |
| sha256 | fee4bc5d689ef8a856b1db2a89090a081c3890146c59a55ef72e8782f6590156 |
| Mã nguồn | EXEC/kernels/x63s5005full.py |

Trong thư mục này: `submission.csv` (nộp thẳng được) và `model.py` (mã đã tạo ra file). Bản sao trên Kaggle, có thêm `result.json`: https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `4_DA_CHAM/S-13-X-63-full`.
