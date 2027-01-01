# S-04-V-10

**Trạng thái:** đã chấm, public **0.83838**, private **0.8381** (lượt S-04, 25/12 11:02)

**Giả thuyết:** Mỗi model sai ở chỗ khác nhau nên trung bình nhiều model tốt hơn từng model. Bagging từng model trước khi ghép.

**Cách làm:** Trung bình hạng đều của 13 model đã bagging.

**Model đã dùng:** 13 model cây và mạng nhỏ đời đầu (X-01 đến X-28)

| | |
|---|---|
| Điểm OOF | 0.836966 |
| So với file gốc | không đo |
| File gốc trên Kaggle | data set mytivi268/s6e12-private-bank, file v10_test.csv |
| sha256 | ed24bd91548477b897167b469c9ee49fb18c8b99ed1691d16d210e24a3c0443f |
| Mã nguồn | EXEC/combine.py |

Trong thư mục này: `submission.csv` (nộp thẳng được) và `model.py` (mã đã tạo ra file). Bản sao trên Kaggle, có thêm `result.json`: https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `4_DA_CHAM/S-04-V-10`.
