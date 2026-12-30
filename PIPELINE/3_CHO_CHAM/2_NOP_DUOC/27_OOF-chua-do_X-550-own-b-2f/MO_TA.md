# X-550-own-b-2f

**Trạng thái:** chờ chấm (chưa nộp)

**Giả thuyết:** Thứ tự cột GPT-2 thứ ba (5005) giảm thêm nhiễu, chia đều cho cả ba thứ tự.

**Cách làm:** 0.76 P-11 riêng + 0.08 cho mỗi thứ tự GPT-2.

**Model đã dùng:** P-11 riêng, X-71, X-72, X-431 thứ tự 5005

| | |
|---|---|
| Điểm OOF | không có (học trên mọi dòng hoặc chưa đủ 5 fold) |
| So với file gốc | +0.000008 so với file gốc, đo trên fold 0 và 1 |
| File gốc trên Kaggle | kernel mytivi268/x550-s6e12, file p550_own_b_2f_test.csv |
| sha256 | 16bead15597d51f753039186b4c6670ab78437f8376a43190eaf42c60ed29d4d |
| Mã nguồn | EXEC/kernels/x550_part_order.py |

Trong thư mục này: `submission.csv` (nộp thẳng được) và `model.py` (mã đã tạo ra file). Bản sao trên Kaggle, có thêm `result.json`: https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `3_CHO_CHAM/X-550-own-b-2f`.
