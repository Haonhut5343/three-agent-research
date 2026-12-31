# X-470-2orders-own

**Trạng thái:** chờ chấm (chưa nộp)

**Chú thích:** Vẫn so sánh bình thường, nhưng không dùng model này để nộp.

**Giả thuyết:** GPT-2 đọc mỗi nhân viên như một câu văn. Một thứ tự cột cho một "cách đọc". Mỗi thứ tự cột mới có lỗi khác nhau, nên trung bình nhiều thứ tự giảm nhiễu. Đây là hướng duy nhất còn kéo được blend lên. Học trên toàn bộ dòng có nhãn thay vì 4/5, mỗi thứ tự chỉ mất 1 lần train thay vì 5.

**Cách làm:** 0.85 x P-11 riêng + 0.15 x trung bình 2 thứ tự cột GPT-2 mới (5005, 14014).

**Model đã dùng:** P-11 riêng và GPT-2 X-470/X-431, thứ tự 5005, 14014

| | |
|---|---|
| Điểm OOF | không có (học trên mọi dòng hoặc chưa đủ 5 fold) |
| So với file gốc | +0.000024 trên các fold đã xong {'5005.1': 9e-06, '5005.0': 2.1e-05, '5005.2': 4.1e-05} |
| File gốc trên Kaggle | data set mytivi268/s6e12-x470-code-s14014-fold9, file x470_2orders_own_submission.csv |
| sha256 | 8372a290004764b06d643bb292158a58c74826514fcb7402ef507d5c378fc3bd |
| Mã nguồn | EXEC/kernels/x470.py |

Trong thư mục này: `submission.csv` (nộp thẳng được) và `model.py` (mã đã tạo ra file). Bản sao trên Kaggle, có thêm `result.json`: https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `3_CHO_CHAM/X-470-2orders-own`.

Mạng đã train (file `*_model.pt`): https://www.kaggle.com/datasets/mytivi268/s6e12-x470-code-s14014-fold9
