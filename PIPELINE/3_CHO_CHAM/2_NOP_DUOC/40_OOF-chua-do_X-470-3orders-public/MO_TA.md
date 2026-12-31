# X-470-3orders-public

**Trạng thái:** chờ chấm (chưa nộp)

**Giả thuyết:** GPT-2 đọc mỗi nhân viên như một câu văn. Một thứ tự cột cho một "cách đọc". Mỗi thứ tự cột mới có lỗi khác nhau, nên trung bình nhiều thứ tự giảm nhiễu. Đây là hướng duy nhất còn kéo được blend lên. Học trên toàn bộ dòng có nhãn thay vì 4/5, mỗi thứ tự chỉ mất 1 lần train thay vì 5.

**Cách làm:** 0.80 x P-11 có model công khai + 0.2 x trung bình 3 thứ tự cột GPT-2 mới (4004, 14014, 5005).

**Model đã dùng:** P-11 có model công khai và GPT-2 X-470/X-431, thứ tự 4004, 14014, 5005

| | |
|---|---|
| Điểm OOF | không có (học trên mọi dòng hoặc chưa đủ 5 fold) |
| So với file gốc | +0.000012 trên các fold đã xong {'5005.0': 6e-06, '5005.2': 3.4e-05, '5005.1': -3e-06} |
| File gốc trên Kaggle | data set mytivi268/s6e12-x470-code-s4004-fold9, file x470_3orders_public_submission.csv |
| sha256 | a526a8833821b7e86f3f63b85d3c2e4dadd9f7ff8eb7d215200b66796a6d119a |
| Mã nguồn | EXEC/kernels/x470.py |

Trong thư mục này: `submission.csv` (nộp thẳng được) và `model.py` (mã đã tạo ra file). Bản sao trên Kaggle, có thêm `result.json`: https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `3_CHO_CHAM/X-470-3orders-public`.

Mạng đã train (file `*_model.pt`): https://www.kaggle.com/datasets/mytivi268/s6e12-x470-code-s14014-fold9, https://www.kaggle.com/datasets/mytivi268/s6e12-x470-code-s4004-fold9
