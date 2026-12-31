# X-470-4orders-own

**Trạng thái:** chờ chấm (chưa nộp)

**Giả thuyết:** GPT-2 đọc mỗi nhân viên như một câu văn. Một thứ tự cột cho một "cách đọc". Mỗi thứ tự cột mới có lỗi khác nhau, nên trung bình nhiều thứ tự giảm nhiễu. Đây là hướng duy nhất còn kéo được blend lên. Học trên toàn bộ dòng có nhãn thay vì 4/5, mỗi thứ tự chỉ mất 1 lần train thay vì 5.

**Cách làm:** 0.75 x P-11 riêng + 0.25 x trung bình 4 thứ tự cột GPT-2 mới (5005, 14014, 4004, 11011).

**Model đã dùng:** P-11 riêng và GPT-2 X-470/X-431, thứ tự 5005, 14014, 4004, 11011

| | |
|---|---|
| Điểm OOF | không có (học trên mọi dòng hoặc chưa đủ 5 fold) |
| So với file gốc | +0.000024 trên các fold đã xong {'5005.0': 2.1e-05, '5005.1': 9e-06, '5005.2': 4.1e-05} |
| File gốc trên Kaggle | data set mytivi268/s6e12-x470-code-s11011-fold9, file x470_4orders_own_submission.csv |
| sha256 | fb83a41d6ac9f001703951b27352010fcd1052c744b4bb920b3eed642dce7dff |
| Mã nguồn | EXEC/kernels/x470.py |

Trong thư mục này: `submission.csv` (nộp thẳng được) và `model.py` (mã đã tạo ra file). Bản sao trên Kaggle, có thêm `result.json`: https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `3_CHO_CHAM/X-470-4orders-own`.

Mạng đã train (file `*_model.pt`): https://www.kaggle.com/datasets/mytivi268/s6e12-x470-code-s11011-fold9, https://www.kaggle.com/datasets/mytivi268/s6e12-x470-code-s14014-fold9, https://www.kaggle.com/datasets/mytivi268/s6e12-x470-code-s4004-fold9
