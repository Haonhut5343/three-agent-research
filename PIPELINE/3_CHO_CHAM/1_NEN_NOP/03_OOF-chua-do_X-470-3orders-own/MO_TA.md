# X-470-3orders-own

**Trạng thái:** chờ chấm (chưa nộp)

**Chú thích:** Vẫn so sánh bình thường, nhưng không dùng model này để nộp.

**Giả thuyết:** GPT-2 đọc mỗi nhân viên như một câu văn. Một thứ tự cột cho một "cách đọc". Mỗi thứ tự cột mới có lỗi khác nhau, nên trung bình nhiều thứ tự giảm nhiễu. Đây là hướng duy nhất còn kéo được blend lên. Học trên toàn bộ dòng có nhãn thay vì 4/5, mỗi thứ tự chỉ mất 1 lần train thay vì 5.

**Cách làm:** 0.80 x P-11 riêng + 0.2 x trung bình 3 thứ tự cột GPT-2 mới (4004, 14014, 5005).

**Model đã dùng:** P-11 riêng và GPT-2 X-470/X-431, thứ tự 4004, 14014, 5005

| | |
|---|---|
| Điểm OOF | không có (học trên mọi dòng hoặc chưa đủ 5 fold) |
| So với file gốc | +0.000024 trên các fold đã xong {'5005.0': 2.1e-05, '5005.2': 4.1e-05, '5005.1': 9e-06} |
| File gốc trên Kaggle | data set mytivi268/s6e12-x470-code-s4004-fold9, file x470_3orders_own_submission.csv |
| sha256 | 3f6fd53c1c33c5e150b2a2d93c3d76d2adc863cc46162e90a82b69e2db0f226a |
| Mã nguồn | EXEC/kernels/x470.py |

Trong thư mục này: `submission.csv` (nộp thẳng được) và `model.py` (mã đã tạo ra file). Bản sao trên Kaggle, có thêm `result.json`: https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `3_CHO_CHAM/X-470-3orders-own`.

Mạng đã train (file `*_model.pt`): https://www.kaggle.com/datasets/mytivi268/s6e12-x470-code-s14014-fold9, https://www.kaggle.com/datasets/mytivi268/s6e12-x470-code-s4004-fold9
