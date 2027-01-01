# X-470-5orders-own

**Trạng thái:** đã chấm, public **0.83893**, private **0.8389** (lượt S-45, 01/01 04:25)

**Giả thuyết:** GPT-2 đọc mỗi nhân viên như một câu văn. Một thứ tự cột cho một "cách đọc". Mỗi thứ tự cột mới có lỗi khác nhau, nên trung bình nhiều thứ tự giảm nhiễu. Đây là hướng duy nhất còn kéo được blend lên. Học trên toàn bộ dòng có nhãn thay vì 4/5, mỗi thứ tự chỉ mất 1 lần train thay vì 5.

**Cách làm:** 0.75 x P-11 riêng + 0.25 x trung bình 5 thứ tự cột GPT-2 mới (4004, 5005, 11011, 12012, 14014).

**Model đã dùng:** P-11 riêng và GPT-2 X-470/X-431, thứ tự 4004, 5005, 11011, 12012, 14014

| | |
|---|---|
| Điểm OOF | không có (học trên mọi dòng hoặc chưa đủ 5 fold) |
| So với file gốc | +0.000024 trên các fold đã xong {'5005.1': 9e-06, '5005.2': 4.1e-05, '5005.0': 2.1e-05} |
| File gốc trên Kaggle | data set mytivi268/s6e12-x470-code-s12012-fold9, file x470_5orders_own_submission.csv |
| sha256 | 89d0b4ad1603afa5d2ee4d4fadf07d2b597216fd1331d32bbda5e6e352e96baf |
| Mã nguồn | EXEC/kernels/x470.py |

Trong thư mục này: `submission.csv` (nộp thẳng được) và `model.py` (mã đã tạo ra file). Bản sao trên Kaggle, có thêm `result.json`: https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `4_DA_CHAM/X-470-5orders-own`.

Mạng đã train (file `*_model.pt`): https://www.kaggle.com/datasets/mytivi268/s6e12-x470-code-s11011-fold9, https://www.kaggle.com/datasets/mytivi268/s6e12-x470-code-s12012-fold9, https://www.kaggle.com/datasets/mytivi268/s6e12-x470-code-s14014-fold9, https://www.kaggle.com/datasets/mytivi268/s6e12-x470-code-s4004-fold9
