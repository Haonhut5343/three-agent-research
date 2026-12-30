# X-470

**Cách làm:** GPT-2 small đã học sẵn, học 60 vòng trên 5000 dòng gốc, rồi 5 vòng trên dữ liệu thi, một thứ tự cột cố định cho mỗi seed. Điểm = log P(dòng | nghỉ việc) trừ log P(dòng | ở lại).

**Mã nguồn:** `model.py` trong thư mục này (bản gốc `EXEC/kernels/x470.py`)

## X-470-s5005-f2: GPT-2, thứ tự cột 5005, fold 2, kèm thử fine-tuning

- Giả thuyết: GPT-2 đọc mỗi nhân viên như một câu văn. Một thứ tự cột cho một "cách đọc". Mỗi thứ tự cột mới có lỗi khác nhau, nên trung bình nhiều thứ tự giảm nhiễu. Đây là hướng duy nhất còn kéo được blend lên. Thêm một câu hỏi: học thêm 1 vòng trực tiếp trên nhãn (fine-tuning phân biệt) có làm GPT-2 tốt hơn không? Ở transformer nhỏ (X-31) bước này từng cho +0.000887.
- Lệnh chạy: `x470-code:5005.2` trong dòng QUEUE của `EXEC/colab_run.py`, chương trình Colab tự lấy
- Số giờ: khoảng 5 (T4)
- Kỳ vọng: thứ tự 5005 đã có 2 fold, đo được +0.00001 đến +0.00002 trên blend riêng
- File ra: x470_<số thứ tự cột>orders_own_submission.csv, x470_<số>orders_public_submission.csv
- Trạng thái: chờ

## X-470-s14014-f9: GPT-2, thứ tự cột 14014, học trên tất cả các dòng

- Giả thuyết: GPT-2 đọc mỗi nhân viên như một câu văn. Một thứ tự cột cho một "cách đọc". Mỗi thứ tự cột mới có lỗi khác nhau, nên trung bình nhiều thứ tự giảm nhiễu. Đây là hướng duy nhất còn kéo được blend lên. Học trên toàn bộ dòng có nhãn thay vì 4/5, mỗi thứ tự chỉ mất 1 lần train thay vì 5.
- Lệnh chạy: `x470-code:14014.9` trong dòng QUEUE của `EXEC/colab_run.py`, chương trình Colab tự lấy
- Số giờ: khoảng 5 (T4)
- Kỳ vọng: mỗi thứ tự mới khoảng +0.00002 cho blend riêng, giảm dần
- File ra: x470_<số thứ tự cột>orders_own_submission.csv, x470_<số>orders_public_submission.csv
- Trạng thái: chờ

## X-470-s4004-f9: GPT-2, thứ tự cột 4004, học trên tất cả các dòng

- Giả thuyết: GPT-2 đọc mỗi nhân viên như một câu văn. Một thứ tự cột cho một "cách đọc". Mỗi thứ tự cột mới có lỗi khác nhau, nên trung bình nhiều thứ tự giảm nhiễu. Đây là hướng duy nhất còn kéo được blend lên. Học trên toàn bộ dòng có nhãn thay vì 4/5, mỗi thứ tự chỉ mất 1 lần train thay vì 5.
- Lệnh chạy: `x470-code:4004.9` trong dòng QUEUE của `EXEC/colab_run.py`, chương trình Colab tự lấy
- Số giờ: khoảng 5 (T4)
- Kỳ vọng: mỗi thứ tự mới khoảng +0.00002 cho blend riêng, giảm dần
- File ra: x470_<số thứ tự cột>orders_own_submission.csv, x470_<số>orders_public_submission.csv
- Trạng thái: chờ

## X-470-s11011-f9: GPT-2, thứ tự cột 11011, học trên tất cả các dòng

- Giả thuyết: GPT-2 đọc mỗi nhân viên như một câu văn. Một thứ tự cột cho một "cách đọc". Mỗi thứ tự cột mới có lỗi khác nhau, nên trung bình nhiều thứ tự giảm nhiễu. Đây là hướng duy nhất còn kéo được blend lên. Học trên toàn bộ dòng có nhãn thay vì 4/5, mỗi thứ tự chỉ mất 1 lần train thay vì 5.
- Lệnh chạy: `x470-code:11011.9` trong dòng QUEUE của `EXEC/colab_run.py`, chương trình Colab tự lấy
- Số giờ: khoảng 5 (T4)
- Kỳ vọng: mỗi thứ tự mới khoảng +0.00002 cho blend riêng, giảm dần
- File ra: x470_<số thứ tự cột>orders_own_submission.csv, x470_<số>orders_public_submission.csv
- Trạng thái: chờ

## X-470-s12012-f9: GPT-2, thứ tự cột 12012, học trên tất cả các dòng

- Giả thuyết: GPT-2 đọc mỗi nhân viên như một câu văn. Một thứ tự cột cho một "cách đọc". Mỗi thứ tự cột mới có lỗi khác nhau, nên trung bình nhiều thứ tự giảm nhiễu. Đây là hướng duy nhất còn kéo được blend lên. Học trên toàn bộ dòng có nhãn thay vì 4/5, mỗi thứ tự chỉ mất 1 lần train thay vì 5.
- Lệnh chạy: `x470-code:12012.9` trong dòng QUEUE của `EXEC/colab_run.py`, chương trình Colab tự lấy
- Số giờ: khoảng 5 (T4)
- Kỳ vọng: mỗi thứ tự mới khoảng +0.00002 cho blend riêng, giảm dần
- File ra: x470_<số thứ tự cột>orders_own_submission.csv, x470_<số>orders_public_submission.csv
- Trạng thái: chờ

## X-470-s15015-f9: GPT-2, thứ tự cột 15015, học trên tất cả các dòng

- Giả thuyết: GPT-2 đọc mỗi nhân viên như một câu văn. Một thứ tự cột cho một "cách đọc". Mỗi thứ tự cột mới có lỗi khác nhau, nên trung bình nhiều thứ tự giảm nhiễu. Đây là hướng duy nhất còn kéo được blend lên. Học trên toàn bộ dòng có nhãn thay vì 4/5, mỗi thứ tự chỉ mất 1 lần train thay vì 5.
- Lệnh chạy: `x470-code:15015.9` trong dòng QUEUE của `EXEC/colab_run.py`, chương trình Colab tự lấy
- Số giờ: khoảng 5 (T4)
- Kỳ vọng: mỗi thứ tự mới khoảng +0.00002 cho blend riêng, giảm dần
- File ra: x470_<số thứ tự cột>orders_own_submission.csv, x470_<số>orders_public_submission.csv
- Trạng thái: chờ

## X-470-s17017-f9: GPT-2, thứ tự cột 17017, học trên tất cả các dòng

- Giả thuyết: GPT-2 đọc mỗi nhân viên như một câu văn. Một thứ tự cột cho một "cách đọc". Mỗi thứ tự cột mới có lỗi khác nhau, nên trung bình nhiều thứ tự giảm nhiễu. Đây là hướng duy nhất còn kéo được blend lên. Học trên toàn bộ dòng có nhãn thay vì 4/5, mỗi thứ tự chỉ mất 1 lần train thay vì 5.
- Lệnh chạy: `x470-code:17017.9` trong dòng QUEUE của `EXEC/colab_run.py`, chương trình Colab tự lấy
- Số giờ: khoảng 5 (T4)
- Kỳ vọng: mỗi thứ tự mới khoảng +0.00002 cho blend riêng, giảm dần
- File ra: x470_<số thứ tự cột>orders_own_submission.csv, x470_<số>orders_public_submission.csv
- Trạng thái: chờ

## X-470-s5005-f3: GPT-2, thứ tự cột 5005, fold 3

- Giả thuyết: GPT-2 đọc mỗi nhân viên như một câu văn. Một thứ tự cột cho một "cách đọc". Mỗi thứ tự cột mới có lỗi khác nhau, nên trung bình nhiều thứ tự giảm nhiễu. Đây là hướng duy nhất còn kéo được blend lên.
- Lệnh chạy: `x470-code:5005.3` trong dòng QUEUE của `EXEC/colab_run.py`, chương trình Colab tự lấy
- Số giờ: khoảng 5 (T4)
- Kỳ vọng: hoàn thiện điểm OOF của thứ tự 5005
- File ra: x470_<số thứ tự cột>orders_own_submission.csv, x470_<số>orders_public_submission.csv
- Trạng thái: chờ

## X-470-s5005-f4: GPT-2, thứ tự cột 5005, fold 4

- Giả thuyết: GPT-2 đọc mỗi nhân viên như một câu văn. Một thứ tự cột cho một "cách đọc". Mỗi thứ tự cột mới có lỗi khác nhau, nên trung bình nhiều thứ tự giảm nhiễu. Đây là hướng duy nhất còn kéo được blend lên.
- Lệnh chạy: `x470-code:5005.4` trong dòng QUEUE của `EXEC/colab_run.py`, chương trình Colab tự lấy
- Số giờ: khoảng 5 (T4)
- Kỳ vọng: hoàn thiện điểm OOF của thứ tự 5005
- File ra: x470_<số thứ tự cột>orders_own_submission.csv, x470_<số>orders_public_submission.csv
- Trạng thái: chờ
