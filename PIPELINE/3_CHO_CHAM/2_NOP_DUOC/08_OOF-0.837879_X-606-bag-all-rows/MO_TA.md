# X-606-bag-all-rows

**Trạng thái:** chờ chấm (chưa nộp)

**Giả thuyết:** Trọng số của stack lớn cũng có nhiễu. Trung bình 24 stack, mỗi stack chỉ thấy một nửa số model hoặc một nửa số dòng, giữ tín hiệu và bỏ bớt nhiễu.

**Cách làm:** Ridge logistic như P-513-u6 và P-11, lặp 24 túi. Bốn model sinh mạnh nhất luôn có mặt. Chấm ở fold không dùng để học. Cấu hình: all members, every bag sees a random half of the rows.

**Model đã dùng:** kho model tự train và công khai như P-513-u6

| | |
|---|---|
| Điểm OOF | 0.837879 |
| So với file gốc | -0.000020 so với P-513-u6, 0/5 fold tăng, cận dưới 95% -0.000034 |
| File gốc trên Kaggle | kernel mytivi268/x606-s6e12, file x606_bag_all_rows_test.csv |
| sha256 | 8672ab01a0d06583174ebf7f984c03bb7357996c7fd79c03a0e213397aafb666 |
| Mã nguồn | EXEC/kernels/x606_meta.py |

Trong thư mục này: `submission.csv` (nộp thẳng được) và `model.py` (mã đã tạo ra file). Bản sao trên Kaggle, có thêm `result.json`: https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `3_CHO_CHAM/X-606-bag-all-rows`.
