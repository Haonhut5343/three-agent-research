# X-606-bag-all-half-u6

**Trạng thái:** chờ chấm (chưa nộp)

**Giả thuyết:** Trọng số của stack lớn cũng có nhiễu. Trung bình 24 stack, mỗi stack chỉ thấy một nửa số model hoặc một nửa số dòng, giữ tín hiệu và bỏ bớt nhiễu.

**Cách làm:** Ridge logistic như P-513-u6 và P-11, lặp 24 túi. Bốn model sinh mạnh nhất luôn có mặt. Chấm ở fold không dùng để học. Cấu hình: half bagged stack, half P-513-u6.

**Model đã dùng:** kho model tự train và công khai như P-513-u6

| | |
|---|---|
| Điểm OOF | 0.837885 |
| So với file gốc | -0.000015 so với P-513-u6, 0/5 fold tăng, cận dưới 95% -0.000024 |
| File gốc trên Kaggle | kernel mytivi268/x606-s6e12, file x606_bag_all_half_u6_test.csv |
| sha256 | 8be0a8e2f14c6b8fef263a701b4ed964d4e6c25d34c700d5b5626793bf805fb2 |
| Mã nguồn | EXEC/kernels/x606_meta.py |

Trong thư mục này: `submission.csv` (nộp thẳng được) và `model.py` (mã đã tạo ra file). Bản sao trên Kaggle, có thêm `result.json`: https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `3_CHO_CHAM/X-606-bag-all-half-u6`.
