# X-606-bag-own-members

**Trạng thái:** chờ chấm (chưa nộp)

**Giả thuyết:** Trọng số của stack lớn cũng có nhiễu. Trung bình 24 stack, mỗi stack chỉ thấy một nửa số model hoặc một nửa số dòng, giữ tín hiệu và bỏ bớt nhiễu.

**Cách làm:** Ridge logistic như P-513-u6 và P-11, lặp 24 túi. Bốn model sinh mạnh nhất luôn có mặt. Chấm ở fold không dùng để học. Cấu hình: own models, every bag sees the four generative readers and a random half of the others.

**Model đã dùng:** các model tự train như P-11 riêng

| | |
|---|---|
| Điểm OOF | 0.837719 |
| So với file gốc | +0.000005 so với P-11 riêng, 3/5 fold tăng, cận dưới 95% -0.000007 |
| File gốc trên Kaggle | kernel mytivi268/x606-s6e12, file x606_bag_own_members_test.csv |
| sha256 | 430165a3b822567218390c60a6342fcce11f86a30d0a722228e56b8b2eaa6908 |
| Mã nguồn | EXEC/kernels/x606_meta.py |

Trong thư mục này: `submission.csv` (nộp thẳng được) và `model.py` (mã đã tạo ra file). Bản sao trên Kaggle, có thêm `result.json`: https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `3_CHO_CHAM/X-606-bag-own-members`.
