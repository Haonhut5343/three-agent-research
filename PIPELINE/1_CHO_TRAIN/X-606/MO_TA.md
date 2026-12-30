# X-606

**Cách làm:** Ridge logistic như P-513-u6 và P-11, lặp 24 túi. Bốn model sinh mạnh nhất luôn có mặt. Chấm ở fold không dùng để học.

**Mã nguồn:** `model.py` trong thư mục này (bản gốc `EXEC/kernels/x606_meta.py`)

## X-606: Stack nhiều túi

- Giả thuyết: Trọng số của stack lớn cũng có nhiễu. Trung bình 24 stack, mỗi stack chỉ thấy một nửa số model hoặc một nửa số dòng, giữ tín hiệu và bỏ bớt nhiễu.
- Lệnh chạy: kernel `x606-s6e12`, nút "Pipeline" trong GitHub Actions tự đẩy lên
- Số giờ: 1 đến 3
- Kỳ vọng: nhỏ, khoảng 0 đến +0.00002
- File ra: x606_*_test.csv
- Trạng thái: đang train
