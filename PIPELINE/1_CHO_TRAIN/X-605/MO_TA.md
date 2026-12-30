# X-605

**Cách làm:** Mỗi cách ghép góp một file, chọn file trên 4 fold còn lại, rồi lấy trung bình đều cùng với file gốc. Không học trọng số.

**Mã nguồn:** `model.py` trong thư mục này (bản gốc `EXEC/kernels/x605_mean.py`)

## X-605: Trung bình các cách ghép tốt nhất

- Giả thuyết: Mỗi cách ghép (ridge, tối ưu AUC, tham lam, có cổng, nhiều túi) có nhiễu riêng. Trung bình của chúng ít nhất bằng cách tốt nhất và an toàn hơn trên private.
- Lệnh chạy: kernel `x605-s6e12`, nút "Pipeline" trong GitHub Actions tự đẩy lên
- Số giờ: 0.2
- Kỳ vọng: khoảng +0.00001 đến +0.00003, ít rủi ro
- File ra: x605_mean_public_test.csv, x605_mean_own_test.csv
- Trạng thái: đang train
