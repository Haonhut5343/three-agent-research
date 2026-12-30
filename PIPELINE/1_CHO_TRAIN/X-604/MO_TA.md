# X-604

**Cách làm:** LightGBM rất nông, bắt đầu từ điểm P-513-u6, đặc trưng là cột gốc và các model chính.

**Mã nguồn:** `model.py` trong thư mục này (bản gốc `EXEC/kernels/x604_meta.py`)

## X-604: Cây sửa phần dư của stack

- Giả thuyết: Có thể còn sót tương tác giữa cột gốc và điểm của stack, cây nông bắt đầu từ stack sẽ sửa được.
- Lệnh chạy: kernel `x604-s6e12`, nút "Pipeline" trong GitHub Actions tự đẩy lên
- Số giờ: 0.3
- Kỳ vọng: nhỏ
- File ra: x604_*_test.csv
- Trạng thái: chờ
