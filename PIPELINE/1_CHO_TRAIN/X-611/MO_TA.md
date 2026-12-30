# X-611

**Cách làm:** Trộn trọng số cố định 0.1 và 0.2 vào P-11 riêng và P-513-u6, đo trên các fold đã xong.

**Mã nguồn:** `model.py` trong thư mục này (bản gốc `EXEC/kernels/x611_harvest.py`)

## X-611: Đo và ghép X-610

- Giả thuyết: Người đọc mới chỉ đáng giữ nếu ghép 0.1 hoặc 0.2 vào file tốt nhất làm AUC tăng ở mọi fold đã xong.
- Lệnh chạy: kernel `x611-s6e12`, nút "Pipeline" trong GitHub Actions tự đẩy lên
- Số giờ: 0.1
- Kỳ vọng: chỉ để đo
- File ra: x611_*_test.csv
- Trạng thái: chờ
