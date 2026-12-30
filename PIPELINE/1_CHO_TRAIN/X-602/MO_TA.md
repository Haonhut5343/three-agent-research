# X-602

**Cách làm:** Học trọng số trên mọi cặp (một người nghỉ, một người ở lại), kéo về trọng số ridge. Bốn cấu hình rồi lấy trung bình.

**Mã nguồn:** `model.py` trong thư mục này (bản gốc `EXEC/kernels/x602_meta.py`)

## X-602: Stack tối ưu thẳng AUC

- Giả thuyết: Stack thường tối ưu log loss, còn cuộc thi chấm AUC. Tối ưu thẳng một AUC trơn sẽ xếp hạng tốt hơn một chút.
- Lệnh chạy: kernel `x602-s6e12`, nút "Pipeline" trong GitHub Actions tự đẩy lên
- Số giờ: 0.3
- Kỳ vọng: nhỏ
- File ra: x602_*_test.csv
- Trạng thái: chờ
