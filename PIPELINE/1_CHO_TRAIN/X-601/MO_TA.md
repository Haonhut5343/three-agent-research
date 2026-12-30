# X-601

**Cách làm:** Bắt đầu từ vài model mạnh nhất, mỗi bước thêm (được lặp lại) model làm AUC tăng nhiều nhất, lặp trên nhiều túi model ngẫu nhiên rồi lấy trung bình. Chọn trên 4 fold, chấm ở fold thứ 5.

**Mã nguồn:** `model.py` trong thư mục này (bản gốc `EXEC/kernels/x601_meta.py`)

## X-601: Chọn tham lam các model vào blend (Caruana)

- Giả thuyết: Ridge cho cả ~395 model một trọng số nhỏ nên mang theo nhiễu. Nếu chỉ thêm từng model một, mỗi lần chọn model làm AUC tăng nhiều nhất, blend sẽ gọn và bền hơn.
- Lệnh chạy: kernel `x601-s6e12`, nút "Pipeline" trong GitHub Actions tự đẩy lên
- Số giờ: 1 đến 2
- Kỳ vọng: nhỏ, khoảng 0 đến +0.00002
- File ra: x601_*_test.csv
- Trạng thái: đang train
