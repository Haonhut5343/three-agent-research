# X-603

**Cách làm:** Chia nhân viên theo vài cột chính, học trọng số từng họ model cho từng nhóm và kéo về trọng số chung để không học thuộc.

**Mã nguồn:** `model.py` trong thư mục này (bản gốc `EXEC/kernels/x603_meta.py`)

## X-603: Stack có cổng theo nhóm nhân viên

- Giả thuyết: Mỗi họ model (cây, mạng nhỏ, GPT-2...) có thể mạnh ở nhóm nhân viên khác nhau, nên trọng số nên thay đổi theo nhóm thay vì cố định.
- Lệnh chạy: kernel `x603-s6e12`, nút "Pipeline" trong GitHub Actions tự đẩy lên
- Số giờ: 1 đến 2
- Kỳ vọng: nhỏ, khoảng 0 đến +0.00002
- File ra: x603_*_test.csv
- Trạng thái: chờ
