# X-445

**Cách làm:** GPT-2 medium đã học sẵn, học 60 vòng trên 5000 dòng gốc, rồi 3 vòng trên dữ liệu thi, một thứ tự cột cố định cho mỗi seed. Điểm = log P(dòng | nghỉ việc) trừ log P(dòng | ở lại).

**Mã nguồn:** `model.py` trong thư mục này (bản gốc `EXEC/kernels/x445.py`)

## X-445: GPT-2 medium

- Giả thuyết: Mạng lớn hơn (355 triệu tham số) đọc quan hệ giữa các cột tốt hơn GPT-2 small.
- Lệnh chạy: `x445-code:13013.0` trong dòng QUEUE của `EXEC/colab_run.py`, chương trình Colab tự lấy
- Số giờ: khoảng 4 (A100), quá lâu trên T4
- Kỳ vọng: chưa biết, chỉ chạy khi có A100 hoặc L4
- File ra: dự đoán của fold 0 để đo mức tăng
- Trạng thái: chờ
