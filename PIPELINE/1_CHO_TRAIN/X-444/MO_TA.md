# X-444

**Cách làm:** DistilGPT2 đã học sẵn, học 60 vòng trên 5000 dòng gốc, rồi 5 vòng trên dữ liệu thi, một thứ tự cột cố định cho mỗi seed. Điểm = log P(dòng | nghỉ việc) trừ log P(dòng | ở lại).

**Mã nguồn:** `model.py` trong thư mục này (bản gốc `EXEC/kernels/x444.py`)

## X-444: DistilGPT2

- Giả thuyết: Một mạng đã học sẵn khác họ sẽ sai ở chỗ khác với GPT-2 small, nên ghép vào có lợi dù đứng một mình yếu hơn. DistilGPT2 nhỏ và nhanh hơn 2 lần.
- Lệnh chạy: `x444-code:8008.0` trong dòng QUEUE của `EXEC/colab_run.py`, chương trình Colab tự lấy
- Số giờ: khoảng 2 (T4)
- Kỳ vọng: chưa biết, chưa ai thử trên dữ liệu này
- File ra: dự đoán của fold 0 để đo mức tăng
- Trạng thái: chờ
