# X-446

**Cách làm:** Pythia-70m đã học sẵn, học 60 vòng trên 5000 dòng gốc, rồi 5 vòng trên dữ liệu thi, một thứ tự cột cố định cho mỗi seed. Điểm = log P(dòng | nghỉ việc) trừ log P(dòng | ở lại).

**Mã nguồn:** `model.py` trong thư mục này (bản gốc `EXEC/kernels/x446.py`)

## X-446: Pythia-70m

- Giả thuyết: Một mạng đã học sẵn khác họ sẽ sai ở chỗ khác với GPT-2 small, nên ghép vào có lợi dù đứng một mình yếu hơn. Pythia có cách tách từ và dữ liệu học khác hẳn GPT-2.
- Lệnh chạy: `x446-code:16016.0` trong dòng QUEUE của `EXEC/colab_run.py`, chương trình Colab tự lấy
- Số giờ: khoảng 1.5 (T4)
- Kỳ vọng: chưa biết
- File ra: dự đoán của fold 0 để đo mức tăng
- Trạng thái: chờ
