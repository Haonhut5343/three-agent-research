# X-461

**Cách làm:** Công thức GPT-2 của X-431, bản JAX cho TPU, chấm bằng float32. Thêm một fold của thứ tự 1001 để kiểm tra với X-71.

**Mã nguồn:** `model.py` trong thư mục này (bản gốc `EXEC/kernels/x431_tpu_9009f0_9009f1_9009f2_9009f3_9009f4_1001f0_10010f0_10010f1.py`)

## X-461: GPT-2 trên TPU Kaggle: thứ tự 9009 (5 fold), 10010 (2 fold)

- Giả thuyết: Mỗi thứ tự cột GPT-2 sai một kiểu, trung bình lại thì đúng hơn. TPU miễn phí của Kaggle train được 8 fold cùng lúc.
- Lệnh chạy: kernel `x461t-s6e12`, nút "Pipeline" trong GitHub Actions tự đẩy lên
- Số giờ: tối đa 9
- Kỳ vọng: khoảng +0.00002 cho blend riêng mỗi thứ tự
- File ra: dự đoán của từng fold, X-612 ghép lại
- Trạng thái: **đang train**
