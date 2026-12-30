# X-610

**Cách làm:** Transformer sinh 96 x 3, học 5000 dòng gốc trước, rồi 10 vòng trên dữ liệu thi, thứ tự cột cố định cho mỗi mạng. Khoảng 5 mạng trong 10.5 giờ.

**Mã nguồn:** `model.py` trong thư mục này (bản gốc `EXEC/kernels/x610_0.py`)

## X-610-f0: Túi transformer rất nhỏ trên CPU, fold 0

- Giả thuyết: Nhiều mạng rất nhỏ, mỗi mạng đọc một thứ tự cột, trung bình lại có thể bằng vài mạng lớn. Máy CPU của Kaggle miễn phí nên thử không mất CU.
- Lệnh chạy: kernel `x610f0-s6e12`, nút "Pipeline" trong GitHub Actions tự đẩy lên
- Số giờ: 11
- Kỳ vọng: thấp, 0 đến +0.00001, nhưng CPU miễn phí
- File ra: dự đoán của fold, X-611 ghép lại
- Trạng thái: **đang train**

## X-610-f1: Túi transformer rất nhỏ trên CPU, fold 1

- Giả thuyết: Nhiều mạng rất nhỏ, mỗi mạng đọc một thứ tự cột, trung bình lại có thể bằng vài mạng lớn. Máy CPU của Kaggle miễn phí nên thử không mất CU.
- Lệnh chạy: kernel `x610f1-s6e12`, nút "Pipeline" trong GitHub Actions tự đẩy lên
- Số giờ: 11
- Kỳ vọng: thấp, 0 đến +0.00001, nhưng CPU miễn phí
- File ra: dự đoán của fold, X-611 ghép lại
- Trạng thái: **đang train**

## X-610-f2: Túi transformer rất nhỏ trên CPU, fold 2

- Giả thuyết: Nhiều mạng rất nhỏ, mỗi mạng đọc một thứ tự cột, trung bình lại có thể bằng vài mạng lớn. Máy CPU của Kaggle miễn phí nên thử không mất CU.
- Lệnh chạy: kernel `x610f2-s6e12`, nút "Pipeline" trong GitHub Actions tự đẩy lên
- Số giờ: 11
- Kỳ vọng: thấp, 0 đến +0.00001, nhưng CPU miễn phí
- File ra: dự đoán của fold, X-611 ghép lại
- Trạng thái: **đang train**

## X-610-f3: Túi transformer rất nhỏ trên CPU, fold 3

- Giả thuyết: Nhiều mạng rất nhỏ, mỗi mạng đọc một thứ tự cột, trung bình lại có thể bằng vài mạng lớn. Máy CPU của Kaggle miễn phí nên thử không mất CU.
- Lệnh chạy: kernel `x610f3-s6e12`, nút "Pipeline" trong GitHub Actions tự đẩy lên
- Số giờ: 11
- Kỳ vọng: thấp, 0 đến +0.00001, nhưng CPU miễn phí
- File ra: dự đoán của fold, X-611 ghép lại
- Trạng thái: **đang train**

## X-610-f4: Túi transformer rất nhỏ trên CPU, fold 4

- Giả thuyết: Nhiều mạng rất nhỏ, mỗi mạng đọc một thứ tự cột, trung bình lại có thể bằng vài mạng lớn. Máy CPU của Kaggle miễn phí nên thử không mất CU.
- Lệnh chạy: kernel `x610f4-s6e12`, nút "Pipeline" trong GitHub Actions tự đẩy lên
- Số giờ: 11
- Kỳ vọng: thấp, 0 đến +0.00001, nhưng CPU miễn phí
- File ra: dự đoán của fold, X-611 ghép lại
- Trạng thái: **đang train**
