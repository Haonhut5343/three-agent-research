# X-610-f1: Túi transformer rất nhỏ trên CPU, fold 1

- Giả thuyết: Nhiều mạng rất nhỏ, mỗi mạng đọc một thứ tự cột, trung bình lại có thể bằng vài mạng lớn. Máy CPU của Kaggle miễn phí nên thử không mất CU.
- Cách làm: Transformer sinh 96 x 3, học 5000 dòng gốc trước, rồi 10 vòng trên dữ liệu thi, thứ tự cột cố định cho mỗi mạng. Khoảng 5 mạng trong 10.5 giờ.
- Kết quả train: fold đơn, AUC [0.836081]
- Nằm ở: kernel mytivi268/x610f1-s6e12
- Chạy test: X-611 tự chạy khi đủ các phần
