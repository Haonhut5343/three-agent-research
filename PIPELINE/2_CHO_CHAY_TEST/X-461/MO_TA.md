# X-461: GPT-2 trên TPU Kaggle: thứ tự 9009 (5 fold), 10010 (2 fold)

- Giả thuyết: Mỗi thứ tự cột GPT-2 sai một kiểu, trung bình lại thì đúng hơn. TPU miễn phí của Kaggle train được 8 fold cùng lúc.
- Cách làm: Công thức GPT-2 của X-431, bản JAX cho TPU, chấm bằng float32. Thêm một fold của thứ tự 1001 để kiểm tra với X-71.
- Kết quả train: fold đơn, AUC [0.837652, 0.836686, 0.83684, 0.836791, 0.836889, 0.837173, 0.836113, 0.837549]
- Nằm ở: kernel mytivi268/x461t-s6e12
- Chạy test: X-612 tự chạy khi đủ các phần
