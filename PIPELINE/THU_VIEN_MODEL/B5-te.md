# B5-te

- Giả thuyết: Mã hóa mục tiêu lồng trong fold giúp mọi loại cây.
- Model: te bagged over 5 inner splits
- Điểm OOF: 0.83635
- Mã nguồn: [EXEC/models/te.py](../../EXEC/models/te.py)
- Dự đoán OOF và test nằm trong data set riêng `mytivi268/s6e12-private-bank` hoặc kernel cùng tên. Mạng hoặc cây không được lưu ở thời điểm đó, muốn có lại thì chạy lại mã nguồn (cùng seed, cùng kết quả).
