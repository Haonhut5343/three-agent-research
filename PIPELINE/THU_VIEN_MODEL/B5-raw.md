# B5-raw

- Giả thuyết: Mốc xuất phát: cây quyết định trên cột gốc, thử độ sâu, cách khởi đầu và hàm mất mát.
- Model: raw bagged over 5 inner splits
- Điểm OOF: 0.835971
- Mã nguồn: [EXEC/models/raw.py](../../EXEC/models/raw.py)
- Dự đoán OOF và test nằm trong data set riêng `mytivi268/s6e12-private-bank` hoặc kernel cùng tên. Mạng hoặc cây không được lưu ở thời điểm đó, muốn có lại thì chạy lại mã nguồn (cùng seed, cùng kết quả).
