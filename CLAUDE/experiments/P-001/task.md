# P-001 + Q0 — Xây portfolio S6E12 trên Kaggle

- Giả thuyết: portfolio ba họ mô hình mạnh (CatBoost token chính
  xác, LightGBM nông đặc trưng gốc, HistGradientBoosting one-hot giá
  trị chính xác) gộp hạng đạt OOF quanh trần cộng đồng đã báo cáo;
  Q0 kiểm tra tín hiệu ID/thứ tự dòng, trùng gần train–test và đường
  cong trung bình seed.
- Dữ liệu: competition `playground-series-s6e12` gắn trong notebook
  Kaggle; dữ liệu không rời Kaggle.
- Cách chạy: `train.py` cùng thư mục, 5 fold stratified seed 42,
  GPU nếu có, không nộp bài. Chủ repo duyệt triển khai lên Kaggle
  ngày 22/12/2026.
- Tiêu chí: báo cáo OOF từng họ và gộp hạng kèm fold AUC, Q0 đầy
  đủ, môi trường và thời gian chạy vào `result.json`. Ngưỡng tham
  chiếu đường B: OOF tối thiểu 0,8366 và cận dưới CI 90% vượt
  0,8355; không gọi là nested vì chọn lọc chưa nằm trong vòng lồng.
- Cần duyệt nộp bài riêng: có, không nằm trong thí nghiệm này.
