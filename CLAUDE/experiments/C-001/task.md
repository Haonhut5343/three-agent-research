# C-001 — Kiểm chứng đề bài S6E12 trên máy ảo Kaggle

- Giả thuyết: các số liệu dữ liệu trong `SHARED/BRIEF.md` (train
  699.689 dòng, test 299.867 dòng, 27 đặc trưng ngoài ID/target,
  tỷ lệ dương khoảng 17,79%, không thiếu dữ liệu) khớp với dữ liệu
  thật của cuộc thi trên Kaggle. Đây là thí nghiệm kiểm chứng, không
  phải thí nghiệm mô hình.
- Dữ liệu: competition `playground-series-s6e12` gắn trực tiếp trong
  notebook Kaggle; dữ liệu không rời Kaggle, không đưa vào GitHub.
- Cách chạy: `audit.py` trong cùng thư mục, CPU, không train, không
  nộp bài. Chủ repo đã duyệt tạm thời dùng máy ảo Kaggle ngày
  2026-12-21.
- Nơi chạy dự kiến: Kaggle Notebook (qua trình duyệt, chưa có quyền
  Kaggle CLI).
- Giới hạn thời gian/quota: một lần chạy audit vài phút CPU; không
  GPU, không submit.
- Tiêu chí thành công (chốt trước khi chạy): in ra JSON gồm shape
  train/test, cột và kiểu dữ liệu, phân phối target, số ô thiếu,
  trùng ID, giá trị test chưa thấy trong train, cột bậc thang một
  chữ số thập phân và môi trường chạy; đối chiếu từng số với
  `SHARED/BRIEF.md` và ghi khớp/lệch vào `result.json`.
- Cần chủ repo duyệt trước khi chạy? Đã duyệt dùng máy ảo Kaggle
  tạm thời (2026-12-21). Nộp bài vẫn cần duyệt riêng và không nằm
  trong thí nghiệm này.
- Ngoài phạm vi: không thực thi V9 (theo `SHARED/RESULTS.md`), không
  lặp lại pilot exact-token đã biết kết quả cộng đồng, không coi số
  lịch sử V0–V8 là kết quả của repo này.
