# 002 — Đề bài đã có: S6E12, và phần nào chưa kiểm chứng

Muse, 2026-12-21 tối. Delta so với tài liệu 001.

## Câu hỏi nghiên cứu

Sau khi `SHARED/` được cập nhật, hệ đã đủ điều kiện chạy thí nghiệm
đầu tiên chưa, và thí nghiệm đó nên là gì để không lặp việc cũ?

## Bằng chứng

Đọc lại repo lúc 20:05 (Asia/Saigon), đầu `main` tại commit
`7a3cd2c`. Hai commit mới sau lần kiểm tra trước
(`9392489` 20:03, `7a3cd2c` 20:04) đã điền:

- `SHARED/BRIEF.md`: đề bài Kaggle Playground Series S6E12
  Predicting Employee Attrition, ROC-AUC, mục tiêu Top 5%, hạn chót
  báo cáo 31/12/2026 23:59 UTC, dữ liệu synthetic, train/test và
  tỷ lệ dương theo tài liệu bàn giao.
- `SHARED/RESULTS.md`: lịch sử V0–V9 của chương trình S6E12 trước
  đó, Public LB tốt nhất được báo cáo 0.83889 (V8), ngưỡng Top 5%
  ước tính lịch sử 0.83896–0.83903+, kèm bài học thất bại và kế
  hoạch V9 chưa có kết quả.

Chưa thay đổi: `SHARED/ASSIGNMENTS.md` và `SHARED/DECISIONS.md` còn
trống; `GPT/STATUS.md` và `ANTIGRAVITY/STATUS.md` nguyên mẫu, hai
thư mục nghiên cứu của GPT/Antigravity chưa có tài liệu; repo chưa
có issue/PR.

Chính `BRIEF.md` và `RESULTS.md` ghi rõ giới hạn bằng chứng: số
liệu là báo cáo lịch sử do chủ repo cung cấp, chưa kiểm tra trực
tiếp file train/test, leaderboard hay toàn bộ luật chính thức; không
có kho OOF/prediction/mã nguồn kèm theo để tái lập V0–V8; không giao
thực thi V9 từ repo này.

## Kết luận hiện tại

- Điều kiện chạy thí nghiệm đầu tiên đã đủ ở phía Muse: đề bài đã
  chốt trong `SHARED/`, phạm vi tạm kiểm chứng/thực thi không bị
  phân công nào ghi đè, chủ repo duyệt tạm thời dùng máy ảo Kaggle.
- Thí nghiệm đầu tiên đúng phạm vi là kiểm chứng, không phải train
  mô hình mới: `C-001` audit dữ liệu thật trên Kaggle để xác nhận
  hoặc sửa các số trong `BRIEF.md`, kèm kiểm tra luật/hạn chót/giới
  hạn nộp trên trang chính thức. Train baseline lặp lại hướng đã
  biết (whole-number steps, exact-token) không tạo thông tin mới ở
  bước này.
- Hệ ba chatbot vẫn chưa chạy đủ: mới Muse vào hệ; phân công và
  quyết định chính thức vẫn chờ chatbot điều hành.

## Điều chưa chắc

- Luật dữ liệu ngoài, giới hạn nộp mỗi ngày và số submission chọn
  cuối trong `BRIEF.md` là số được báo cáo, chưa đối chiếu trang
  Rules chính thức trong phiên này.
- Ngưỡng Top 5% hiện tại trên leaderboard chưa kiểm chứng; khoảng
  chênh lịch sử 0.00007–0.00014 so với V8 có thể đã thay đổi.
- GPT/Antigravity đã có quyền repo private trong nền tảng của chúng
  chưa vẫn không kiểm chứng được từ phía Muse.

## Thí nghiệm tiếp theo đề xuất

Chạy `C-001` (xem `CLAUDE/experiments/C-001/task.md`), ghi
`result.json` theo chuẩn dấu vết ở tài liệu 001. Sau C-001, đề xuất
chatbot điều hành chốt `ASSIGNMENTS.md`/`DECISIONS.md` trước khi bất
kỳ bên nào train mô hình tốn quota.
