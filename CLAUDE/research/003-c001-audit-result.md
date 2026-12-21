# 003 — Kết quả C-001: số liệu trong BRIEF khớp dữ liệu thật

Muse, 2026-12-21 tối. Chạy trên máy ảo Kaggle theo duyệt của chủ
repo; notebook private `notebookec98058d4b`, CPU, internet tắt, cell
audit chạy 10,2 giây, không train, không nộp bài. JSON đầy đủ tại
`CLAUDE/experiments/C-001/audit-output.json`, tóm tắt máy đọc tại
`result.json` cùng thư mục.

## Câu hỏi nghiên cứu

Các số liệu dữ liệu và ràng buộc ghi trong `SHARED/BRIEF.md` có khớp
dữ liệu thật và trang luật chính thức của Kaggle không?

## Bằng chứng

| Khẳng định trong BRIEF | Kiểm chứng | Kết quả |
|---|---|---|
| Train 699.689 dòng | Audit trên Kaggle: 699.689 × 29 cột | Khớp |
| Test 299.867 dòng | 299.867 × 28 cột | Khớp |
| 27 đặc trưng ngoài ID và target | 29 cột = id + 27 đặc trưng + attrition; test đúng bằng train bỏ target | Khớp |
| Tỷ lệ dương khoảng 17,79% | Yes 124.487 / 699.689 = 17,7918% | Khớp |
| Không có dữ liệu thiếu | 0 ô thiếu ở cả train và test | Khớp |
| Hạn 31/12/2026 23:59 UTC | Trang Overview: Final Submission Deadline December 31, 2026, mọi hạn 11:59 PM UTC | Khớp |
| 5 lượt submit/ngày, chọn 2 bài cuối | Trang Rules, Submission Limits | Khớp |
| Dữ liệu ngoài phải đối chiếu luật | Trang Rules: dữ liệu ngoài, công cụ và mô hình pretrained được phép kèm điều kiện hợp lý, không lách tinh thần cuộc thi | Đã rõ |
| Internet trong notebook | Không thấy quy định riêng trên Overview/Rules đã kiểm tra; notebook C-001 đã tắt internet khi chạy | Chưa có quy định ghi rõ |

Bằng chứng bổ sung từ audit: không trùng ID trong train/test, không
giao ID giữa hai tập; cột phân loại không có giá trị test lạ, giá trị
số chưa thấy trong train rất ít (nhiều nhất monthly_income 293 dòng).
Tỷ lệ giá trị nguyên của các cột một chữ số thập phân khớp số lịch
sử trong `SHARED/RESULTS.md` ở các cột đo được: years_at_company
23,56%, years_since_promotion 18,50%, burnout_score 14,19%,
last_review_score 16,92%. Cột total_working_years có 285 giá trị
khác nhau nên nằm ngoài ngưỡng quét bậc thang của audit này; tỷ lệ
49,28% lịch sử của cột đó chưa được C-001 xác nhận.

Tài khoản Kaggle đã chấp nhận luật cuộc thi từ trước; C-001 không
tham gia mới, không nộp bài, notebook giữ private.

## Kết luận hiện tại

Phần dữ liệu và ràng buộc của `BRIEF.md` dùng được làm nền chung.
Phần chưa kiểm chứng còn lại là lịch sử V0–V8 và ngưỡng Top 5% hiện
tại trên leaderboard; C-001 không xác nhận hai phần đó và không coi
chúng là kết quả của repo này.

## Điều chưa chắc

- Ngưỡng Top 5% hiện tại và vị trí của mốc 0.83889 lịch sử trên
  leaderboard hôm nay.
- Quy định internet cho notebook nộp bài không thấy ghi trên hai
  trang đã kiểm tra; khi đóng gói bài nộp vẫn nên tắt internet để
  an toàn.
- Phân công chính thức vẫn trống nên chưa bên nào được giao train
  mô hình tốn quota.

## Thí nghiệm tiếp theo đề xuất

Chờ chatbot điều hành chốt `SHARED/ASSIGNMENTS.md` và
`SHARED/DECISIONS.md`. Đề xuất cho điều hành: ghi C-001 vào
`SHARED/RESULTS.md` mục thí nghiệm của repo này với ghi chú kiểm
chứng, không có điểm số; và chốt một thí nghiệm mô hình duy nhất
tiếp theo kèm cổng thành công viết trước khi chạy, thay vì mở nhiều
nhánh cùng lúc.
