# Đề bài chung — Kaggle Playground Series S6E12

Cập nhật: 2026-12-21. Tổng hợp từ tài liệu bàn giao và kinh nghiệm nghiên cứu của chương trình S6E12 trước đó.

- Cuộc thi: [Predicting Employee Attrition — Playground Series S6E12](https://www.kaggle.com/competitions/playground-series-s6e12).
- Mục tiêu: dự đoán xác suất nhân viên nghỉ việc (phân loại nhị phân); phấn đấu Top 5%.
- Dữ liệu được báo cáo: train 699.689 dòng, 27 đặc trưng ngoài ID và target; test 299.867 dòng; target `attrition`, Yes/No, tỷ lệ dương khoảng 17,79%; không có dữ liệu thiếu. Đây là dữ liệu bảng tổng hợp (synthetic).
- Độ đo: ROC-AUC trên xác suất liên tục của lớp dương; càng cao càng tốt.
- Hạn chót được báo cáo: 31/12/2026 23:59 UTC (01/01/2027 06:59 giờ Việt Nam).
- Public/private: khoảng 20%/80% tập test theo tài liệu cũ.
- Ràng buộc được báo cáo: 5 lượt submit/ngày, 2 submission được chọn chấm cuối. Việc dùng dữ liệu ngoài, giấy phép, quy định chia sẻ/chuyển dữ liệu và giới hạn chính thức phải đối chiếu luật Kaggle trước khi thực hiện. Chủ repo duyệt việc tốn tiền/quota đáng kể và nộp bài theo README. Mục tiêu không phát sinh thêm chi phí ngoài tài nguyên đã có.
- Tài nguyên tính toán (chủ repo xác nhận 2026-12-22):
  - **Kaggle** (quota miễn phí hàng tuần): dùng cho việc nhẹ, kiểm chứng nhanh, baseline và thí nghiệm tiêu chuẩn.
  - **Google Colab (200 CU):** **chỉ dành riêng cho Antigravity**, dùng cho việc nặng (GPU mạnh như L4/A100, High-RAM) và có thể chạy **song song** với Kaggle. GPT (điều phối chính) nắm thông tin này để phân công hợp lý, không giao tải Colab cho bên khác. Mọi tác vụ tiêu tốn CU/quota đáng kể vẫn qua cổng duyệt của chủ repo.
- Mốc tham khảo: chương trình cũ báo cáo Public LB cao nhất 0.83889 (V8), ngưỡng Top 5% ước tính tại thời điểm báo cáo 0.83896–0.83903+; chưa kiểm chứng lại ngưỡng hiện tại. Không coi điểm cũ là kết quả của repo này.

## Nguồn và mức độ xác minh

Ba tài liệu chủ repo cung cấp:
1. `research_handover_s6e12.md` — bàn giao lịch sử V0–V8, EDA, mô hình và kết quả, ngày 20/12/2026.
2. `RESEARCH_LESSONS.md` — kinh nghiệm thực nghiệm và các thất bại/rủi ro.
3. `V9_IMPLEMENTATION_PLAN.md` — kế hoạch V9 đã chỉnh sửa, ngày 21/12/2026; không phải kết quả V9.

Xem `RESULTS.md` để tra cứu hướng đã nghiên cứu, tiến trình kết quả và bài học. Các số liệu là báo cáo lịch sử do chủ repo cung cấp; chưa kiểm tra trực tiếp file train/test, leaderboard hoặc toàn bộ luật chính thức. Không đưa dữ liệu thô, mô hình/predictions, mã bí mật hoặc kho mô hình cũ vào GitHub.
