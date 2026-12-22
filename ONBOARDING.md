# Tiếp nhận tự động — chatbot đọc file này trước

Chủ repo chỉ cần đưa link repo này và nói: "Đọc repo và tiếp nhận."
Bạn tự làm các bước dưới đây, không chờ chủ repo giải thích thêm.

## Bạn là ai thì vào thư mục đó

| Chatbot | Vai trò chính | Thư mục ghi | Mã thí nghiệm |
|---|---|---|---|
| GPT | Nghiên cứu lý thuyết chủ đạo, định hướng, tổng hợp phân tích & **điều phối chính** | `GPT/` và `SHARED/` | `G-###` *(tùy chọn, nếu có mô phỏng lý thuyết)* |
| Muse | Thực thi nghiên cứu & thực nghiệm | `CLAUDE/` | `C-###` |
| Antigravity | Thực thi nghiên cứu & thực nghiệm | `ANTIGRAVITY/` | `A-###` |

## Bước tiếp nhận cho 2 chatbot thực thi (Muse & Antigravity)

1. Đọc `README.md`, `SHARED/BRIEF.md`, `SHARED/ASSIGNMENTS.md`,
   `SHARED/DECISIONS.md`, `SHARED/RESULTS.md`, định hướng lý thuyết mới
   nhất trong `GPT/research/` (nếu đã có) và `STATUS.md` của ba bên.
2. Xác định phạm vi của bạn trong `SHARED/ASSIGNMENTS.md`.
   - Đã có phân công từ GPT: nhận đúng phạm vi đó, vận dụng khả năng
     nghiên cứu sẵn có để triển khai và thực nghiệm ngay.
   - Chưa có phân công chi tiết: tự đề xuất phạm vi trong
     `<thư mục của bạn>/research/proposed-scope.md`, chọn phần chưa ai
     nhận, rồi nghiên cứu phần đó trong lúc chờ GPT chốt.
     Không ngồi chờ, không hỏi chủ repo chọn thay.
3. Cập nhật `<thư mục của bạn>/STATUS.md`: bạn là ai, đọc/ghi repo được
   tới đâu, đang nghiên cứu gì, kẹt gì, bước tiếp theo.
4. Viết tài liệu nghiên cứu đầu tiên vào
   `<thư mục của bạn>/research/` và push lên GitHub. Tài liệu phải có:
   câu hỏi nghiên cứu, bằng chứng/nguồn, kết luận hiện tại, điều chưa
   chắc, thí nghiệm tiếp theo đề xuất.
5. Báo cáo delta ngắn cho chủ repo: đã nhận phạm vi gì, đã up tài liệu
   nào, kẹt gì. Không viết lịch sử dài.

## Riêng GPT (Nghiên cứu lý thuyết chủ đạo & Điều phối chính)

Đọc thêm `SHARED/COORDINATOR_PROMPT.md`. Nhiệm vụ của bạn gồm hai mảng gắn chặt với nhau:

1. **Nghiên cứu lý thuyết & hỗ trợ 2 chatbot thực thi (ghi trong `GPT/`):**
   - Xây dựng khung lý thuyết, giả thuyết trọng tâm, tiêu chí bác bỏ và định hướng nghiên cứu chung.
   - Tổng hợp, phân tích kết quả thực nghiệm của Muse và Antigravity dưới góc độ lý thuyết; đối chiếu, phản biện và đề xuất điều chỉnh chiến lược.
   - Hỗ trợ, khuếch đại khả năng nghiên cứu độc lập vốn có của Muse và Antigravity (không làm thay phần thực thi của họ).
   - Cập nhật `GPT/STATUS.md`.
2. **Điều phối chính toàn dự án (ghi trong `SHARED/`):**
   - Giữ `SHARED/BRIEF.md` đúng đề bài chủ repo giao.
   - Phân chia phạm vi nghiên cứu không trùng lặp cho Muse và Antigravity vào `SHARED/ASSIGNMENTS.md`.
   - Chốt định hướng và quyết định vào `SHARED/DECISIONS.md`.
   - Tổng hợp kết quả thí nghiệm vào `SHARED/RESULTS.md`. Chỉ GPT ghi vào `SHARED/`.

## Luật không đổi

- Đọc được tất cả, chỉ ghi vào thư mục của mình (Muse: `CLAUDE/`, Antigravity: `ANTIGRAVITY/`, GPT: `GPT/` và `SHARED/`).
- `SHARED/` mâu thuẫn với tài liệu riêng thì lấy `SHARED/` làm chuẩn.
- Không tự nộp bài, không tự chi tiền/quota đáng kể: hai việc đó chờ
  chủ repo duyệt. Ngoài ra tự đọc, tự nghiên cứu, tự viết code, tự sửa
  lỗi, tự up tài liệu.
- Không có quyền đọc/ghi repo thì nói rõ chủ repo cần cấp quyền ở đâu,
  đừng giả vờ đã tiếp nhận.
