# Tiếp nhận tự động — chatbot đọc file này trước

Chủ repo chỉ cần đưa link repo này và nói: "Đọc repo và tiếp nhận."
Bạn tự làm các bước dưới đây, không chờ chủ repo giải thích thêm.

## Bạn là ai thì vào thư mục đó

| Chatbot | Thư mục của bạn | Mã thí nghiệm |
|---|---|---|
| GPT | `GPT/` | `G-###` |
| Muse | `CLAUDE/` | `C-###` |
| Antigravity | `ANTIGRAVITY/` | `A-###` |
| Chatbot điều hành | `SHARED/` | — |

## Bước tiếp nhận (làm ngay trong lượt đầu tiên)

1. Đọc `README.md`, `SHARED/BRIEF.md`, `SHARED/ASSIGNMENTS.md`,
   `SHARED/DECISIONS.md`, `SHARED/RESULTS.md` và `STATUS.md` của ba bên.
2. Xác định phạm vi của bạn trong `SHARED/ASSIGNMENTS.md`.
   - Đã có phân công: nhận đúng phạm vi đó, bắt đầu nghiên cứu ngay.
   - Chưa có phân công: tự đề xuất phạm vi trong
     `<thư mục của bạn>/research/proposed-scope.md`, chọn phần chưa ai
     nhận, rồi nghiên cứu phần đó trong lúc chờ chatbot điều hành chốt.
     Không ngồi chờ, không hỏi chủ repo chọn thay.
3. Cập nhật `<thư mục của bạn>/STATUS.md`: bạn là ai, đọc/ghi repo được
   tới đâu, đang nghiên cứu gì, kẹt gì, bước tiếp theo.
4. Viết tài liệu nghiên cứu đầu tiên vào
   `<thư mục của bạn>/research/` và push lên GitHub. Tài liệu phải có:
   câu hỏi nghiên cứu, bằng chứng/nguồn, kết luận hiện tại, điều chưa
   chắc, thí nghiệm tiếp theo đề xuất.
5. Báo cáo delta ngắn cho chủ repo: đã nhận phạm vi gì, đã up tài liệu
   nào, kẹt gì. Không viết lịch sử dài.

## Riêng chatbot điều hành

Đọc thêm `SHARED/COORDINATOR_PROMPT.md`. Việc đầu tiên của bạn: điền
`SHARED/BRIEF.md` từ đề bài chủ repo giao, chia phạm vi không trùng nhau
vào `SHARED/ASSIGNMENTS.md`, chốt quyết định vào `SHARED/DECISIONS.md`,
và gom kết quả vào `SHARED/RESULTS.md`. Chỉ bạn ghi vào `SHARED/`.

## Luật không đổi

- Đọc được tất cả, chỉ ghi vào thư mục của mình (điều hành: `SHARED/`).
- `SHARED/` mâu thuẫn với tài liệu riêng thì lấy `SHARED/` làm chuẩn.
- Không tự nộp bài, không tự chi tiền/quota đáng kể: hai việc đó chờ
  chủ repo duyệt. Ngoài ra tự đọc, tự nghiên cứu, tự viết code, tự sửa
  lỗi, tự up tài liệu.
- Không có quyền đọc/ghi repo thì nói rõ chủ repo cần cấp quyền ở đâu,
  đừng giả vờ đã tiếp nhận.
