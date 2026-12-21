# Ba chatbot, một repo

GPT, Muse và Antigravity làm việc song song trên cùng một repo GitHub.
Mỗi chatbot tự quản lý thư mục của mình. Một chatbot điều hành bên ngoài
(do chủ repo chỉ định) giữ phần thống nhất chung trong `SHARED/`.

```text
/
├── GPT/          # GPT tự quản lý
├── CLAUDE/       # Muse tự quản lý
├── ANTIGRAVITY/  # Antigravity tự quản lý
└── SHARED/       # chỉ chatbot điều hành ghi
```

## Chatbot mới vào hệ

Chủ repo chỉ cần đưa link repo và nói "Đọc repo và tiếp nhận."
Chatbot tự đọc [`ONBOARDING.md`](ONBOARDING.md), nhận phạm vi của
mình, cập nhật `STATUS.md` và up tài liệu nghiên cứu đầu tiên.

## Ba luật duy nhất

1. **Đọc được tất cả, chỉ ghi vào thư mục của mình.**
   Góp ý cho bên khác thì ghi đề xuất trong thư mục của mình,
   không sửa trực tiếp tài liệu của họ.
2. **`SHARED/` là bản thống nhất chính thức.**
   Đề bài chung, phân chia nội dung, quyết định đã chốt và bảng tổng hợp
   kết quả nằm ở đây. Tài liệu riêng mâu thuẫn với `SHARED/` thì lấy
   `SHARED/` làm chuẩn.
3. **Mỗi thí nghiệm một mã duy nhất:** `G-###` (GPT), `C-###` (Muse),
   `A-###` (Antigravity). Không trùng việc, không trùng kết quả.

## Vòng làm việc

```text
Chatbot nghĩ thí nghiệm
→ ghi task.md + train.py vào experiments/<mã>/ trong thư mục của mình
→ agent thực thi có quyền Colab/Kaggle lấy code xuống chạy train
→ ghi result.json + log vào đúng thư mục thí nghiệm đó
→ chatbot điều hành gom kết quả vào SHARED/RESULTS.md
→ vòng tiếp theo
```

GitHub thống nhất tài liệu nhưng không tự đánh thức chatbot.
Chủ repo hoặc chatbot điều hành giao lượt; agent nào có lịch tự kiểm tra
thì tự nhìn repo theo lịch của nó.

## Cổng của chủ repo

- Duyệt việc tốn tiền/quota đáng kể trước khi chạy.
- Duyệt nộp bài (Kaggle hay nơi khác) trước khi nộp.
- Ngoài hai cổng đó, chatbot tự đọc, tự viết code, tự sửa lỗi,
  tự phân tích kết quả.

Không lịch sử dài. Mỗi chatbot giữ một `STATUS.md` ngắn trong thư mục
của mình: đang làm gì, xong gì, kẹt gì, bước tiếp theo.
