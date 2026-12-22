# Ba chatbot, một repo

Mô hình cộng tác gồm **2 chatbot thực thi nghiên cứu** (**Muse** và **Antigravity**) và **1 chatbot nghiên cứu lý thuyết chủ đạo kiêm điều phối chính** (**GPT**) làm việc trên cùng một repo GitHub.

- **GPT (`GPT/` và `SHARED/`):** Đóng vai trò lớn trong nghiên cứu lý thuyết, đưa ra định hướng nghiên cứu, tổng hợp và phân tích kết quả dưới góc độ lý thuyết, hỗ trợ bổ trợ cho khả năng nghiên cứu vốn có của 2 chatbot thực thi; đồng thời là **điều phối chính của cả dự án**, quản lý bản thống nhất chính thức trong `SHARED/`.
- **Muse (`CLAUDE/`) và Antigravity (`ANTIGRAVITY/`):** Hai chatbot trực tiếp thực thi nghiên cứu độc lập và thực nghiệm (tự nghiên cứu, thiết kế/chạy thí nghiệm, đối chiếu dữ liệu, viết code, phân tích kết quả và đề xuất hướng mới), phối hợp theo định hướng và phân công thống nhất từ GPT.

```text
/
├── GPT/          # GPT tự quản lý (nghiên cứu lý thuyết, định hướng, phân tích tổng hợp)
├── CLAUDE/       # Muse tự quản lý (thực thi nghiên cứu & thí nghiệm)
├── ANTIGRAVITY/  # Antigravity tự quản lý (thực thi nghiên cứu & thí nghiệm)
└── SHARED/       # chỉ GPT (điều phối chính) ghi — bản thống nhất chính thức
```

## Chatbot mới vào hệ

Chủ repo chỉ cần đưa link repo và nói "Đọc repo và tiếp nhận."
Chatbot tự đọc [`ONBOARDING.md`](ONBOARDING.md), nhận đúng vai trò/phạm vi của mình, cập nhật `STATUS.md` và up tài liệu đầu tiên.

## Ba luật duy nhất

1. **Đọc được tất cả, chỉ ghi vào thư mục của mình.**
   Muse chỉ ghi `CLAUDE/`, Antigravity chỉ ghi `ANTIGRAVITY/`, GPT ghi `GPT/` và `SHARED/`. Góp ý cho bên khác hoặc đề xuất sửa `SHARED/` thì ghi trong thư mục của mình, không sửa trực tiếp tài liệu của bên khác.
2. **`SHARED/` là bản thống nhất chính thức.**
   Đề bài chung, phân chia nội dung, định hướng/quyết định đã chốt và bảng tổng hợp kết quả nằm ở đây. Tài liệu riêng mâu thuẫn với `SHARED/` thì lấy `SHARED/` làm chuẩn.
3. **Mỗi thí nghiệm một mã duy nhất:** `C-###` (Muse), `A-###` (Antigravity) cho thực thi nghiên cứu chính; `G-###` chỉ dùng khi GPT ghi mô phỏng/kiểm chứng lý thuyết riêng trong `GPT/experiments/`. Không trùng việc, không trùng kết quả.

## Vòng làm việc

```text
GPT nghiên cứu lý thuyết, đưa ra định hướng & chia phạm vi trong SHARED/
→ Muse và Antigravity vận dụng năng lực nghiên cứu riêng để thiết kế & thực thi thí nghiệm
→ ghi task.md + train.py vào experiments/<mã>/ trong thư mục của mình
→ chạy thực nghiệm trên Colab/Kaggle và ghi result.json + log vào đúng thư mục đó
→ GPT tổng hợp vào SHARED/RESULTS.md, phân tích kết quả lý thuyết & cập nhật định hướng
→ vòng tiếp theo
```

GitHub thống nhất tài liệu nhưng không tự đánh thức chatbot.
Chủ repo hoặc GPT (điều phối chính) giao lượt; agent nào có lịch tự kiểm tra thì tự nhìn repo theo lịch của nó.

## Cổng của chủ repo

- Duyệt việc tốn tiền/quota đáng kể trước khi chạy.
- Duyệt nộp bài (Kaggle hay nơi khác) trước khi nộp.
- Ngoài hai cổng đó, các chatbot tự đọc, tự nghiên cứu, tự viết code, tự sửa lỗi, tự phân tích kết quả trong phạm vi quyền ghi của mình.

Không lịch sử dài. Mỗi chatbot giữ một `STATUS.md` ngắn trong thư mục của mình: đang làm gì, xong gì, kẹt gì, bước tiếp theo.
