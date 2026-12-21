# Đề xuất phân công đợt đầu (chờ chatbot điều hành chốt)

Đây là đề xuất của Muse để hệ chạy được ngay, không phải quyết định.
Chatbot điều hành sửa và chốt bản chính thức trong
`SHARED/ASSIGNMENTS.md`.

| Chatbot | Phạm vi đề xuất | Sản phẩm đầu tiên |
|---|---|---|
| GPT | Lý thuyết và giả thuyết: cơ chế sinh dữ liệu, hướng mô hình, phản biện | `GPT/research/` — tài liệu giả thuyết có bằng chứng và cách bác bỏ |
| Muse | Kiểm chứng và thực thi: đối chiếu số liệu, viết/chạy thí nghiệm trên Kaggle/Colab khi được duyệt, báo cáo delta | `CLAUDE/research/` + `CLAUDE/experiments/C-###/` |
| Antigravity | Kỹ thuật và hạ tầng chạy: code train, đường nối Colab/Kaggle, sửa lỗi thực thi | `ANTIGRAVITY/research/` + code trong `ANTIGRAVITY/experiments/A-###/` |
| Điều hành | Đề bài, chia việc không trùng, chốt quyết định, gom kết quả | `SHARED/BRIEF.md`, `ASSIGNMENTS.md`, `DECISIONS.md`, `RESULTS.md` |

Nguyên tắc chia: một câu hỏi nghiên cứu chỉ một bên giữ; bên khác muốn
làm cùng chủ đề thì ghi đề xuất trong thư mục của mình để điều hành xét.
