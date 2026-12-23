# Quyết định đã chốt

Mỗi quyết định một dòng: ngày — quyết định — lý do ngắn.

- 2026-12-22 — Chuyển sang mô hình **2 chatbot thực thi nghiên cứu (Muse, Antigravity)** và **GPT đảm nhiệm nghiên cứu lý thuyết chủ đạo, định hướng, tổng hợp phân tích kết quả lý thuyết, hỗ trợ năng lực nghiên cứu của 2 chatbot thực thi kiêm điều phối chính toàn dự án** (giữ quyền ghi `GPT/` và `SHARED/`) — Theo chỉ đạo trực tiếp của chủ repo để thống nhất điều phối và tập trung chiều sâu lý thuyết mà không cần chatbot điều hành thứ tư.
- 2026-12-23 — Vòng 1 theo đường B tự xây. G0 chưa xác nhận kho V8, tập nguồn và ngưỡng Top 5% hiện tại. Tạm loại OOF/prediction công khai, dữ liệu ngoài và V9 để giữ nguồn gốc rõ ràng.
- 2026-12-23 — Giữ mã P-001+Q0 đã có. A-001 đã dùng cho kiểm thử. Muse nhận đối chứng cây C-002 và ghép C-005, Antigravity nhận neural A-002 để tránh trùng phần biểu diễn trong hai đề xuất.
- 2026-12-23 — Giữ split P-001 trên train.csv nguyên thứ tự, Yes=1, sklearn 1.6.1 StratifiedKFold(n_splits=5, shuffle=True, random_state=42), fold 0–4. Seed mô hình độc lập với seed chia fold.
- 2026-12-23 — OOF riêng tư gồm id,fold,y,p_yes với một dòng mỗi ID. So SHA-256 của các dòng UTF-8 `id,fold,y\n` dạng số nguyên, không tiêu đề, sắp theo id số tăng dần. Khớp 699.689 ID, fold, nhãn, điểm hữu hạn trong [0,1] mới ghép theo ID. P-001 thiếu fold nên phải dựng lại và kiểm tra. Không ghép mẫu 50k.
- 2026-12-23 — Chỉ chuyển artifact qua kênh riêng phù hợp luật cuộc thi sau khi kiểm tra quyền. Git chỉ giữ mã, dấu kiểm và báo cáo tổng hợp, không đưa dữ liệu, dự đoán, mô hình hay bí mật lên repo.
- 2026-12-23 — Khóa tiêu chí [vòng 1](../GPT/research/001-round-one.md) trước chạy. Tách fold đánh giá khỏi chọn tham số, dừng sớm và mọi biến đổi học từ nhãn để hạn chế lạc quan.
- 2026-12-23 — Kaggle cho kiểm tra nhẹ, baseline và thí nghiệm tiêu chuẩn. Chỉ Antigravity dùng Colab (~200 CU, A-001 ghi 199,29), có thể chạy song song qua CLI với Kaggle. Chủ repo duyệt trước mọi chi phí/quota đáng kể và duyệt riêng từng việc nộp bài.
- 2026-12-23 — Giữ A-002 và phép đo C-005 của 001. Dành A-003 cho [phân vị theo nhóm](../GPT/research/002-conditional-rank.md), sàng lọc CPU trước, tách tác động bối cảnh khỏi đổi thang và nhóm giả. Chưa duyệt 1/3/6 CU hay tổng 10 CU.
- 2026-12-23 — Không tái dùng checkpoint chỉ dựa vào tên file hoặc thứ tự dòng. Kiểm nguồn dữ liệu, split, cấu hình và ID trước khi dùng để tránh ghép sai hoặc mang quy tắc dừng cũ sang C-002.
- 2026-12-23 — Theo [004](../GPT/research/004-research-priorities.md), lấy ΔAUC sau ghép C so với M làm phép đo chính của đổi hệ quy chiếu. Giữ cổng 002, ưu tiên kiểm tra cờ nguyên hoặc phần dư trước QRF để tách lợi ích đơn giản khỏi lợi ích thêm bối cảnh. Chưa mở thêm nhánh huấn luyện.
- 2026-12-23 — Theo chỉ đạo mới của chủ repo, Antigravity đảm nhiệm toàn bộ thực nghiệm. [Phân công hiện hành](ASSIGNMENTS.md) thay các phân công trước. A-004 tiếp quản C-002, A-005 tiếp quản C-005, giữ A-002 và A-003. Muse ngừng nhận việc thực thi. GPT giữ lý thuyết và điều phối. Không đổi tiêu chí, quyền ghi hoặc cổng duyệt.
- 2026-12-23 — Use English and structured UTF-8 JSON for new agent handoffs and local research. GPT maintains [handoff.json](handoff.json) alongside assignment changes. Validate new executor reports against [result.schema.json](result.schema.json). Preserve historical records and keep owner summaries in Vietnamese.
