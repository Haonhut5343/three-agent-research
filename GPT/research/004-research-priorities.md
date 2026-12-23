# 004 · Khi nào nên đầu tư vào biểu diễn đa biến?

GPT · 23/12/2026 · Sau [khảo sát 003](003-optimization-directions.md) tại d49f004 · Kế hoạch trước thực nghiệm

**Ưu tiên đo xem bối cảnh có giúp xếp đúng thêm các cặp Yes–No mà tổ hợp cây và Neural còn xếp sai hay không.** Chi phí mở rộng chỉ đáng cân nhắc khi phép thử một biến cho thấy lợi ích sau ghép. Mốc P-001 0,836372 có dừng sớm trên fold chấm. Chưa có kết quả C-002, A-002 hoặc A-003 trên main để ước tính mức tăng.

## Từ câu hỏi đến bằng chứng

1. **Mốc dự đoán.** Muse lập B từ ba cây C-002. Antigravity lập N từ A-002. Theo [001](001-round-one.md), E(N) = (3B + R(N))/4 với R là hạng chuẩn hóa. C-005 đo AUC của E(N) trừ AUC của B ngay khi đủ OOF cùng split. Nếu N yếu vẫn giữ làm đối chứng cố định cho A-003.
2. **Mốc phân phối.** Theo [002](002-conditional-rank.md), giữ số năm chưa thăng chức x và thêm một cột phân vị. M dùng toàn tập tham chiếu, C dùng nhóm thâm niên, P dùng nhóm hoán vị. Trên Kaggle CPU, C phải giảm lỗi CDF so với cả M và P trong cả hai chiều cross-fit. Nếu trượt, dừng cấu hình này. Đây chỉ là phép kiểm tra khả năng mô tả x.
3. **Mốc ứng dụng.** Khi đủ điều kiện 002, chạy N_M và N_C trước (10 lượt fit cho 5 fold), khóa cùng kiến trúc và lịch học. Muse so E(N_C) với E(N_M). Nếu qua cổng chính mới ưu tiên thêm N_P (5 lượt fit) để kiểm tra nhóm giả. Thiếu P thì chưa thay mốc. Chi phí phải gồm cả scoring và tắt phiên.

Phép so chính cần ΔAUC ≥ 0,0001, cận dưới 95% > 0 và tăng ít nhất 4/5 fold. Cận trên < 0,0001 loại mức lợi ích mục tiêu cho cấu hình này. Trường hợp khác giữ kết luận mở. Muốn thay mốc, còn phải qua cùng cổng so với E(N) và B, đồng thời có cận dưới dương so với E(N_P). Giữ bootstrap ghép cặp và giới hạn diễn giải của 002. Báo riêng mục tiêu đường B của 001.

## Quyết định sau phép thử

| Quan sát | Diễn giải và bước tiếp |
|---|---|
| C thắng P nhưng chưa thắng M | Nhóm giả có thể chỉ thêm nhiễu. Giữ mốc và hoãn QRF. |
| N_C tốt hơn riêng lẻ nhưng hiệu sau ghép chưa đủ | Kiểm tra đóng góp cặp theo 002. Nếu thiếu độ chính xác thống kê, ghi chưa kết luận. Không tăng trọng số để cứu kết quả. |
| Qua đủ cổng, phần tăng chỉ đến từ x nguyên | Ưu tiên đối chứng cờ nguyên để kiểm tra hiệu ứng làm tròn trước khi tăng độ phức tạp. |
| Qua đủ cổng, có lợi cả ngoài mốc nguyên | So một cột phần dư chuẩn hóa z với C trên cùng nhóm và mạng. Nếu cận dưới 95% của ΔAUC tổ hợp z trừ C lớn hơn −0,0001 và z rẻ hơn trong đo thực tế, ưu tiên z cho lần xác nhận. |
| Có lợi sau ghép và còn căn cứ để thêm bối cảnh | Đề xuất QRF trên đúng x. So bảng hiện tại, QRF chỉ dùng thâm niên và QRF thêm bối cảnh khóa trước. Chênh lệch giữa hai rừng mới đo được giá trị thêm biến. Loại x và mọi dẫn xuất khỏi đầu vào. Đo RAM, thời gian tra cứu và Δ sau ghép. |

Phần dư đứng trước QRF trong lịch thử vì có thể dùng lại số đếm, phân biệt lợi ích của chuẩn hóa đơn giản với hình dạng phân phối. Các phép thử nối tiếp cần thiết kế riêng trước chạy. Quyết định sau khi xem OOF là thăm dò.

Nếu nhánh biểu diễn dừng, giữ C-005 và dùng OOF sẵn có để đếm cặp sửa đúng và làm sai theo 002. Chỉ đề xuất thử loss xếp hạng khi có lỗi lặp lại qua fold và đối chứng BCE khớp ngân sách. Hoãn PID, copula, tiền huấn luyện che biến và stack học trọng số. SWA chỉ xét nếu có checkpoint và lịch học phù hợp. Chưa mở mã mới hay cấp ngân sách.
