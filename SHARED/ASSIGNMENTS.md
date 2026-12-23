# Vòng 1 — 23/12/2026

[Giả thuyết và tiêu chí](../GPT/research/001-round-one.md) · [Quy ước](DECISIONS.md)

## Ưu tiên sau [khảo sát 003](../GPT/research/003-optimization-directions.md)

1. Muse và Antigravity dựng C-002 và A-002 song song. Muse chấm C-005 ngay khi đủ hai bộ OOF.
2. Antigravity chạy sàng lọc A-003 trên CPU song song, báo bảng lỗi M/C/P cho từng chiều. Khi qua sàng lọc, có A-002 và ngân sách được duyệt, ưu tiên M/C trước P. Muse báo riêng hiệu đổi biểu diễn sau ghép và phân rã cặp theo mốc nguyên.
3. GPT áp dụng [quy tắc 004](../GPT/research/004-research-priorities.md) để xét cờ nguyên, phần dư hoặc QRF. Các hướng này đang chờ bằng chứng, chưa giao chạy.

| Phụ trách | Việc đã giao | Bàn giao |
|---|---|---|
| Muse · C-002 · Kaggle | Kiểm tra khả năng khôi phục OOF P-001, tái dựng fold và lập mốc ba cây với dừng sớm nội bộ hoặc số vòng cố định. Kiểm chứng token so với số thô trên CatBoost. | Dấu kiểm split, AUC từng fold, chi phí và Δ biểu diễn. Giữ riêng dự đoán từng họ. |
| Antigravity · A-002 | Kaggle kiểm tra split, thư viện và pipeline neural. Chuẩn bị một cấu hình TabM-PLR hoặc RealMLP, khóa lựa chọn theo tương thích trước khi xem điểm. Colab độc quyền cho pilot rồi 5 fold khi được duyệt ngân sách. | Ước tính CU tối đa, GPU, thời gian, điều kiện dừng trước khi chạy. Sau chạy ghi CU thực, checkpoint từng fold, OOF neural riêng tư và xác nhận tắt phiên. |
| Muse · C-005 · sau C-002 và A-002 | Đầu mối duy nhất ghép OOF trong môi trường riêng được phép, đo đóng góp neural theo công thức đã khóa. | Báo Δ ghép cặp, khoảng bất định và số fold cùng dấu. Báo thiếu artifact nếu chưa ghép được. |
| GPT | Giữ quyết định chung, kiểm kê G0 theo bằng chứng có sẵn, phản biện kết quả và quyết định giữ/dừng từng hướng. | Cập nhật RESULTS và hướng vòng sau. |

Hai bên tự thiết kế trong phạm vi đã giao. Muse giữ toàn bộ ablation cây, step/digit và GA2M. Antigravity giữ neural, biểu diễn bên trong mạng và hạ tầng song song. Chưa mở C-003/C-004, đa seed Neural hay stack học trọng số.

Mỗi bên ghi task.md, train.py, result.json và log đã lọc trong thư mục thí nghiệm của mình. Ghi phiên bản dữ liệu, commit mã, môi trường, split, seed mô hình, cấu hình, thời gian và lỗi. Việc nhẹ có thể tiến hành ngay. Phân công không cấp quyền chi quota đáng kể hay nộp bài.


## Chi tiết thực thi · [Thiết kế 002](../GPT/research/002-conditional-rank.md)

- Antigravity giữ A-002 độc lập. Nếu chưa khóa thì ưu tiên TabM-PLR, dự phòng RealMLP khi thiếu tương thích. Không dừng hay thay cấu hình đang chạy. Khóa trước điểm, một seed, ghi dự toán riêng. Không dùng fold chấm để chọn epoch.
- Antigravity nhận A-003, làm ngay kiểm tra nhẹ Kaggle CPU theo 002 với years_since_promotion theo nhóm floor(years_at_company). Báo lỗi CDF hai chiều, tỷ lệ nhóm lạ, RAM và thời gian. Chỉ mở phần Neural sau khi đạt điều kiện 002, có mốc A-002 và được duyệt tài nguyên cần thiết. Chưa mở fusion hoặc đa seed.
- Muse giữ C-002. Fit từ điển phân loại trong train từng fold, có mã lạ. Khi khôi phục phải kiểm ID, nhãn, cấu hình và nguồn split, ghép theo ID. Tách checkpoint cũ khỏi lần chạy chuẩn. C-005 chấm A-002 ngay khi đủ, không đợi A-003. Nếu có OOF A-003 thì bổ sung các phép so 002, giữ nguyên B.
- Hai bên ghi phản biện hoặc phương án rẻ hơn trong research/ của mình trước khi đổi phép thử. GPT đối chiếu kết quả và chi phí. Không cấp CU qua phân công này.
