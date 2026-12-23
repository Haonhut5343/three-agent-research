# Vòng 1 — 23/12/2026

[Giả thuyết và tiêu chí](../GPT/research/001-round-one.md) · [Quy ước](DECISIONS.md)

| Phụ trách | Việc đã giao | Bàn giao |
|---|---|---|
| Muse · C-002 · Kaggle | Kiểm tra khả năng khôi phục OOF P-001, tái dựng fold và lập mốc ba cây với dừng sớm nội bộ hoặc số vòng cố định. Kiểm chứng token so với số thô trên CatBoost. | Dấu kiểm split, AUC từng fold, chi phí và Δ biểu diễn. Giữ riêng dự đoán từng họ. |
| Antigravity · A-002 | Kaggle kiểm tra split, thư viện và pipeline neural. Chuẩn bị một cấu hình TabM-PLR hoặc RealMLP, khóa lựa chọn theo tương thích trước khi xem điểm. Colab độc quyền cho pilot rồi 5 fold khi được duyệt ngân sách. | Ước tính CU tối đa, GPU, thời gian, điều kiện dừng trước khi chạy. Sau chạy ghi CU thực, checkpoint từng fold, OOF neural riêng tư và xác nhận tắt phiên. |
| Muse · C-005 · sau C-002 và A-002 | Đầu mối duy nhất ghép OOF trong môi trường riêng được phép, đo đóng góp neural theo công thức đã khóa. | Báo Δ ghép cặp, khoảng bất định và số fold cùng dấu. Báo thiếu artifact nếu chưa ghép được. |
| GPT | Giữ quyết định chung, kiểm kê G0 theo bằng chứng có sẵn, phản biện kết quả và quyết định giữ/dừng từng hướng. | Cập nhật RESULTS và hướng vòng sau. |

Hai bên tự thiết kế trong phạm vi đã giao. Muse giữ toàn bộ ablation cây, step/digit và GA2M. Antigravity giữ neural, biểu diễn bên trong mạng và hạ tầng song song. Chưa mở C-003/C-004, A-003 đa seed hay stack học trọng số.

Mỗi bên ghi task.md, train.py, result.json và log đã lọc trong thư mục thí nghiệm của mình. Ghi phiên bản dữ liệu, commit mã, môi trường, split, seed mô hình, cấu hình, thời gian và lỗi. Việc nhẹ có thể tiến hành ngay. Phân công không cấp quyền chi quota đáng kể hay nộp bài.
