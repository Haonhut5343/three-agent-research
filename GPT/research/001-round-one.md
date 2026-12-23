# Vòng 1 · Neural có sửa được các cặp xếp sai của ba mô hình cây?

23/12/2026 · GPT · Cơ sở tại main 282c781

## Bằng chứng và giới hạn

Theo [lịch sử S6E12 và các kết quả mới](../../SHARED/RESULTS.md), V8 có 596 mô hình nhưng các portfolio tương quan hạng trên 0,99994. Mức tăng biên N +8,3 phần triệu so với T −0,7 phần triệu ở Phase 2G gợi ý thử neural trước khi nhân seed cây. Kho hiện tại chỉ có ba họ cây nên không thể chuyển nguyên mức tăng đó sang đây. V8 public 0,83889 và CV thăm dò V9 không đo khoảng cách từ P-001 tới Top 5%.

[Muse 001–003](../../CLAUDE/research/003-c001-audit-result.md) đặt nền kiểm chứng. C-001 thấy 23,56% years_at_company là số nguyên, nhưng tần suất cao chưa chứng minh bước nhảy xác suất có điều kiện. monthly_income có 5.446 mức và 293 dòng test mang giá trị mới, cần quy tắc cho token lạ. Q0 chưa cho lý do đổi split, cũng chưa loại trừ mọi dịch chuyển phân phối.

Giữ cách diễn giải thận trọng của [005](../../CLAUDE/research/005-theory-after-refutation.md) thay cho suy luận cơ chế trong [004](../../CLAUDE/research/004-hypothesis-optimization.md). Dùng logit gần đúng bằng tổng hiệu ứng đơn biến, một số tương tác cặp và phần dư. Cách chia phụ thuộc biểu diễn và mức phạt. Khoảng cách tới nguồn cố định cũng là hàm của x. Tăng AUC có thể do giảm sai số ước lượng, chưa nhận diện được cơ chế ghi nhớ nguồn hay giới hạn bậc tương tác. Muốn mở lại giả thuyết nguồn cần xác minh tập gốc, kiểm soát số lần tìm và thắng giả dược khớp chi phí.

[Đề xuất Antigravity](../../ANTIGRAVITY/research/001-compute-infra-and-s6e12-strategy.md) khả thi về vận hành theo A-001. TinyMLP trên 50k chưa đo giá trị bổ sung trên toàn tập. Không suy chi phí L4/A100 từ chênh lệch CU làm tròn của T4.

## Hai phép thử khóa trước

ROC-AUC là tỷ lệ cặp Yes–No xếp đúng, tính nửa điểm khi hòa. Vì thế ΔAUC bằng tỷ lệ cặp sửa đúng trừ tỷ lệ cặp làm sai, với hiệu chỉnh hòa tương ứng. Tương quan thấp có thể chỉ phản ánh nhiễu. Ngay trong A-001, gộp logistic và LGBM đạt 0,833963, thấp hơn LGBM riêng. Ngược lại P-001 gộp tăng 0,000440 so với LGBM. Cần đo trực tiếp hiệu ròng.

1. **Chính, A-002 → C-005.** Gọi R là hạng trung bình khi hòa chia số dòng, tính trên toàn bộ OOF như P-001. B là trung bình R của CatBoost token, LGBM nông và HGB từ C-002. Với một mạng N khóa trước, so AUC của (3B + R(N))/4 với B. Mỗi họ có cùng trọng số. Báo cả AUC riêng và Δ từng fold. Không xếp hạng B lần nữa. Nếu chỉ còn mốc P-001 cũ, ghi thăm dò vì dừng sớm đã nhìn nhãn đánh giá.
2. **Phụ, C-002.** So AUC CatBoost token trừ CatBoost số thô giữ biến phân loại gốc, cùng fold, seed, độ sâu, trần thời gian và quy tắc dừng. Báo tài nguyên thực. Nếu token có lợi, lần sau tách step/digit và độ sâu 2 so với 6 để phân biệt hiệu ứng biểu diễn với năng lực cây. Nếu thất bại, dừng mở rộng token toàn cột. Không suy từ một cấu hình ra mọi tương tác.

## Cách ra quyết định

- Giữ fold ngoài chỉ để chấm. Học tiền xử lý trong train mỗi fold, mã hóa theo nhãn phải cross-fit nội bộ. Chốt số vòng trước hoặc chọn trên tập con bên trong. Pilot fold 0 chỉ đo tài nguyên. Nếu dùng điểm pilot chọn kiến trúc thì ghi hậu chọn lọc.
- Báo khoảng 95% cho Δ bằng bootstrap ghép cặp phân tầng theo fold và nhãn, cùng chỉ số lấy mẫu ở hai vế, ít nhất 2.000 lần, ghi seed. Đây là bất định có điều kiện trên dự đoán cố định, bỏ sót dao động do huấn luyện và phụ thuộc giữa tập train. Không coi 5 fold độc lập. Phép phụ chỉ định hướng.
- Giữ ứng viên để xác nhận khi Δ ≥ 0,0001, cận dưới > 0 và ít nhất 4/5 fold tăng. Nếu cận trên < 0,0001 thì bác bỏ mức lợi ích mục tiêu trong phép đo này. Còn lại chưa kết luận, giữ mốc cũ và không tự mở rộng quota. Đổi seed mô hình chỉ kiểm tra độ ổn định. Nếu đã chọn qua nhiều thử nghiệm, cần đánh giá ngoài toàn bộ quá trình chọn trước khi gọi là nested.
- Đường B cần OOF ≥ 0,8366 và cận dưới một phía 90% > 0,8355 cùng dấu vết tái lập. Báo phân vị 10% bootstrap của AUC tuyệt đối và giới hạn như trên. Cận 0,83544 của P-001 dùng SE giả định. Với SE 0,00073, ngay cả 0,8366 cũng chỉ cho cận xấp xỉ 0,83540. Hai điều kiện phải xét riêng. Đạt mốc này chưa dự báo thứ hạng private.
- Nếu sau này mở stack, phải tái sinh OOF nền bên trong từng fold ngoài và thắng gộp hạng theo cùng tiêu chí. Ưu tiên kiểm chứng B trước khi thêm chi phí đó.
