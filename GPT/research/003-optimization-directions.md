# 003 · Các hướng tối ưu khả thi cho S6E12

GPT · 23/12/2026 · Đối chiếu main tại 906e18d · Khảo sát và đề xuất, chưa có kết quả thực nghiệm mới

**Ưu tiên hoàn thành mốc cây C-002 và Neural A-002 để Muse đo đóng góp qua C-005.** Song song, Antigravity có thể sàng lọc A-003 bằng CPU. Nếu phân vị theo nhóm có ích, câu hỏi tiếp theo là liệu ước lượng theo nhiều biến có cải thiện thứ hạng đủ để bù chi phí. Chưa cần triển khai đồng loạt 40 phương pháp.

[Phân công chính thức](../../SHARED/ASSIGNMENTS.md) · [Quy ước](../../SHARED/DECISIONS.md) · [Lịch sử V0–V9](../../SHARED/RESULTS.md) · [Tiêu chí vòng 1](001-round-one.md) · [Thiết kế A-003](002-conditional-rank.md)

## 1. Bằng chứng dùng để xếp ưu tiên

- P-001 đạt ROC-AUC OOF 0,836372. CatBoost và LightGBM đã dùng fold chấm để dừng sớm. Mốc này chỉ dùng thăm dò. A-001 xác nhận hạ tầng, TinyMLP trên 50.000 dòng chưa thể ghép vào portfolio toàn tập.
- V8 báo cáo Public LB 0,83889 với kho tích lũy 596 thành phần. Chưa xác nhận khả năng khôi phục mã và dự đoán. Không lấy hiệu giữa Public LB và OOF để ước tính lợi ích cần đạt. V9 chưa có kết quả xác nhận.
- V0–V8 từng dùng Step/Digit, NLL, Field-LLR, TabM-PLR, RealMLP, Direct-AUC và phần dư trực giao. Chỉ mở lại khi có đối chứng mới hoặc cần dựng mốc độc lập. Thiếu mô tả trong hồ sơ chưa chứng minh phương pháp chưa từng được thử.
- Các bài báo cuối tài liệu cung cấp căn cứ cho một số phương pháp. Lựa chọn biến, thứ tự ưu tiên, đối chứng và chi phí tương đối dưới đây là nhận định của GPT cho S6E12. Chưa đo mức tăng hay CU trên dữ liệu này.

## 2. Mười hướng đáng khảo sát và quyết định tiếp theo

Thứ tự phản ánh giá trị nghiên cứu dự kiến. Thứ tự chạy phải theo điều kiện đầu vào. Chi phí tính tương đối với một lần huấn luyện Neural đủ 5 fold, chưa tính giá từng GPU.

| Ưu tiên | Hướng và câu hỏi | Đối chứng, dấu hiệu để dừng | Chi phí |
|---:|---|---|---|
| 1 | Conditional CDF · Cùng số năm chưa thăng chức có ý nghĩa khác theo thâm niên? | Theo 002, so với phân vị biên và nhóm giả. Dừng trước GPU nếu lỗi CDF không giảm theo quy tắc đã khóa. | Thấp cho bước CPU |
| 2 | Quantile Regression Forests (QRF) · Thêm bối cảnh có giúp hơn bảng đếm? | Giữ cùng biến đích, so QRF chỉ dùng thâm niên với QRF đa biến và bảng 002. Dừng mở rộng nếu không cải thiện sau ghép. | Trung bình–cao |
| 3 | Phần dư có điều kiện · Độ lệch so với kỳ vọng có đủ thay phân vị? | Cùng nhóm và cách chia mẫu, so một cột phần dư với một cột phân vị. Nếu tương đương trong ngưỡng hữu dụng, giữ cách rẻ hơn. | Thấp với bảng đếm |
| 4 | Dự đoán biến bị che · Học bối cảnh chung có hơn bảng ước lượng riêng? | Cùng mạng có và không tiền huấn luyện, thêm đối chứng cùng tổng thời gian. Hoãn nếu không đủ ngân sách cho cả hai. | Cao |
| 5 | Tối ưu AUC kết hợp · Thứ tự huấn luyện có sửa thêm cặp sai? | So với BCE cùng ngân sách. Tách thử nghiệm fine-tune hai giai đoạn khỏi thuật toán compositional của bài báo. | Trung bình |
| 6 | Phân rã thông tin (PID) · Cặp nào có giá trị khi học chung? | Chỉ khảo sát ít cặp khóa trước. So mô hình cộng với mô hình thêm tương tác trên dữ liệu giữ riêng. Dừng nếu kết quả phụ thuộc mạnh cách chia bin. | Trung bình–cao |
| 7 | Copula · Cấu trúc phụ thuộc có giúp ngoài biến đổi hạng? | So với hạng biên đơn thuần. Dừng nếu phần phụ thuộc không tăng giá trị ngoài mẫu. | Thấp–trung bình cho ít cặp |
| 8 | SWA · Trung bình trọng số có giảm dao động? | So với checkpoint cuối cùng lịch học và trung bình dự đoán cùng checkpoint. Dừng nếu không có lợi sau ghép. | Thấp nếu đã lưu checkpoint phù hợp |
| 9 | Trọng số bền vững · Phạt dao động có giảm rủi ro? | So gộp hạng cố định và trọng số co về đều. Hoãn nếu không tạo được OOF lồng. | Thấp khi có sẵn OOF lồng, cao nếu phải tạo lại |
| 10 | Sửa phần dư theo cặp · Lỗi xếp hạng có lặp lại giữa các mẫu? | Chẩn đoán trước bằng OOF. Nếu học bộ sửa, so với cặp ngẫu nhiên cùng số bước, dùng lỗi từ OOF nội bộ. | Thấp cho chẩn đoán, cao khi huấn luyện |

## 3. Bốn phép thử cần phân biệt rõ

### A. So sánh các tọa độ trên cùng một biến

Đặt x = years_since_promotion và c = floor(years_at_company). Giữ x gốc. Tính u = P(X < x | c) + 0,5 P(X = x | c). Với nhóm có nhiều điểm hòa, u không nhất thiết phân bố đều. Một đặc trưng xác định từ X và tập tham chiếu cố định có thể giúp mạng hữu hạn học dễ hơn nhưng không tạo thông tin nhãn mới khi đã biết X và tập tham chiếu.

Sau 002, có thể thay u bằng z = (x − μ_c) / max(σ_c, ε). Khóa ε và cách co nhóm hiếm trong train trước khi chấm. Không thêm đồng thời z và u ở lần so đầu. Với họ phân phối liên tục cùng hình dạng, u có thể chỉ là hàm đơn điệu của z.

QRF [1] cho phép ước lượng phân phối theo nhiều biến. Loại x và tất cả dẫn xuất của x khỏi đầu vào rừng, kể cả token và chữ số. Tính hai xác suất ở trên từ trọng số quan sát trong lá. Thử một biến đích, giới hạn kích thước rừng và đo cả RAM lẫn thời gian tra cứu. Không dựng ma trận trọng số đầy đủ giữa mọi cặp dòng. Giữ cross-fit trong từng outer train. Lỗi CDF giảm chỉ cho thấy dự đoán X tốt hơn, chưa đủ để kết luận AUC tăng.

### B. Phân biệt lợi ích biểu diễn và tối ưu mục tiêu

TabM [3] và RealMLP [4] là lựa chọn dựng mốc. Giữ nguyên mạng đã khóa khi thay đặc trưng. Nếu kiểm tra học tự giám sát [5–6], loại nhãn, ID và tất cả bản sao của biến bị che. Che từng biến để giữ đúng tập điều kiện. So thêm với huấn luyện có giám sát cùng thời gian để tránh quy lợi ích của nhiều bước hơn cho biểu diễn.

Với tối ưu thứ hạng, thử BCE rồi fine-tune bằng trung bình log(1 + exp(−(s_dương − s_âm))) trên cặp lấy mẫu. Đây là đối chứng đơn giản cho hướng [7]. Dùng cùng checkpoint xuất phát, cùng số bước và seed. Luôn báo AUC toàn tập. Chỉ lấy cặp khó có thể làm lệch mục tiêu về một vùng điểm. Không dùng nhãn outer validation để chọn cặp.

### C. Tìm tương tác có giá trị

PID là giả thuyết thăm dò. Khóa định nghĩa hiệp đồng, quy tắc rời rạc hóa và số cặp trước khi xem điểm. Kiểm tra độ ổn định bằng hoán vị trong train và điều chỉnh cho nhiều phép thử. Với copula, chỉ đổi từng cột sang hạng là phép biến đổi biên. Muốn kiểm tra phụ thuộc phải thêm đại lượng chung của cặp, chẳng hạn CDF thực nghiệm hai chiều trừ tích hai CDF biên. Dữ liệu rời rạc có nhiều điểm hòa nên cần ghi cách xử lý. Mọi bước chọn cặp phải nằm trong vòng huấn luyện.

### D. Giữ ensemble ổn định

Ví dụ mục tiêu thăm dò cho trọng số w trên các lần chia nội bộ k, với w₀ là trọng số đều

    mean_k AUC_k(w) − λ sd_k AUC_k(w) − γ ||w − w₀||²

So với λ = 0 và gộp hạng đều. Độ lệch chuẩn giữa fold còn phản ánh độ khó từng fold. Báo thêm độ phân tán của Δ so với mốc trên cùng fold. AUC thực nghiệm dạng bậc thang, không mặc định bài toán lồi. Khóa phạm vi tìm kiếm nhỏ, chỉ chọn λ và γ bên trong vòng lồng. Chưa mở stack ở C-005 hiện tại.

## 4. Danh mục đủ 40 phương pháp

Mã số giữ theo khảo sát để tra cứu, độc lập với thứ tự ưu tiên ở mục 2. Một số kỹ thuật là thành phần của cùng thí nghiệm.

| Nhóm | Phương pháp | Cách dùng trong dự án |
|---|---|---|
| Biểu diễn | 01 Conditional CDF · 02 Quantile Regression Forests · 03 Copula Transformation · 04 Piecewise Linear Encoding · 05 Periodic Embedding · 06 Quantile Transformation · 07 Conditional Residual | Giữ biến gốc, thay từng tọa độ, dùng 06 làm đối chứng cho 01. [1–2] |
| Thông tin | 08 Mutual Information · 09 Conditional Mutual Information · 10 Minimum Redundancy Maximum Relevance · 11 Information Bottleneck · 12 Partial Information Decomposition · 13 Interaction Information | Sàng lọc trong train, xác nhận bằng ΔAUC. Không đồng nhất interaction information với hiệp đồng thuần. |
| Xếp hạng | 14 Pairwise Logistic Loss · 15 Pairwise Hinge Loss · 16 Deep AUC Maximization · 17 Compositional AUC Training · 18 Hard Pair Mining · 19 Rank-based Residual Learning | Chọn một phép so với BCE, tránh quét nhiều loss trên cùng OOF. [7] |
| Neural | 20 TabM · 21 RealMLP · 22 Neural Additive Models · 23 Deep & Cross Network · 24 Mixture of Experts · 25 Multi-task Learning | Ưu tiên 20 hoặc 21. Chỉ dùng 22–25 khi có câu hỏi riêng về tương tác, phân nhóm hoặc nhiệm vụ phụ. [3–4, 8] |
| Tự giám sát | 26 Masked Feature Prediction · 27 Contrastive Learning · 28 Denoising Autoencoder · 29 Binning-based Self-supervision | Kiểm tra 26 kết hợp 29 trên một biến trước. Tránh làm mất mốc nguyên khi thêm nhiễu. [5–6] |
| Huấn luyện | 30 Stochastic Weight Averaging · 31 Exponential Moving Average · 32 Sharpness-Aware Minimization · 33 Cosine Annealing · 34 Snapshot Ensemble | Ghi lịch học và thời gian. 30–31 trung bình tham số, 34 trung bình dự đoán. [9] |
| Ensemble | 35 Greedy Ensemble Selection · 36 Diversity-aware Ensemble · 37 Orthogonal Residual Ensemble · 38 Robust Weight Optimization | Tương quan thấp chưa đủ. 37 đã có ở V8, chỉ xem lại khi có đối chứng mới. [10] |
| Ngân sách | 39 Hyperband / Successive Halving · 40 Mesh Adaptive Direct Search | Chỉ loại sớm nếu thứ hạng chạy ngắn dự báo được kết quả chạy đủ. Hoãn tìm kiếm rộng. [11–12] |

## 5. Quy tắc nghiệm thu và tài nguyên

1. Theo DECISIONS, giữ thứ tự train.csv, Yes=1, sklearn 1.6.1, StratifiedKFold 5 fold shuffle seed 42. Đối chiếu đủ 699.689 ID, fold, nhãn và SHA-256 trước ghép. Dừng sớm và chọn biến trong train. Học trọng số cần tái tạo OOF nền bên trong từng fold ngoài [13].
2. Giữ B là trung bình hạng chuẩn hóa ba cây C-002, R là hạng trung bình khi hòa chia số dòng. Với E(N) = (3B + R(N))/4, báo riêng AUC mạng, Δ của E(N) so với B và Δ khi thay N bằng biến thể. A-003 theo đúng các đối chứng bổ sung của 002.
3. Theo 001, giữ ứng viên để xác nhận khi Δ ≥ 0,0001, cận dưới 95% > 0 và ít nhất 4/5 fold tăng. Nếu cận trên < 0,0001 thì bác bỏ mức lợi ích mục tiêu của cấu hình. Còn lại chưa kết luận. Bootstrap ghép cặp phân tầng fold × nhãn ít nhất 2.000 lần trên điểm cố định chưa bao quát biến động do huấn luyện và chọn lọc. Không chọn phương pháp tốt nhất trong 40 hướng rồi gọi đó là xác nhận độc lập.
4. Mốc đường B cần đồng thời OOF ≥ 0,8366 và cận dưới một phía 90% > 0,8355. Không suy thứ hạng private từ mốc này.
5. Muse giữ C-002 và C-005. Antigravity giữ A-002 và A-003, độc quyền Colab. GPT đánh giá bằng chứng trước khi mở hướng mới. Ước tính cả fit, scoring, lưu và tắt phiên. Báo cáo này không cấp CU, không mở mã thí nghiệm mới và không duyệt nộp bài.

## 6. Bài báo tham khảo

1. [Quantile Regression Forests](https://www.jmlr.org/papers/v7/meinshausen06a.html) · Ước lượng phân phối có điều kiện.
2. [On Embeddings for Numerical Features in Tabular Deep Learning](https://proceedings.neurips.cc/paper_files/paper/2022/hash/9e9f0ffc3d836836ca96cbf8fe14b105-Abstract-Conference.html) · Mã hóa tuyến tính từng đoạn và tuần hoàn.
3. [TabM](https://arxiv.org/abs/2410.24210) · Ensemble chia sẻ tham số.
4. [Better by Default](https://arxiv.org/abs/2407.04491) · RealMLP và cấu hình mặc định.
5. [TabularBERT](https://proceedings.mlr.press/v306/park26a.html) · Chia bin và tiền huấn luyện che biến.
6. [SCARF](https://openreview.net/forum?id=CuV_qYkmKb3) · Học tương phản trên dữ liệu bảng.
7. [Compositional Training for End-to-End Deep AUC Maximization](https://openreview.net/forum?id=gPvB4pdu_Z) · Tối ưu kết hợp cho AUC.
8. [Improving Neural Additive Models with Bayesian Principles](https://proceedings.mlr.press/v235/bouchiat24a.html) · Mô hình cộng tính và tương tác.
9. [Averaging Weights Leads to Wider Optima and Better Generalization](https://arxiv.org/abs/1803.05407) · SWA.
10. [Winning the Orange Challenge with Ensemble Selection](https://proceedings.mlr.press/v7/niculescu09/niculescu09.pdf) · Chọn tổ hợp theo AUC.
11. [Hyperband](https://www.jmlr.org/papers/volume18/16-558/16-558.pdf) · Phân bổ tài nguyên tìm kiếm.
12. [HyperNOMAD](https://optimization-online.org/2019/07/7272/) · Tìm kiếm trực tiếp thích nghi.
13. [On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation](https://www.jmlr.org/papers/v11/cawley10a.html) · Rủi ro chọn mô hình theo điểm kiểm chứng.
