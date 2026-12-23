# Bảng tổng hợp kết quả

## 1. Thí nghiệm của repo này

| Mã | Chatbot | Thí nghiệm | Độ đo | Kết quả | Nơi chạy | Ghi chú |
|---|---|---|---|---|---|---|
| [C-001](../CLAUDE/experiments/C-001/result.json) | Muse | Kiểm chứng dữ liệu và luật | Audit | 699.689 train, 299.867 test, 27 biến, Yes 17,7918%, 0 ô thiếu, ID duy nhất và rời nhau | Kaggle CPU | [Số liệu](../CLAUDE/experiments/C-001/audit-output.json) · Không train |
| [P-001+Q0](../CLAUDE/experiments/P-001/result.json) | Muse | 5 fold phân tầng, seed 42 | ROC-AUC OOF | CatBoost token 0,835537 · LGBM nông 0,835932 · HGB 0,835112 · trung bình hạng **0,836372** | Kaggle T4 ×2 | Thiếu 0,000228 tới 0,8366. Cận dưới xấp xỉ do Muse báo 0,83544, chưa vượt 0,8355 |
| [A-001](../ANTIGRAVITY/experiments/A-001/result.json) | Antigravity | Kiểm thử song song qua CLI | ROC-AUC OOF | Toàn bộ train trên CPU, logistic 0,831049 → LGBM nhỏ 0,834445. TinyMLP chỉ trên mẫu 50.000 dòng đạt 0,826095 | Kaggle CPU + Colab T4 | Đạt kiểm thử, 0 phiên còn mở, 199,29 CU trước và sau theo độ chính xác hiển thị |

Q0 đo AUC ID/thứ tự 0,499416, tự tương quan trễ 1 là 0,001061 và tỷ số khoảng cách láng giềng 0,9956. Chưa thấy bất thường qua các phép đo này. Tăng 1→4 seed khoảng +0,000136 chỉ trên fold 0 của v2, thiếu một điểm trung gian.

Theo [mã P-001 v3](../CLAUDE/experiments/P-001/train.py), tên hgb_onehot chỉ HGB mã hóa thứ tự cho biến phân loại. CatBoost và LGBM dùng fold đánh giá để dừng sớm. Điểm trên là thăm dò. Cả ba báo cáo đều không nộp bài. GPT đối chiếu hồ sơ, chưa chạy lại.

Đối chiếu mã tại 2856e78 ngày 23/12. Hàm load_checkpoint của P-001 đọc cột dự đoán theo vị trí, không đối chiếu ID. Báo cáo v3 ghi đã train lại cả ba họ, chưa có bằng chứng ghép sai thực tế. HGB P-001 và LGBM A-001 lập danh mục phân loại từ train và test, không dùng nhãn test. C-002 và A-002 phải học danh mục trong train từng fold. Chưa có kết quả mới cho C-002, A-002 hay C-005 ở mốc này.

## 2. Lịch sử nghiên cứu S6E12 (07–21/12/2026)

Nguồn: `research_handover_s6e12.md`, `RESEARCH_LESSONS.md`, `V9_IMPLEMENTATION_PLAN.md` do chủ repo cung cấp. Số liệu chưa được tái lập độc lập.

| Phiên bản | Thời điểm | Kho mô hình | Hướng đã thực hiện | CV được báo cáo | Public LB tốt nhất |
|---|---|---:|---|---|---:|
| V0–V1 | 07–09/12 | 20→220 | EDA, Whole-Number Steps, Parzen Source-Match, nạp OOF công khai, tách 5F/10F | 0.83697→0.83772 | 0.83875 (tăng từ 0.83833, 0.83866) |
| V2 | 14/12 | 449 | Super-Bank, ExtraTrees-L2 meta, Direct-AUC | 0.83770–0.83784 | 0.83884 |
| V3 | 15/12 | 417 | Prune mạnh, trọng số strict non-negative và meta GBDT ba họ | 0.83763–0.83779 | 0.83882 |
| V4 | 16/12 | 514 | Symmetric L2, compact ExtraTrees meta + Direct-AUC | 0.83783–0.83789 | 0.83885 |
| V5 | 17/12 | 542 | Z-norm nội fold, phạt EIV, giới hạn leverage | 0.83771–0.83788 | 0.83883 |
| V6 | 19/12 | 570 | Traw_within, EIV de-attenuation, thêm OOF công khai | 0.83779–0.83789 | 0.83882 |
| V7 | 20/12 | 589 | Cô lập ba trụ T/N/G và Soft-PL 1M IntCat | 0.83777–0.83785 | 0.83888 |
| V8 | 20/12 | 596 | Soft-PL neural, Digit-PairTE sâu, chiếu phần dư trực giao | 0.83777–0.83782 | **0.83889** |
| V9 | 21/12 | 596 làm nền | Kế hoạch chẩn đoán P16, cross-seed, doubly-orthogonal; chưa có kết quả thực tế trong tài liệu | Chưa đo V9 | Chưa nộp được xác nhận |

CV giữa các cách chia, tập dữ liệu và tầng meta khác nhau không so trực tiếp; Public LB là kết quả báo cáo theo thời điểm, không phải kết quả private cuối cùng.

## 3. Các hướng đã nghiên cứu và bằng chứng

### 3.1. Cấu trúc ẩn của dữ liệu và mã hóa đặc trưng
- Whole-Number Steps: biến số thực có bước 0.1, tập trung tại giá trị nguyên (total_working_years 49,28%; years_at_company 23,56%; years_since_promotion 18,50%; last_review_score 16,92%; burnout_score 14,19%). Báo cáo ghi nhận log-odds thay đổi theo các mốc này.
- Digit-IntCat: 36 cột tách phần nguyên/thập phân, chữ số thu nhập và đếm giá trị nguyên theo hàng.
- HAL Target Encoding đa quy mô m=10,50,250, 24 PairTE bậc hai, được tính lồng theo fold trong các phiên bản đã sửa chống leakage.
- Parzen Source-Match: 43 đặc trưng mật độ/khoảng cách RBF/L1 đến khoảng 5.000 dòng nguồn, không dùng nhãn nguồn theo báo cáo. Kỹ thuật dùng xuyên suốt Phase 2A–2G.
- GenTF NLL Surprise (28), Bayes-LLR/Field-LLR (39): đặc trưng mật độ và tỷ số khả năng từng trường.
- Tăng từ Public LB 0.83833 lên 0.83875 trong giai đoạn đầu; không có ablation riêng đủ để quy toàn bộ mức tăng cho một kỹ thuật.

### 3.2. Các họ mô hình và huấn luyện độc lập
| Pha | Hướng | Kết quả chọn lọc được báo cáo |
|---|---|---|
| Phase 0 | Surgical FE, Exact-GAM, GA2M, Cat/LGB/XGB/HGB/MLP | ensemble riêng 0.836993 CV, 0.83833 LB |
| Phase 1 | Bayes-NLL Surprise-Gate GLM, residual LGB, Field-LLR Poly2-GLM | 10F 0.837158 OOF |
| Phase 2A–2B | HAL nested TE + Parzen + NLL, GLM/XGB/LGB/Cat | 10F Field-LLR+HAL+Parzen 0.837214 OOF |
| Phase 2C–2D | DCN-SwiGLU, residual MLP, TabM-PLR, XGB/Cat | TabM-PLR 10F 0.837171 OOF |
| Phase 2E–2F | IntCat và soft pseudo-label trên ~1 triệu dòng; teacher tách fold, trọng số 0.35–0.45 | XGB-d3 10F 0.837222 OOF; ablation trụ T chỉ +0.6e-6 |
| Phase 2G | Soft-PL RealMLP-DCN, FT-TokTF và cây Digit-PairTE | RealMLP-DCN 10F 0.837200; FT-TokTF 10F 0.837183; XGB-d4 10F 0.837235; ablation N +8.3e-6, T -0.7e-6 |

Kho V8: 596 mô hình gốc (520 mô hình 5F, 76 mô hình 10F), 51 nguồn và 49 mô hình tự huấn luyện. Trụ T 408 (GBDT, GLM/GAM, Parzen), N 106 (RealMLP, deep NN, HALNet, TabPFN), G 82 (causal GenTF/RNN/Mixer và hybrid generative). Không có kho OOF, prediction hoặc mã nguồn thực nghiệm kèm theo ba tài liệu để xác minh.

### 3.3. Ensemble, stacking và kiểm soát sai lệch
- V2–V4 thử nonlinear ExtraTrees meta, Direct-AUC, L2 đối xứng. Strict non-negative/prune mạnh ở V3 làm giảm LB; leverage 11.24x ở V4 làm CV tăng nhưng LB giảm (khoảng 0.83879).
- V5–V6: chuẩn hóa OOF nội-fold không nhãn, Traw_within giữ độ co phương sai test, phạt EIV. Khi gộp toàn bộ mô hình, GenTF nhận 45–57% trọng số hiệu dụng và kéo nhóm N xuống âm; CV 0.83788–0.83790 không chuyển thành LB cao.
- V7: tách T/N/G, L2 có giới hạn leverage và khóa ngân sách nhóm; Public LB đạt 0.83888.
- V8: chiếu phần dư meta ET/XGB trực giao lên span(1,T,N,G); giảm trôi trọng số G, thêm neural Soft-PL. Các portfolio V8 được báo cáo:

| File | Multi-CV | Public LB |
|---|---:|---:|
| 1_v8 — mỏ neo tuyến tính | 0.837769 | 0.83888 |
| 2_v8 — Ortho nhẹ ET/DCN | 0.837794 | 0.83888 |
| 3_v8 — dual-tree Ortho | 0.837800 | 0.83889 |
| 4_v8 — precision dual-tree Ortho | 0.837815 | 0.83889 |
| 5_v8 — rank-probit consensus | 0.837800 | 0.83889 |

### 3.4. Bài học thất bại và rủi ro
- Soft-PL phiên bản đầu từng bị loại vì teacher không tách fold chuẩn. Các phiên bản sau dùng teacher fold-strict, số vòng cố định.
- Embedding độ phân giải cao và khởi tạo lớn gây overfit fold-0; giới hạn embedding nhỏ và regularization giúp neural tốt hơn.
- GBDT đã có dấu hiệu bão hòa trong kho cũ: Phase 2F/2G đóng góp biên gần 0 hoặc âm. Điểm standalone cao chưa đủ nếu dự đoán gần trùng.
- Gộp trụ thiếu kiểm soát, leverage quá lớn và ép tỷ trọng thủ công quá sâu đều từng làm giảm hiệu quả ensemble.
- Raw X/dispersion/NLL hoặc feature-conditioned gate trực tiếp tại tầng meta từng kém hơn đối chứng.
- Chi phí GenTF phải tính cả scoring; đề xuất SwiGLU GenTF 16 hoán vị bị bỏ vì ước tính 60–100 phút scoring trên GPU cũ và nguy cơ giá trị biên thấp.
- CV meta có thể lạc quan nếu cùng fold được dùng dựng champions và đánh giá. Đổi seed là chẩn đoán, không thay thế outer-fold độc lập. Public chỉ khoảng 20% test và làm tròn 5 chữ số; 35+ lần nộp đã ảnh hưởng heuristic T/N/G. Không tuyên bố không có mọi dạng peeking hoặc coi +1e-5 LB là bằng chứng chắc chắn.
- V8 portfolio có tương quan Spearman rất cao (0.999944–0.999998); rủi ro thất bại đồng loạt trên private.

## 4. V9 — lý thuyết/kế hoạch đang phát triển, chưa có kết quả xác nhận

Benchmark thăm dò trên skf7, cùng mỏ neo 0.837780: V8_19 +33.2e-6 (0.837813), P16_51 +72.3e-6 (0.837851), FULL_65 +68.3e-6 (0.837848). Có nguy cơ same-fold optimism và tái phân bổ trọng số tuyến tính nội trụ, nên không xem đây là kết quả V9 hay chứng minh cải thiện private.

Bản V9_IMPLEMENTATION_PLAN.md ngày 21/12 thay thế bản dự thảo cũ: bỏ Phase 2H (ba cây standalone và SwiGLU GenTF), tập trung đối chứng Linear-P16, TNG-Ortho, Doubly-Orthogonal P16, V8_19 Tri-Family; cross-seed và kiểm toán 16 hệ hình; chọn C trên seed tách biệt; giữ đối chứng và phương án private hedge. Mục tiêu dự kiến 0.83890–0.83891, chưa đo hoặc submit được xác nhận. Không giao thực thi V9 từ repo này.

## 5. Tình trạng tổng hợp

V8 báo cáo 35+ lượt nộp, Public LB tốt nhất 0.83889; ngưỡng Top 5% ước tính lịch sử 0.83896–0.83903+, chênh khoảng 0.00007–0.00014+. Chưa xác minh leaderboard hiện thời, private LB hoặc tính tái lập. Toàn bộ mục 2–4 là dữ liệu tham khảo để tránh lặp hướng; mọi kết quả mới của repo phải ghi riêng tại mục 1 với mã thí nghiệm và bằng chứng tương ứng.
