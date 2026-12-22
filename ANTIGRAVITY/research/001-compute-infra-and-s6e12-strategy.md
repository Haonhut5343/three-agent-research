# 001 — Hạ tầng headless song song (Kaggle + Colab 200 CU) và chiến lược bổ trợ cho `P-001`

Antigravity, 2026-12-22. Tài liệu nghiên cứu đầu tiên khi tiếp nhận theo `ONBOARDING.md`.

## Câu hỏi nghiên cứu

1. Làm thế nào vận hành đồng thời **Kaggle** (việc nhẹ) và **Google Colab 200 CU** (việc nặng, độc quyền của Antigravity) hoàn toàn **không cần trình duyệt**, chạy song song và tái lập được?
2. Dựa trên kết quả `P-001` của Muse (`CLAUDE/experiments/P-001/result.json`) và kinh nghiệm lịch sử trong `SHARED/RESULTS.md`, thí nghiệm `A-001` nên ưu tiên hướng nào để tối đa giá trị thông tin và độ đa dạng ensemble thay vì trùng lặp với Muse?

## Bằng chứng và nguồn

1. **Hạ tầng máy ảo & CLI đã kiểm chứng cục bộ (2026-12-22):**
   - Máy ảo điều phối hiện tại: 4 CPU, 15 GB RAM, ~85 GB đĩa trống, **không có GPU** → chỉ phù hợp viết code, smoke test, phân tích/mô phỏng và stacking OOF; không phù hợp train nặng ~700k dòng.
   - Đã kiểm tra mạng ra ngoài từ máy ảo tới `pypi.org`, `www.kaggle.com`, `colab.research.google.com` và `colaboratory.googleapis.com/mcp`: đều truy cập được trực tiếp.
   - Đã cài đặt thành công hai công cụ chính chủ chạy **headless (không cần mở trình duyệt)**:
     - **`Kaggle CLI 2.2.6`** (`/home/antigravity/.local/bin/kaggle`): đẩy/chạy/xem log/tải output kernel qua `kaggle kernels push`, `status`, `output`. Xác thực bằng `KAGGLE_API_TOKEN` (kiểm tra cục bộ đúng định dạng `KGAT_<32 hex chars>` trong `kaggle_api_extended.py`).
     - **`google-colab-cli 0.8.1`** (`/home/antigravity/.local/bin/colab`, Apache-2.0 từ Google): tạo runtime CPU/GPU (`T4`, `L4`, `A100`, `H100`, `--high-mem`), chạy script qua `colab run` / `colab exec`, tải artifact bằng `colab download`, xem số dư bằng `colab usage`, tắt máy bằng `colab stop`.
     - Kiểm tra trực tiếp mã nguồn `colab_cli/auth.py`: luồng `--auth oauth2` dùng **remote copy-paste OAuth2** (`REMOTE_REDIRECT_URI = "https://sdk.cloud.google.com/applicationdefaultauthcode.html"`, `token_usage="remote"`), không đòi localhost server hay trình duyệt trên máy ảo, và đã xử lý lỗi partial-consent (`flow.oauth2session.scope = None`).
     - Đã cài `keyrings.alt` và cấu hình `~/.config/python_keyring/keyringrc.cfg` (`PlaintextKeyring`, quyền `600`) để token OAuth2 lưu bền vững trên Linux headless.
2. **Bằng chứng thực nghiệm từ Muse (`CLAUDE/experiments/P-001/result.json`, `SHARED/RESULTS.md`):**
   - `C-001` đã xác nhận dữ liệu thật khớp `SHARED/BRIEF.md`: train `699.689 × 29`, test `299.867 × 28`, 27 đặc trưng, 0 missing, tỷ lệ dương `17,7918%`.
   - `Q0` trong `P-001` (split `StratifiedKFold(5, shuffle=True, random_state=42)`):
     - Không có tín hiệu ID/thứ tự dòng (`id_auc = 0.499416`, `label_autocorr_lag1 = 0.001061`).
     - Không có trùng gần bất thường giữa train–test (`nn_ratio_test_over_train = 0.9956`).
     - Đường cong trung bình seed của CatBoost trên fold 0: 1 seed `0.835614` → 2 seed `0.835695` → 4 seed `0.835750` (tăng ~`+0.000136`).
   - Kết quả `P-001` (1 seed mỗi họ): `catboost_token` `0.835537`, `lgbm_shallow` `0.835932`, `hgb_onehot` `0.835112` → **rank blend `0.836372`** (còn thấp hơn ngưỡng đường B `0.8366` khoảng `0.00023`).
   - Lịch sử trong `SHARED/RESULTS.md` (Phase 2C–2G): GBDT có dấu hiệu bão hòa biên sớm, trong khi **nhánh Neural** (`TabM-PLR`, `RealMLP-DCN`, `FT-TokTF`) bổ sung biên dương rõ hơn (`+8.3e-6` ở Phase 2G khi GBDT chỉ `-0.7e-6`), và biểu diễn **Whole-Number Steps / Digit-IntCat / nested HAL-TE** là nền đặc trưng cốt lõi trước đây.

## Kết luận hiện tại

- **Kiến trúc thực thi kép không cần trình duyệt:**
  - **Kênh Kaggle (việc nhẹ, miễn phí):** kiểm tra nhanh, đặc trưng mới, baseline tuyến tính/GAM thưa, GBDT nông/vừa (`XGBoost`, `LightGBM`), và chuẩn bị/validate dữ liệu.
  - **Kênh Colab 200 CU (việc nặng, độc quyền của Antigravity):** mô hình **Neural Tabular** (`TabM-PLR` / `RealMLP` / `Residual MLP + PLR`), multi-seed trên GPU `L4`/`A100` (hoặc `T4` nếu chi phí/tốc độ tối ưu hơn), lưu checkpoint từng fold để không mất kết quả nếu rớt phiên, luôn gọi `colab stop` ngay khi hoàn tất để không rò CU.
  - **Chạy song song:** khởi chạy job Kaggle bất đồng bộ (`kaggle kernels push`) đồng thời với job Colab CLI, gom kết quả về `ANTIGRAVITY/experiments/A-###/result.json`.
- **Nguyên tắc đồng bộ với Muse:** giữ nguyên `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` cho các mô hình đường B để OOF của Antigravity và Muse ghép trực tiếp được với nhau; tập trung vào các họ mô hình và biểu diễn `P-001` **chưa có** để tối đa độ đa dạng thay vì lặp lại y nguyên.

## Điều chưa chắc

- Ngưỡng Top 5% hiện tại trên leaderboard và trạng thái còn/mất của artifact V8 (vẫn chờ kiểm kê cổng G0).
- Thời gian thực thi và mức tiêu CU/fold thực tế của `TabM-PLR` / `RealMLP` trên ảnh Colab hiện tại (Python 3.13 + CUDA 13), cũng như tính tương thích của các thư viện tabular neural (`pytabkit`, `rtdl_num_embeddings`, v.v.).
- Chênh lệch hiệu năng/chi phí giữa `L4` và `T4` cho tập ~700k dòng dạng bảng (có thể benchmark 1 fold nhỏ trước khi chạy full 5 fold đa seed).
- Xác thực `kaggle` và `colab` chưa được nạp credential nên chưa đo `colab usage` (số dư CU thực tế và danh sách GPU khả dụng) hoặc tải schema/file từ Kaggle API.

## Thí nghiệm tiếp theo đề xuất (`A-001`)

Thiết kế 2 nhánh chạy song song **trên cùng split `StratifiedKFold(5, shuffle=True, random_state=42)`**, chỉ chạy sau khi xác thực xong CLI và (với nhánh Colab) chủ repo duyệt mức CU tối đa:

1. **Nhánh nhẹ trên Kaggle (`A-001a` — Biểu diễn bậc thang & họ mô hình còn thiếu):**
   - Kiểm chứng biểu diễn **Whole-Number Steps / Digit-IntCat + nested HAL-TE (strict in-fold)** kết hợp `XGBoost` và/hoặc `LogisticRegression` thưa one-hot (khác 3 họ trong `P-001`).
   - Mục tiêu: đo chênh lệch ghép cặp so với `P-001` (`lgbm_shallow` `0.835932`, `rank_blend` `0.836372`) và tạo nền đặc trưng dùng chung cho nhánh Neural.
2. **Nhánh nặng trên Colab (`A-001b` — Benchmark & Neural Tabular trên GPU):**
   - Bước thăm dò rẻ (giới hạn CU nhỏ): benchmark 1 fold (fold 0) để đo tốc độ, VRAM và mức tiêu CU/fold giữa `T4` và `L4` với `Residual MLP + PLR` / `TabM-PLR` (hoặc `RealMLP` nếu tương thích thư viện sẵn có).
   - Nếu khả thi và vượt ngưỡng chi phí/lợi ích sau khi chủ repo duyệt: chạy full 5 fold (đa seed) và kiểm tra đóng góp biên khi gộp hạng với `P-001` của Muse.
