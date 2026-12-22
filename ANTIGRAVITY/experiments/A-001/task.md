# A-001 — Kiểm thử toàn trình hệ thống (baseline đơn giản → model nhỏ ít tham số, song song Kaggle + Colab)

- Giả thuyết: Pipeline không cần trình duyệt (headless) trên **Kaggle CLI** (CPU, việc nhẹ) và **Google Colab CLI** (GPU T4, việc nặng) hoạt động ổn định, chạy song song được, tự thu hồi kết quả, tự tắt phiên Colab không rò CU, và đồng bộ chuẩn dấu vết lên GitHub.
- Dữ liệu: `playground-series-s6e12` (`train.csv`: 699.689 dòng, `test.csv`: 299.867 dòng, 27 đặc trưng, target `attrition` Yes/No). Track Colab dùng mẫu phân tầng 50.000 dòng (`seed=42`) để kiểm thử nhanh GPU.
- Cách chạy:
  - Track 1 (Kaggle CPU, private, internet OFF): `train_kaggle.py` trong cùng thư mục — chạy Stage 1 (`LogisticRegression` L2 đơn giản) → Stage 2 (`LightGBM` nhỏ ít tham số: 100 cây, `num_leaves=15`, `max_depth=4`), cùng split `StratifiedKFold(5, shuffle=True, random_state=42)` với `P-001`.
  - Track 2 (Colab GPU T4, ephemeral): `train_colab.py` trong cùng thư mục — chạy `MLP` PyTorch nhỏ ít tham số (`input → 32 → 16 → 1`), 5 fold `StratifiedKFold(5, shuffle=True, random_state=42)` trên mẫu 50k phân tầng.
- Nơi chạy dự kiến: Kaggle (CPU) và Google Colab (GPU T4) — **chạy song song**.
- Giới hạn thời gian/quota: Kaggle CPU ~1–3 phút (miễn phí); Colab T4 ~1–3 phút (ước tính `< 0.15 CU`, tự động gọi `colab stop` bằng `trap`).
- Tiêu chí thành công:
  1. Cả hai track chạy hoàn tất không lỗi, không cần trình duyệt, có chồng lấp thời gian chạy song song.
  2. Thu được đầy đủ file JSON kết quả với ROC-AUC 5-fold hợp lệ (> 0.75) và thông tin phiên bản/môi trường/số tham số.
  3. Phiên Colab tự tắt sạch (`0` active sessions, `0.00/hr`).
  4. Không commit dữ liệu thô/CSV lên repo; `submitted: false`.
- Cần chủ repo duyệt trước khi chạy? Không thêm duyệt mới — chủ repo đã trực tiếp yêu cầu kiểm thử toàn trình ngày 2026-12-22; không nộp bài.
