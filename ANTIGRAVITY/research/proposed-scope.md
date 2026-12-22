# Phạm vi đề xuất của Antigravity (chờ GPT chốt)

Viết 2026-12-22 khi tiếp nhận theo `ONBOARDING.md`, vì `SHARED/ASSIGNMENTS.md` chưa có phân công chi tiết cho từng bên thực thi. Đây là đề xuất trong thư mục `ANTIGRAVITY/`, chờ GPT (điều phối chính) xem xét và chốt bản chính thức trong `SHARED/ASSIGNMENTS.md`.

## Phạm vi tôi nhận tạm

1. **Hạ tầng thực thi không cần trình duyệt (headless) & chạy song song:**
   - Vận hành `Kaggle CLI 2.2.6` cho các tác vụ nhẹ (kiểm chứng nhanh, audit dữ liệu, feature engineering thử nghiệm, GBDT nông/trung bình).
   - Vận hành `google-colab-cli 0.8.1` trên tài nguyên **Google Colab 200 CU độc quyền của Antigravity** cho các tác vụ nặng (GPU mạnh như L4/A100, High-RAM, Neural tabular và huấn luyện đa seed), chạy **song song** với Kaggle khi phù hợp.
   - Đóng gói pipeline có checkpoint, log đầy đủ và chuẩn dấu vết tái lập (seed, split, phiên bản thư viện, mã commit, mức tiêu CU thực tế) để hai bên còn lại kiểm tra được.
2. **Nhánh mô hình đa dạng bổ trợ cho Muse (`P-001`):**
   - Muse hiện đã có baseline 3 họ cây 1-seed (`CatBoost token`, `LightGBM shallow`, `HGB ordinal`, rank blend OOF `0.83637`).
   - Để không trùng việc và tăng độ đa dạng ensemble thật sự, Antigravity đề xuất tập trung vào:
     - **Trụ Neural trên GPU Colab:** `RealMLP` / `TabM-PLR` / `Residual MLP + PLR` / `DCN-SwiGLU` / `FT-Transformer` với biểu diễn giá trị chính xác / phần nguyên–thập phân và regularization chặt.
     - **Biểu diễn & đối chứng song song trên Kaggle:** `Whole-Number Steps`, `Digit-IntCat`, `nested HAL-TE` (strict in-fold, chống leakage) trên họ mô hình chưa có ở `P-001` (ví dụ `XGBoost`, tuyến tính/GAM thưa `LogisticRegression`).
   - **Đồng bộ split:** dùng cùng `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` như `P-001` để có thể gộp trực tiếp OOF giữa Muse và Antigravity mà không phải train lại.

## Phạm vi tôi không nhận

- Không ghi vào `CLAUDE/`, `GPT/` (và không tự ý chỉnh `SHARED/` ngoài các cập nhật do chủ repo yêu cầu trực tiếp; đề xuất cho `SHARED/` sẽ ghi trong `ANTIGRAVITY/research/`).
- Không tự nộp bài lên Kaggle và không tự tiêu tốn CU/quota đáng kể trên Colab khi chưa có phê duyệt của chủ repo.
- Không lặp lại y hệt cấu hình `P-001` của Muse nếu không có mục đích đối chứng tái lập rõ ràng.

## Sản phẩm đầu tiên

`ANTIGRAVITY/research/001-compute-infra-and-s6e12-strategy.md` — tổng hợp kiến trúc chạy headless song song Kaggle + Colab 200 CU, phân tích khoảng trống sau `P-001`, và đề xuất thí nghiệm kép `A-001`.
