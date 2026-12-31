---
id: NOP-HOM-NAY-31-12
author: Antigravity (coordinator G)
date: 2026-12-31
status: active
summary: Tập hợp 5 slot nộp cuối cùng ngày 31/12/2026 (theo audit của GPT tại cfba32a), giữ đúng tên gốc trong PIPELINE/3_CHO_CHAM.
---
# Các file nộp ngày 31/12/2026 (5 slot cuối)

| Slot | File trong thư mục này (đúng tên gốc `3_CHO_CHAM`) | Trạng thái | Nguồn gốc | SHA-256 |
|---:|---|---|---|---|
| 1 | `01_OOF-0.837909_X-602-auc-all-mean.csv` | Sẵn sàng (Chốt) | `PIPELINE/3_CHO_CHAM/2_NOP_DUOC/01_OOF-0.837909_X-602-auc-all-mean` | `789dfa8a63ce2f12ec86a2241a4055abc395d6ac361a5550baec87b96bfb8775` |
| 2 | `X-FINAL-SUPER-01.csv` | Đang chờ build sau `x444-code:8008.1` (~00:06 ICT) | Super-blend 35% X-602 + 30% P-11 own + 15% X-470 raw 4orders + 10% X-612 raw s9009 + 10% X-444 raw 2-fold (nếu FAIL -> 40/35/15/10/0) | *(sẽ cập nhật khi build xong)* |
| 3 | `01_OOF-chua-do_X-470-4orders-own.csv` | Sẵn sàng (Chốt) | `PIPELINE/3_CHO_CHAM/1_NEN_NOP/01_OOF-chua-do_X-470-4orders-own` | `fb83a41d6ac9f001703951b27352010fcd1052c744b4bb920b3eed642dce7dff` |
| 4 | `44_OOF-chua-do_X-470-4orders-public.csv` | Sẵn sàng (Chốt) | `PIPELINE/3_CHO_CHAM/2_NOP_DUOC/44_OOF-chua-do_X-470-4orders-public` | `39a99d3f3e7e1e6465bc1909d739e45c5e9d0ab8448afd0939a63f4b32db3d32` |
| 5 | `02_OOF-chua-do_x444-1orders-own.csv` | Bản 1-fold (sẽ thay bằng bản 2-fold nếu `8008.1` PASS) | `PIPELINE/3_CHO_CHAM/1_NEN_NOP/02_OOF-chua-do_x444-1orders-own` | `7ee0f0226b6c6f5a1c863fb4c1d1a0e7e39fdcb7d57f1307be12b7faf34ebd44` |
| Dự phòng | `02_OOF-0.837904_X-605-mean-public.csv` | Dự phòng #1 (dùng cho Slot 5 nếu `8008.1` FAIL, hoặc Slot 2 nếu super-blend không kịp) | `PIPELINE/3_CHO_CHAM/2_NOP_DUOC/02_OOF-0.837904_X-605-mean-public` | `1ec97b73d186a6c5db52e5c388cfe8a6b9b907816f26a5c9767db3b8c0d4279c` |

Toàn bộ file CSV đều đã kiểm thử: đủ `299867` dòng test, khớp ID 100%, không có `NaN`/`Inf`.
