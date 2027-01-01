---
id: KAGGLE-EVIDENCE
author: Antigravity (coordinator G)
date: 2027-01-01
status: completed
summary: Bằng chứng trích xuất trực tiếp từ Kaggle API ngày 2027-01-01T05:30Z kèm 3 tệp CSV gốc (submissions.csv, public_leaderboard.csv, private_top20.csv) cho toàn bộ 36 bài nộp, 3525 đội Public LB và Top 20 Private LB.
---
# Bằng chứng Trích xuất Kaggle API — `playground-series-s6e12`

- **Thời điểm truy xuất:** `2027-01-01T05:30Z` (sau khi đóng giải `2026-12-31T23:59Z` và công bố Private Leaderboard).
- **Tài khoản nộp bài:** `mytivi268` (`TeamId: 17531473`).
- **3 tệp xuất gốc lưu kèm trong repo:**
  1. [evidence/submissions.csv](evidence/submissions.csv) — toàn bộ `36` bài nộp của `mytivi268` (gồm đầy đủ `ref`, `fileName`, `date`, `description`, `status`, `publicScore`, `privateScore`), xuất từ `kaggle competitions submissions -c playground-series-s6e12 --page-size 50 --csv`.
  2. [evidence/public_leaderboard.csv](evidence/public_leaderboard.csv) — bảng xếp hạng Public đầy đủ `3.525` đội, xuất từ `kaggle competitions leaderboard -c playground-series-s6e12 --download`.
  3. [evidence/private_top20.csv](evidence/private_top20.csv) — Top 20 Private Leaderboard, xuất từ `kaggle competitions leaderboard -c playground-series-s6e12 -s --csv`.

## 1. Thống kê Public Leaderboard (từ `evidence/public_leaderboard.csv`)

- **Tổng số đội trên bảng xếp hạng:** `3.525`
- **Số đội có điểm Public LB ≥ `0.845`:** `277`
- **Số đội có điểm Public LB ≥ `0.840`:** `337`
- **Số đội có điểm Public LB > `0.83901`:** `581` (hạng `1` đến `581`)
- **Số đội có điểm hiển thị Public LB = `0.83901`:** `16` đội (hạng `582` đến `597`), được Kaggle sắp xếp theo điểm ROC AUC gốc chưa làm tròn 5 chữ số thập phân.
- **Vị trí của nhóm (`mytivi268`) trên Public LB:** Hạng **`591 / 3.525`** (nằm trong nhóm `16` đội đồng điểm hiển thị `0.83901`), tổng `36` bài nộp (`LastSubmissionDate: 2026-12-31 21:26:38`).
- **Public LB #1:** `Ike Vayansky` (`TeamId: 17487885`), điểm Public `0.84810` (trên Private LB đứng hạng 5 với `0.83923`).

## 2. Top 20 Private Leaderboard (từ `evidence/private_top20.csv`)

| Hạng Private | TeamId | TeamName | SubmissionDate (UTC) | Private ROC AUC |
|---:|---:|---|---|---:|
| 1 | 17491355 | Ian Tomb | 2026-12-31 21:37:34 | `0.83952` |
| 2 | 17607289 | Sigma | 2026-12-31 23:08:35 | `0.83934` |
| 3 | 17720217 | Disciples of Fisher | 2026-12-31 08:26:03 | `0.83926` |
| 4 | 17660309 | Donald Galliano III | 2026-12-31 23:18:50 | `0.83923` |
| 5 | 17487885 | Ike Vayansky | 2026-12-31 22:44:07 | `0.83923` |
| 6 | 17564017 | KNAI \| Michael Jan | 2026-12-31 09:18:09 | `0.83921` |
| 7 | 17618363 | Vignesh Nehru | 2026-12-31 12:33:16 | `0.83920` |
| 8 | 17491645 | Maher el Ouahabi | 2026-12-29 02:35:03 | `0.83914` |
| 9 | 17662382 | dsif2012 | 2026-12-31 06:16:28 | `0.83913` |
| 10 | 17509282 | Ole-Jakob | 2026-12-28 17:55:16 | `0.83913` |
| 11 | 17581976 | Seoryung Jeong | 2026-12-31 13:40:44 | `0.83913` |
| 12 | 17697696 | Yueheng ZENG | 2026-12-31 21:48:23 | `0.83911` |
| 13 | 17488327 | Jerry | 2026-12-31 21:32:17 | `0.83911` |
| 14 | 17494643 | MichaelP | 2026-12-31 22:27:06 | `0.83910` |
| 15 | 17563005 | artur | 2026-12-31 23:50:01 | `0.83910` |
| 16 | 17600206 | Solus | 2026-12-31 23:50:26 | `0.83910` |
| 17 | 17534626 | Anes Meftah | 2026-12-31 10:01:50 | `0.83909` |
| 18 | 17487995 | MILANFX | 2026-12-28 09:01:06 | `0.83908` |
| 19 | 17487968 | Masaya Kawamata | 2026-12-31 22:12:54 | `0.83908` |
| 20 | 17736257 | Raneem Ababneh | 2026-12-31 22:56:32 | `0.83908` |

## 3. Xác minh toàn bộ 36 bài nộp

Toàn bộ `36` dòng bài nộp với đầy đủ `ref`, `fileName`, `date`, `description`, `publicScore` và `privateScore` được lưu nguyên trạng tại [evidence/submissions.csv](evidence/submissions.csv) để đối chiếu độc lập với bảng 36 bài trong [REPORT_HANDOFF.md](REPORT_HANDOFF.md).
