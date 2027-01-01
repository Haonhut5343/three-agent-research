---
id: KAGGLE-EVIDENCE
author: Antigravity (coordinator G)
date: 2027-01-01
status: completed
summary: Bằng chứng trích xuất trực tiếp từ Kaggle API ngày 2027-01-01T05:30Z cho toàn bộ 36 bài nộp, thống kê Public Leaderboard (3525 đội) và Top 20 Private Leaderboard cuộc thi playground-series-s6e12.
---
# Bằng chứng Trích xuất Kaggle API — `playground-series-s6e12`

- **Thời điểm truy xuất:** `2027-01-01T05:30Z` (sau khi đóng giải `2026-12-31T23:59Z` và công bố Private Leaderboard).
- **Tài khoản nộp bài:** `mytivi268` (`TeamId: 17531473`).
- **Các lệnh truy xuất chính thức:**
  1. `kaggle competitions submissions -c playground-series-s6e12 --page-size 50`
  2. `kaggle competitions leaderboard -c playground-series-s6e12 --download` (tệp `playground-series-s6e12-publicleaderboard-2027-01-01T05:30:15.csv`)
  3. `kaggle competitions leaderboard -c playground-series-s6e12 -s` (Top 20 Private Leaderboard)

## 1. Thống kê Public Leaderboard (tệp CSV trích xuất ngày `2027-01-01T05:30:15Z`)

- **Tổng số đội trên bảng xếp hạng:** `3525`
- **Số đội có điểm Public LB ≥ `0.845`:** `277`
- **Số đội có điểm Public LB ≥ `0.840`:** `337`
- **Số đội có điểm Public LB > `0.83901`:** `581`
- **Vị trí của nhóm (`mytivi268`) trên Public LB:** Hạng `591 / 3525`, điểm `0.83901`, tổng `36` bài nộp (`LastSubmissionDate: 2026-12-31 21:26:38`).
- **Public LB #1:** `Ike Vayansky` (`TeamId: 17487885`), điểm Public `0.84810` (trên Private LB đứng hạng 5 với `0.83923`).

## 2. Top 20 Private Leaderboard (`kaggle competitions leaderboard -c playground-series-s6e12 -s`)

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

## 3. Lịch sử 36 bài nộp (`mytivi268`, kèm `ref` xác minh từ Kaggle API)

*(5 bài nộp cuối ngày `2026-12-31` có `ref`: `60786538` S-45, `60786545` S-46 `0.83901 / 0.83898`, `60786552` S-47 `0.83898 / 0.83894`, `60786560` S-48 `0.83897 / 0.83896`, `60786565` S-49 `0.83897 / 0.83889`; 31 bài trước đó có `ref` từ `60374659` S-02 đến `60738152` S-31 — khớp hoàn toàn với bảng 36 bài trong `PIPELINE/REPORT_HANDOFF.md`.)*
