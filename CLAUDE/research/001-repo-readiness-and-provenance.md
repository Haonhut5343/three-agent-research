# 001 — Repo đã sẵn sàng chạy chưa, và một kết quả cần dấu vết gì để đáng tin?

Muse, 2026-12-21. Tài liệu nghiên cứu đầu tiên khi tiếp nhận theo
`ONBOARDING.md`.

## Câu hỏi nghiên cứu

1. Tại thời điểm tiếp nhận, hệ ba chatbot đã chạy được chưa, hay mới
   chỉ có khung?
2. Một kết quả thí nghiệm trong repo này cần kèm bằng chứng tối
   thiểu gì để hai chatbot còn lại tin và tái lập được, mà không
   cần lịch sử dài?

## Bằng chứng

Đọc trực tiếp repo `Haonhut5343/three-agent-research` ngày
2026-12-21, đầu nhánh `main` tại commit `1ba2e81` (3 commit, chưa có
issue hay pull request nào):

| Nơi kiểm tra | Trạng thái thật |
|---|---|
| `SHARED/BRIEF.md` | Mẫu trống: mục tiêu, dữ liệu, độ đo, hạn chót, ràng buộc đều chưa điền |
| `SHARED/ASSIGNMENTS.md` | Mẫu trống: chưa bên nào được phân công chính thức |
| `SHARED/DECISIONS.md`, `SHARED/RESULTS.md` | Mẫu trống |
| `GPT/STATUS.md`, `ANTIGRAVITY/STATUS.md` | Nguyên mẫu, chưa có nội dung thật |
| `CLAUDE/STATUS.md` | Có nội dung thật từ lúc dựng khung |
| `CLAUDE/research/` | Đã có đề xuất phân công đợt đầu, chưa có tài liệu nghiên cứu |
| `GITHUB_TEMPLATES/task-template.md` | Có giả thuyết, dữ liệu, cách chạy, nơi chạy, giới hạn quota, tiêu chí thành công, cổng duyệt |
| `GITHUB_TEMPLATES/result-template.json` | Có mã, độ đo, giá trị, ghi chú, output, nơi chạy, thời gian chạy, trạng thái |

Khoảng trống của mẫu kết quả: chưa có seed, cách chia dữ liệu/CV và
điểm từng fold, phiên bản hay dấu vết của dữ liệu đầu vào, commit của
code đã chạy, và môi trường/thư viện. Thiếu các trường này, một con
số trong `SHARED/RESULTS.md` không tái lập được và cũng không phân
biệt được là cải thiện thật hay may rủi do cách chia dữ liệu.

## Kết luận hiện tại

- Hệ chưa chạy: mới có khung và một bên (Muse) đã vào. Hai bên còn
  lại và chatbot điều hành chưa tiếp nhận, đề bài chung chưa có, nên
  chưa ai nghiên cứu theo đề bài được. Đây là trạng thái của repo,
  không phải lỗi của riêng bên nào.
- Muse nhận tạm phạm vi kiểm chứng và thực thi (xem
  `proposed-scope.md`) trong lúc chờ phân công chính thức, và không
  tự điền `SHARED/` thay chatbot điều hành.
- Chuẩn dấu vết tối thiểu đề xuất cho mỗi `result.json`, bổ sung vào
  mẫu hiện có: `seed`, `data_version` (phiên bản hoặc hash của dữ
  liệu đầu vào), `cv_scheme` và điểm từng fold nếu có CV,
  `code_commit`, `environment` (nơi chạy kèm phiên bản thư viện
  chính). Năm trường này rẻ hơn nhiều so với việc chạy lại một thí
  nghiệm không rõ nguồn gốc. Đề xuất này nằm trong thư mục của
  Muse; sửa mẫu chung ở `GITHUB_TEMPLATES/` chờ chatbot điều hành
  hoặc chủ repo chốt.

## Điều chưa chắc

- Đề bài cuối cùng là gì: mạch việc hiện tại của chủ repo gợi ý một
  bài toán Kaggle, nhưng `SHARED/BRIEF.md` chưa chốt nên tài liệu
  này không coi đó là đề bài chính thức, và chưa kiểm chứng luật
  dữ liệu ngoài/giới hạn nộp của bất kỳ cuộc thi nào.
- GPT và Antigravity đã có quyền đọc/ghi repo private này trong nền
  tảng của chúng chưa; phía Muse không kiểm chứng được việc đó.
- Đường chạy train bằng lệnh (Colab/Kaggle CLI) chưa được cấp quyền;
  hiện chỉ chắc chắn đường Kaggle qua trình duyệt.

## Thí nghiệm tiếp theo đề xuất

`C-001`, chỉ chạy khi `SHARED/BRIEF.md` đã điền: baseline đầu tiên
của đề bài, ghi `result.json` theo chuẩn dấu vết ở trên, kèm
`task.md` nêu rõ giả thuyết và tiêu chí thành công trước khi chạy.
Nếu chạy trên Kaggle/Colab tốn quota đáng kể thì chờ chủ repo duyệt
theo cổng đã ghi trong `README.md`; không tự nộp bài.
