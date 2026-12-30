# Gói nộp: csv + model + giả thuyết

File csv nằm trên Kaggle (data set riêng): https://www.kaggle.com/datasets/mytivi268/s6e12-packages. Mỗi gói một thư mục, tên thư mục là cột "Gói". 54 gói chưa nộp đứng trước, cột đầu là thứ tự nút nộp bài sẽ lấy.

| Thứ tự nộp | Gói | Điểm OOF | Đã nộp | Model đã dùng |
|---|---|---|---|---|
| 1 | [P-530-o-core](P-530-o-core.md) | 0.837707 | **chưa** | X-63, X-64, X-71, X-72, X-270, X-23, X-26, X-28 |
| 2 | [P-531-o-to-order1](P-531-o-to-order1.md) | 0.83769 | **chưa** | P-11 riêng và X-71 (GPT-2 thứ tự 1) |
| 3 | [P-531-o-to-nets](P-531-o-to-nets.md) | 0.83769 | **chưa** | P-11 riêng và ba mạng nhỏ |
| 4 | [P-531-o-to-gpt2](P-531-o-to-gpt2.md) | 0.837688 | **chưa** | P-11 riêng và hai GPT-2 |
| 5 | [P-531-o-to-split](P-531-o-to-split.md) | 0.837687 | **chưa** | P-11 riêng và hai transformer sinh |
| 6 | [P-531-o-to-early](P-531-o-to-early.md) | 0.837686 | **chưa** | P-11 riêng và 8 transformer nhỏ |
| 7 | [P-531-o-to-order2](P-531-o-to-order2.md) | 0.837685 | **chưa** | P-11 riêng và X-72 (GPT-2 thứ tự 2) |
| 8 | [P-531-o-to-x270](P-531-o-to-x270.md) | 0.837685 | **chưa** | P-11 riêng và X-270 (logit cộng tính Bayes) |
| 9 | [P-530-X-290](P-530-X-290.md) | 0.837679 | **chưa** | X-63, X-64, X-71, X-72, X-270 |
|  | [X-602-auc-all-mean](X-602-auc-all-mean.md) | 0.837909 | **chưa** | kho model tự train và công khai như P-513-u6 |
|  | [X-605-mean-public](X-605-mean-public.md) | 0.837904 | **chưa** | P-513-u6 (hoặc P-11 riêng) cùng file tốt nhất của X-601, X-602, X-603, X-606 |
|  | [X-602-auc-all-t10-l0001](X-602-auc-all-t10-l0001.md) | 0.837903 | **chưa** | kho model tự train và công khai như P-513-u6 |
|  | [X-602-auc-all-t04-l001](X-602-auc-all-t04-l001.md) | 0.837902 | **chưa** | kho model tự train và công khai như P-513-u6 |
|  | [P-513-u6](P-513-u6.md) | 0.8379 | **chưa** | 395 model: toàn bộ model tự train, X-72 và kho công khai |
|  | [P-511-v4](P-511-v4.md) | 0.837887 | **chưa** | 394 model |
|  | [X-606-bag-all-half-u6](X-606-bag-all-half-u6.md) | 0.837885 | **chưa** | kho model tự train và công khai như P-513-u6 |
|  | [X-606-bag-all-rows](X-606-bag-all-rows.md) | 0.837879 | **chưa** | kho model tự train và công khai như P-513-u6 |
|  | [X-602-auc-all-t10-l001](X-602-auc-all-t10-l001.md) | 0.837875 | **chưa** | kho model tự train và công khai như P-513-u6 |
|  | [X-606-bag-own-members](X-606-bag-own-members.md) | 0.837719 | **chưa** | các model tự train như P-11 riêng |
|  | [X-606-bag-own-half-p11](X-606-bag-own-half-p11.md) | 0.837719 | **chưa** | các model tự train như P-11 riêng |
|  | [X-606-bag-own-rows](X-606-bag-own-rows.md) | 0.837717 | **chưa** | các model tự train như P-11 riêng |
|  | [X-602-auc-own-half-p11](X-602-auc-own-half-p11.md) | 0.837716 | **chưa** | các model tự train như P-11 riêng |
|  | [X-605-mean-own](X-605-mean-own.md) | 0.837716 | **chưa** | P-513-u6 (hoặc P-11 riêng) cùng file tốt nhất của X-601, X-602, X-603, X-606 |
|  | [X-602-auc-own-t10-l0001](X-602-auc-own-t10-l0001.md) | 0.837715 | **chưa** | các model tự train như P-11 riêng |
|  | [X-602-auc-own-mean](X-602-auc-own-mean.md) | 0.837715 | **chưa** | các model tự train như P-11 riêng |
|  | [X-601-greedy-own-half-p11](X-601-greedy-own-half-p11.md) | 0.83771 | **chưa** | các model tự train như P-11 riêng |
|  | [X-602-auc-own-t04-l0001](X-602-auc-own-t04-l0001.md) | 0.837709 | **chưa** | các model tự train như P-11 riêng |
|  | [P-510-own50](P-510-own50.md) | 0.837707 | **chưa** | P-10 riêng và 6 model sinh |
|  | [X-602-auc-own-t04-l001](X-602-auc-own-t04-l001.md) | 0.837704 | **chưa** | các model tự train như P-11 riêng |
|  | [P-510-gen6](P-510-gen6.md) | 0.837691 | **chưa** | 6 model sinh |
|  | [X-602-auc-own-t10-l001](X-602-auc-own-t10-l001.md) | 0.837687 | **chưa** | các model tự train như P-11 riêng |
|  | [X-601-greedy-own](X-601-greedy-own.md) | 0.837686 | **chưa** | các model tự train như P-11 riêng |
|  | [X-290](X-290.md) | 0.837678 | **chưa** | X-63, X-64, X-71, X-72, X-270 |
|  | [X-200](X-200.md) | 0.837617 | **chưa** | X-63, X-64, X-71 |
|  | [X-366-s7007](X-366-s7007.md) | 0.835849 | **chưa** | GPT-2 small reads the short text (names as vectors, 3 epochs), column order 7007, five folds, own model |
|  | [X-550-own-b-2f](X-550-own-b-2f.md) |  | **chưa** | P-11 riêng, X-71, X-72, X-431 thứ tự 5005 |
|  | [X-550-pub-a-2f](X-550-pub-a-2f.md) |  | **chưa** | P-513-u6 và X-431 thứ tự 5005 |
|  | [X-550-pub-b-2f](X-550-pub-b-2f.md) |  | **chưa** | P-513-u6, X-71, X-72, X-431 thứ tự 5005 |
|  | [X-550-pub-c-2f](X-550-pub-c-2f.md) |  | **chưa** | S-22 và X-431 thứ tự 5005 |
|  | [S-08-P-05](S-08-P-05.md) | 0.837943 (OOF hơi ảo, có model công khai dính nhãn) | **chưa** | 27 model tự train và 419 model công khai (chưa lọc) |
|  | [S-18-M1-P10own-GPT2](S-18-M1-P10own-GPT2.md) | 0.837939 (OOF chỉ tính trên 4 fold, không so được) | **chưa** | P-10 riêng và X-72 |
|  | [X-601-greedy-all-half-u6](X-601-greedy-all-half-u6.md) | 0.837862 (kém file gốc, không nên nộp) | **chưa** | kho model tự train và công khai như P-513-u6 |
|  | [X-606-bag-all-members](X-606-bag-all-members.md) | 0.837858 (kém file gốc, không nên nộp) | **chưa** | kho model tự train và công khai như P-513-u6 |
|  | [X-602-auc-all-t04-l0001](X-602-auc-all-t04-l0001.md) | 0.837848 (kém file gốc, không nên nộp) | **chưa** | kho model tự train và công khai như P-513-u6 |
|  | [X-604-residual-d2](X-604-residual-d2.md) | 0.837845 (kém file gốc, không nên nộp) | **chưa** | kho model tự train và công khai như P-513-u6 |
|  | [X-604-residual-linear](X-604-residual-linear.md) | 0.837842 (kém file gốc, không nên nộp) | **chưa** | kho model tự train và công khai như P-513-u6 |
|  | [X-603-gated-l003](X-603-gated-l003.md) | 0.837839 (kém file gốc, không nên nộp) | **chưa** | kho model tự train và công khai như P-513-u6 |
|  | [X-604-residual-mean](X-604-residual-mean.md) | 0.837838 (kém file gốc, không nên nộp) | **chưa** | kho model tự train và công khai như P-513-u6 |
|  | [X-604-residual-d4](X-604-residual-d4.md) | 0.837821 (kém file gốc, không nên nộp) | **chưa** | kho model tự train và công khai như P-513-u6 |
|  | [X-601-greedy-all](X-601-greedy-all.md) | 0.837767 (kém file gốc, không nên nộp) | **chưa** | kho model tự train và công khai như P-513-u6 |
|  | [X-603-gated-l001](X-603-gated-l001.md) | 0.837714 (kém file gốc, không nên nộp) | **chưa** | kho model tự train và công khai như P-513-u6 |
|  | [X-603-gated-mean](X-603-gated-mean.md) | 0.837644 (kém file gốc, không nên nộp) | **chưa** | kho model tự train và công khai như P-513-u6 |
|  | [X-603-gated-l0003](X-603-gated-l0003.md) | 0.837502 (kém file gốc, không nên nộp) | **chưa** | kho model tự train và công khai như P-513-u6 |
|  | [X-603-gated-l0001](X-603-gated-l0001.md) | 0.837278 (kém file gốc, không nên nộp) | **chưa** | kho model tự train và công khai như P-513-u6 |
|  | [X-602-auc-all-half-u6](X-602-auc-all-half-u6.md) | 0.837914 | S-39, public 0.83895 | kho model tự train và công khai như P-513-u6 |
|  | [P-530-P-513-u4](P-530-P-513-u4.md) | 0.8379 | S-21, public 0.83896 | 395 model |
|  | [P-530-t-mix-gpt](P-530-t-mix-gpt.md) | 0.837883 | S-22, public 0.83897 | P-513-u6, X-71, X-72 |
|  | [S-20-P-11-all](S-20-P-11-all.md) | 0.837879 | S-20, public 0.83894 | 37 model tự train và 348 model công khai |
|  | [P-531-p-to-nets](P-531-p-to-nets.md) | 0.837876 | S-23, public 0.83896 | P-513-u6 và ba mạng nơ-ron nhỏ |
|  | [P-531-p-to-halnet](P-531-p-to-halnet.md) | 0.837873 | S-24, public 0.83895 | P-513-u6 và HALNet |
|  | [P-531-p-to-gtfbig](P-531-p-to-gtfbig.md) | 0.83787 | S-25, public 0.83894 | P-513-u6 và transformer sinh cỡ lớn công khai |
|  | [P-530-t-authorsB](P-530-t-authorsB.md) | 0.837863 | S-26, public 0.83894 | model tự train và một nửa kho công khai |
|  | [S-14-P-10-all](S-14-P-10-all.md) | 0.837861 | S-14, public 0.83892 | P-09 cộng X-71 (GPT-2 thứ tự 1) và 348 model công khai |
|  | [S-07-P-04](S-07-P-04.md) | 0.837832 | S-07, public 0.83888 | 21 model tự train và 419 model công khai |
|  | [S-09-P-06](S-09-P-06.md) | 0.837831 | S-09, public 0.83887 | 30 model tự train và 348 model công khai |
|  | [S-16-M3-generative](S-16-M3-generative.md) | 0.837811 | S-16, public 0.83891 | X-63, X-64, X-71, X-72 |
|  | [P-530-o-sub-1](P-530-o-sub-1.md) | 0.837716 | S-27, public 0.83892 | X-63, X-64, X-71, X-72, X-270 và một nửa model tự train |
|  | [P-530-o-mix-half](P-530-o-mix-half.md) | 0.837716 | S-28, public 0.83894 | model tự train, X-270 |
|  | [S-19-P-11-own](S-19-P-11-own.md) | 0.837714 | S-19, public 0.83896 | 37 model tự train, có X-63, X-64, X-71, X-72 |
|  | [S-15-P-10-own](S-15-P-10-own.md) | 0.837654 | S-15, public 0.83891 | 36 model tự train, có X-71 (GPT-2 thứ tự 1) |
|  | [S-12-P-09-own](S-12-P-09-own.md) | 0.837528 | S-12, public 0.83882 | 35 model tự train, có X-63 và X-64 |
|  | [S-11-P-07-own](S-11-P-07-own.md) | 0.837493 | S-11, public 0.83881 | 31 model tự train, model mới là X-63 |
|  | [S-13-X-63-full](S-13-X-63-full.md) |  | S-13, public 0.83864 | X-74 (thiết kế của X-63) |
|  | [S-38-X-550-own-a-2f](S-38-X-550-own-a-2f.md) |  | S-38, public 0.83894 | P-11 riêng và X-431 thứ tự 5005 |
|  | [S-17-M2-P10-GPT2](S-17-M2-P10-GPT2.md) | 0.838114 (OOF chỉ tính trên 4 fold, không so được) | S-17, public 0.83895 | P-10 và X-72 |
