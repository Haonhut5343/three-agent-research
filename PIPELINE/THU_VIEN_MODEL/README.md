# Thư viện model (106)

Không phải hàng đợi. Đây là các model đơn đã train và đã chạy test xong, dự đoán của chúng là thành phần bên trong các gói ở thư mục 3 và 4. Tra ở đây để biết giả thuyết và mã của từng model.

| Model | Nội dung | Điểm OOF / kết quả | Tạo ra |
|---|---|---|---|
| [X-601](X-601.md) | Chọn tham lam các model vào blend (Caruana) | tốt nhất 0.83771 (-0.000005 so với file gốc) | 4 gói |
| [X-603](X-603.md) | Stack có cổng theo nhóm nhân viên | tốt nhất 0.837839 (-0.000061 so với file gốc) | 5 gói |
| [X-606](X-606.md) | Stack nhiều túi | tốt nhất 0.837719 (+0.000005 so với file gốc) | 6 gói |
| [X-605](X-605.md) | Trung bình các cách ghép tốt nhất | tốt nhất 0.837904 (+0.000004 so với file gốc) | 2 gói |
| [X-602](X-602.md) | Stack tối ưu thẳng AUC | tốt nhất 0.837914 (+0.000015 so với file gốc) | 12 gói |
| [X-604](X-604.md) | Cây sửa phần dư của stack | tốt nhất 0.837845 (-0.000054 so với file gốc) | 4 gói |
| [X-610-f0](X-610-f0.md) | Túi transformer rất nhỏ trên CPU, fold 0 | fold đơn, AUC [0.83609] | 0 gói |
| [X-610-f1](X-610-f1.md) | Túi transformer rất nhỏ trên CPU, fold 1 | fold đơn, AUC [0.836081] | 0 gói |
| [X-610-f2](X-610-f2.md) | Túi transformer rất nhỏ trên CPU, fold 2 | fold đơn, AUC [0.836001] | 0 gói |
| [X-610-f3](X-610-f3.md) | Túi transformer rất nhỏ trên CPU, fold 3 | fold đơn, AUC [0.836918] | 0 gói |
| [X-610-f4](X-610-f4.md) | Túi transformer rất nhỏ trên CPU, fold 4 | fold đơn, AUC [0.835538] | 0 gói |
| [X-611](X-611.md) | Đo và ghép X-610 | tốt nhất None (-0.000002 so với file gốc) | 4 gói |
| [X-461](X-461.md) | GPT-2 trên TPU Kaggle: thứ tự 9009 (5 fold), 10010 (2 fold) | fold đơn, AUC [0.837652, 0.836686, 0.83684, 0.836791, 0.836889, 0.837173, 0.836113, 0.837549] | 0 gói |
| [X-612](X-612.md) | Đo và ghép GPT-2 train trên TPU | tốt nhất None (+0.000022 so với file gốc) | 8 gói |
| [X-470-s14014-f9](X-470-s14014-f9.md) | GPT-2, thứ tự cột 14014, học trên tất cả các dòng | +0.000012 trên các fold đã xong {'5005.1': -3e-06, '5005.0': 6e-06, '5005.2': 3.4e-05} | 2 gói |
| [X-470-s4004-f9](X-470-s4004-f9.md) | GPT-2, thứ tự cột 4004, học trên tất cả các dòng | +0.000012 trên các fold đã xong {'5005.0': 6e-06, '5005.2': 3.4e-05, '5005.1': -3e-06} | 2 gói |
| [X-470-s11011-f9](X-470-s11011-f9.md) | GPT-2, thứ tự cột 11011, học trên tất cả các dòng | +0.000012 trên các fold đã xong {'5005.0': 6e-06, '5005.1': -3e-06, '5005.2': 3.4e-05} | 2 gói |
| [X-470-s12012-f9](X-470-s12012-f9.md) | GPT-2, thứ tự cột 12012, học trên tất cả các dòng | +0.000012 trên các fold đã xong {'5005.1': -3e-06, '5005.2': 3.4e-05, '5005.0': 6e-06} | 2 gói |
| [X-444](X-444.md) | DistilGPT2 | +0.000015 trên các fold đã xong {'8008.0': 1.5e-05} | 2 gói |
| [X-446](X-446.md) | Pythia-70m | -0.000061 trên các fold đã xong {'16016.0': -6.1e-05} | 2 gói |
| [X-431-s5005](X-431-s5005.md) | GPT-2 small, thứ tự cột 5005, fold 0 và 1 | fold 0 0.836918, fold 1 0.837219 | |
| [X-366](X-366.md) | GPT-2 đọc câu ngắn (46 token), thứ tự 7007, 4 fold | fold 0 0.835962 | |
| [X-270](X-270.md) | Logit cộng tính Bayes và các cặp cột tìm được | OOF 0.836818 | |
| [X-260](X-260.md) | Logit cộng tính Bayes, chưa có cặp cột tìm được | OOF 0.836469 | |
| [X-280](X-280.md) | X-270 với bậc thang nhiều độ rộng và mọi cặp cột | fold 0 0.836873, fold 1 0.837229 | |
| [X-335](X-335.md) | Transformer sinh nhỏ, học dòng gốc trước, 6 mạng (fold 0) | fold 0 0.837227 | |
| [X-350](X-350.md) | Đoán từng cột bị che (hai chiều, không có thứ tự) | fold 0 0.793820 | |
| [X-343](X-343.md) | Transformer thay bằng GRU | fold 0 0.836179 | |
| [X-65](X-65.md) | Transformer sinh, vị trí nhãn ngẫu nhiên trong câu | trung bình 5 fold khoảng 0.83696 | |
| [B5-X-69](B5-X-69.md) | X-50 (X-23 trees plus evidence) on the evidence of X-63, 5 inner splits | 0.837305 | |
| [B5-X-67](B5-X-67.md) | X-56 network with the 39 token evidence columns of X-63, 5 inner splits | 0.837305 | |
| [X-64](X-64.md) | Second bag of X-63, other starts and other column orders | 0.837305 | |
| [X-63](X-63.md) | Generative transformer on integer and decimal tokens with four fixed column orders per n | 0.83728 | |
| [X-68](X-68.md) | X-53 (second-degree logistic) on the evidence of X-63 | 0.837056 | |
| [F10-X-23](F10-X-23.md) | X-23 bagged, trained on 90 instead of 80 percent of the rows. Each official fold is scor | 0.836921 | |
| [B5-X-60](B5-X-60.md) | X-56 with the evidence of X-55 and X-57 side by side | 0.836884 | |
| [X-71](X-71.md) | GPT-2 small, pretrained, original data first, class first, one fixed column order. The r | 0.836872 | |
| [X-72](X-72.md) | GPT-2 small, one fixed column order, seed 2002 | 0.836872 | |
| [F10-X-25](F10-X-25.md) | X-25 bagged with 90 percent training share | 0.836864 | |
| [B5-X-23](B5-X-23.md) | X-23 bagged. Best single model | 0.836829 | |
| [B5-X-22](B5-X-22.md) | X-22 bagged | 0.836822 | |
| [B5-X-25](B5-X-25.md) | X-25 bagged | 0.836802 | |
| [B5-X-56](B5-X-56.md) | X-51 network with the evidence of X-55, 5 inner splits | 0.836782 | |
| [F10-X-27](F10-X-27.md) | X-27 bagged, trained on 90 instead of 80 percent of the rows. Each official fold is scor | 0.836762 | |
| [F10-X-26](F10-X-26.md) | X-26 bagged, trained on 90 instead of 80 percent of the rows. Each official fold is scor | 0.836732 | |
| [X-23](X-23.md) | X-22 without value counts | 0.836715 | |
| [B5-X-27](B5-X-27.md) | X-27 bagged | 0.836704 | |
| [X-25](X-25.md) | X-23 with 4 leaves and 12 encoded pairs | 0.836694 | |
| [B5-X-33](B5-X-33.md) | X-33 over 5 inner splits | 0.836693 | |
| [X-22](X-22.md) | Very shallow LightGBM from an additive logit on encodings, with counts and digits | 0.836665 | |
| [B5-X-24](B5-X-24.md) | X-24 bagged | 0.836655 | |
| [X-50](X-50.md) | X-23 on top of the per-column evidence of X-44 (second level) | 0.836601 | |
| [B5-X-26](B5-X-26.md) | X-26 bagged | 0.836591 | |
| [X-27](X-27.md) | Linear-leaf LightGBM from the X-23 start | 0.836555 | |
| [X-51](X-51.md) | X-28 network with the per-column evidence of X-44 (second level) | 0.836547 | |
| [X-01](X-01.md) | Exact-value additive logit, trees from it, and nested target encoding | 0.836531 | |
| [X-33](X-33.md) | X-23 with hierarchical target encodings | 0.836522 | |
| [B5-X-12](B5-X-12.md) | X-12 bagged over 5 inner splits | 0.836515 | |
| [X-26](X-26.md) | CatBoost depth 4 from the X-23 start | 0.836502 | |
| [X-53](X-53.md) | Second-degree logistic model on the evidence of X-44 | 0.836494 | |
| [B5-X-10](B5-X-10.md) | X-10 bagged over 5 inner splits | 0.836452 | |
| [X-20](X-20.md) | CatBoost student with soft labels on test rows | 0.836424 | |
| [X-24](X-24.md) | XGBoost depth 3 on the X-22 features | 0.836417 | |
| [B5-X-05](B5-X-05.md) | X-05 bagged over 5 inner splits | 0.836366 | |
| [B5-te](B5-te.md) | te bagged over 5 inner splits | 0.83635 | |
| [X-19](X-19.md) | LightGBM student with soft labels on test rows | 0.836349 | |
| [X-38](X-38.md) | TabM with 32 members on encodings, corrects the X-23 start | 0.836339 | |
| [B5-X-36](B5-X-36.md) | X-36 over 5 inner splits | 0.836296 | |
| [X-10](X-10.md) | CatBoost with nested target encoding | 0.836272 | |
| [B5-X-18](B5-X-18.md) | X-18 bagged over 5 inner splits | 0.836261 | |
| [X-12](X-12.md) | LightGBM with linear leaves on target encodings | 0.83626 | |
| [X-09](X-09.md) | lgb_te with selected pair encodings and feature_fraction 0.6 | 0.836228 | |
| [X-21](X-21.md) | LightGBM on several resolutions of target encoding | 0.836203 | |
| [X-36](X-36.md) | Averaged one-dependence estimators with a LightGBM correction | 0.836132 | |
| [B5-X-35](B5-X-35.md) | X-35 over 5 inner splits | 0.836116 | |
| [X-05](X-05.md) | XGBoost depth 3 with nested target encoding | 0.836105 | |
| [F10-X-28](F10-X-28.md) | X-28 bagged with 90 percent training share | 0.83609 | |
| [X-18](X-18.md) | CatBoost with target encodings from the additive logit | 0.836078 | |
| [X-11](X-11.md) | Depth 1 then depth 2 boosting | 0.836062 | |
| [X-17](X-17.md) | LightGBM with target encodings from the additive logit | 0.83605 | |
| [B5-res](B5-res.md) | res bagged over 5 inner splits | 0.83604 | |
| [X-55](X-55.md) | Generative transformer: all rows, 4 seeds, random orders, two cards in parallel | 0.83604 | |
| [B5-X-28](B5-X-28.md) | X-28 bagged | 0.836031 | |
| [A-004](A-004.md) | Leakage-controlled tree baseline B and token versus raw CatBoost | 0.836028 | |
| [X-04](X-04.md) | Renewed five-member tree blend without target encoding | 0.836028 | |
| [X-39](X-39.md) | X-23 with a cyclic boosted additive start | 0.836025 | |
| [X-35](X-35.md) | Token network that corrects the X-23 start | 0.836012 | |
| [X-16](X-16.md) | lgb_res with C from 0.001 to 0.03 | 0.835993 | |
| [B5-raw](B5-raw.md) | raw bagged over 5 inner splits | 0.835971 | |
| [X-28](X-28.md) | Neural correction of the X-23 start, fed with encodings. First neural model that helps the blend, and the least correlat | 0.835931 | |
| [X-08](X-08.md) | LightGBM refined with a pairwise AUC gradient | 0.83573 | |
| [X-34](X-34.md) | Order-agnostic generative transformer, 8 fixed orders, averaged weights | 0.835691 | |
| [X-44](X-44.md) | X-34 plus discriminative fine-tuning | 0.835691 | |
| [X-46](X-46.md) | Generative transformer with a random column order in every batch, 32 scoring orders, fin | 0.835662 | |
| [X-45](X-45.md) | X-46 plus unlabelled rows in the generative phase | 0.835439 | |
| [X-07](X-07.md) | Logistic model on field and pair log-likelihood ratios | 0.835133 | |
| [X-31](X-31.md) | Generative transformer with discriminative fine-tuning | 0.83489 | |
| [X-40](X-40.md) | Regularised generative transformer, 8 column orders | 0.834777 | |
| [X-32](X-32.md) | RealMLP-style network on exact-value and digit tokens | 0.834754 | |
| [X-06](X-06.md) | MLP with exact-value embeddings | 0.834428 | |
| [X-57](X-57.md) | X-55 with one body shared by both classes and a regularised class-difference head that s | 0.834347 | |
| [X-42](X-42.md) | X-41 with a recurrent (GRU) body | 0.834026 | |
| [X-30](X-30.md) | Class-conditional autoregressive transformer, two column orders | 0.834003 | |
| [A-002](A-002.md) | TabM-PLR on raw numbers, one seed, 5 folds | 0.833317 | |
| [X-13](X-13.md) | Factorization machine | 0.832965 | |
| [X-14](X-14.md) | Six random-subspace models | 0.828883 | |
