<!--
EXPERIMENT_RESULTS.md - kết quả CÔ ĐỌNG: bảng các metric theo run (mean ± std khi có 3 seed), cách đọc, kết luận ablation và giải thích từng hàng.
Nhật ký chi tiết (cấu hình từng run, đường học, sự cố, kiểm tra sức khỏe) nằm ở docs/results/EXPERIMENT_LOG.md.
Bảng được tạo bằng: python scripts/server/results_tables.py
-->

# EXPERIMENT_RESULTS.md - kết quả

Cập nhật: 2026-12-08 (thêm mục 4, bảng cold-user LightKG fold-in; 12 run ablation và run full trước đó không đổi). Mọi số là **full-ranking** (xếp hạng toàn bộ item, bỏ item đã nghe ở tập trước), trung bình theo user. Bảng ở mục 1–3, 5–6 do `python scripts/server/results_tables.py` tạo từ file kết quả của từng run, không gõ tay; bảng cold-user ở mục 4 lấy trực tiếp từ JSON kết quả của `eval_cold_user_lightkg.py` (chưa có trong script tổng hợp). Số user: 669 (valid), 698 (test) cho mục 1–2, 5; số user của bảng cold-item (mục 3) và cold-user (mục 4) khác, ghi riêng trong mỗi mục.

**Cách đọc:**
- Run có 3 seed (2020, 2021, 2022) ghi dạng **trung bình ± std**; run chỉ có 1 seed ghi một giá trị.
- **Valid** là điểm của checkpoint tốt nhất theo NDCG@10 valid (checkpoint được chọn theo chỉ số này nên valid hơi lạc quan). **Test** chỉ chấm cho base, LightGCN và Pop; các biến thể ablation chưa chấm test vì không biến thể nào được chọn thay base.
- Valid cao hơn test nhiều (0,09 so với 0,05) vì hai tập khác giai đoạn và khác số user; chỉ so các mô hình với nhau **trong cùng một tập**, không đọc số valid như dự báo cho test.

**Std theo mẫu là gì:** std đo các seed lệch nhau bao nhiêu quanh trung bình. Có hai cách chia: chia cho n (coi 3 seed là toàn bộ các seed có thể có) hoặc chia cho n−1 (coi 3 seed chỉ là một **mẫu** nhỏ lấy từ vô số seed có thể có). File này dùng cách **chia cho n−1 ("std theo mẫu")**, vì mẫu nhỏ hay cho độ lệch thấp hơn thực tế nên cách này an toàn hơn. Ví dụ valid NDCG@10 của base: 0,0915 / 0,0908 / 0,0892, trung bình 0,0905; chia cho 3 ra 0,00096, chia cho 2 ra **0,00118** (số được ghi). Với chỉ 3 seed, std là ước lượng thô, chỉ nên đọc là "cỡ độ lệch giữa các seed".

## 1. Bảng Valid (checkpoint tốt nhất theo NDCG@10 valid)

| Mô hình / run | Số seed | Recall@10 | Recall@20 | NDCG@10 | NDCG@20 | MRR@10 | MRR@20 |
|---|---|---|---|---|---|---|---|
| **LightKG base** | 3 | 0,0057 ± 0,0001 | 0,0106 ± 0,0004 | **0,0905 ± 0,0012** | 0,0843 ± 0,0007 | 0,1802 ± 0,0022 | 0,1889 ± 0,0023 |
| `kg_artist_only` | 3 | 0,0059 ± 0,0001 | 0,0105 ± 0,0002 | 0,0921 ± 0,0006 | 0,0849 ± 0,0003 | 0,1857 ± 0,0045 | 0,1941 ± 0,0038 |
| `kg_no_tag` | 3 | 0,0057 ± 0,0002 | 0,0105 ± 0,0003 | 0,0917 ± 0,0012 | 0,0845 ± 0,0007 | 0,1840 ± 0,0030 | 0,1920 ± 0,0026 |
| `kg_no_similar` | 3 | 0,0058 ± 0,0003 | 0,0105 ± 0,0003 | 0,0905 ± 0,0016 | 0,0841 ± 0,0007 | 0,1824 ± 0,0041 | 0,1907 ± 0,0035 |
| `layer3` | 3 | 0,0060 ± 0,0006 | 0,0106 ± 0,0008 | 0,0927 ± 0,0018 | 0,0852 ± 0,0012 | 0,1892 ± 0,0080 | 0,1974 ± 0,0080 |
| `item_loss=1e-6` | 3 | 0,0058 ± 0,0001 | 0,0102 ± 0,0002 | 0,0908 ± 0,0012 | 0,0840 ± 0,0012 | 0,1822 ± 0,0023 | 0,1909 ± 0,0018 |
| `learning_rate=1e-4` | 1 | 0,0052 | 0,0114 | 0,0921 | 0,0852 | 0,1826 | 0,1907 |
| `mess_dropout_rate=0.3` | 1 | 0,0057 | 0,0101 | 0,0889 | 0,0833 | 0,1774 | 0,1858 |
| LightGCN | 3 | 0,0062 ± 0,0003 | 0,0104 ± 0,0005 | 0,0845 ± 0,0001 | 0,0773 ± 0,0006 | 0,1679 ± 0,0028 | 0,1755 ± 0,0039 |
| Pop toàn train (đếm đúng) | không seed | 0,0020 | 0,0036 | 0,0431 | 0,0389 | 0,0933 | 0,0988 |
| Pop 20% tương tác cuối | không seed | 0,0041 | 0,0069 | 0,0676 | 0,0604 | 0,1413 | 0,1458 |
| Pop RecBole (đếm thiếu) | 3 | 0,0020 ± 0,0001 | 0,0035 ± 0,0003 | 0,0432 ± 0,0006 | 0,0391 ± 0,0002 | 0,0963 ± 0,0006 | 0,1020 ± 0,0012 |
| `full_base_s2020` | 1 | không có | không có | không có | không có | không có | không có |

## 2. Bảng Test (chấm một lần, checkpoint tốt nhất theo valid)

| Mô hình / run | Số seed | Recall@10 | Recall@20 | NDCG@10 | NDCG@20 | MRR@10 | MRR@20 |
|---|---|---|---|---|---|---|---|
| **LightKG base** | 3 | 0,0057 ± 0,0003 | 0,0094 ± 0,0003 | **0,0536 ± 0,0020** | 0,0516 ± 0,0012 | 0,1088 ± 0,0053 | 0,1167 ± 0,0054 |
| LightGCN | 3 | 0,0032 ± 0,0003 | 0,0062 ± 0,0003 | 0,0455 ± 0,0008 | 0,0437 ± 0,0013 | 0,0989 ± 0,0027 | 0,1069 ± 0,0028 |
| Pop toàn train (đếm đúng) | không seed | 0,0015 | 0,0027 | 0,0340 | 0,0295 | 0,0786 | 0,0825 |
| Pop 20% tương tác cuối | không seed | 0,0046 | 0,0065 | 0,0365 | 0,0330 | 0,0856 | 0,0891 |
| Pop RecBole (đếm thiếu) | 3 | 0,0016 ± 0,0001 | 0,0027 ± 0,0001 | 0,0341 ± 0,0010 | 0,0294 ± 0,0010 | 0,0792 ± 0,0054 | 0,0831 ± 0,0052 |

Các hàng ablation, `learning_rate=1e-4`, `mess_dropout_rate=0.3` và `full_base_s2020` không có test (không được chọn thay base, hoặc không có tập để chấm, xem mục 6).

## 3. Bảng cold (chỉ xếp hạng bài cold, D33)

Bài cold là bài ngoài danh mục huấn luyện nhưng có nghệ sĩ trong KG (36.222 bài; mỗi bài chỉ có một cạnh tới nghệ sĩ). Mỗi user xếp hạng **chỉ các bài cold**; positive là các bài cold user nghe lần đầu trong valid (650 user) hoặc test (652 user). Mô hình train chỉ trên train, nên đây là kết quả sạch. Baseline chỉ dùng dữ liệu train; hòa điểm phá ngẫu nhiên, lấy trung bình 5 lần. LightGCN không chấm được bài cold (không có embedding cho chúng), nên không có trong bảng.

**Valid:**

| Phương pháp | Số seed | Recall@10 | Recall@20 | NDCG@10 | NDCG@20 | MRR@10 | MRR@20 |
|---|---|---|---|---|---|---|---|
| Ngẫu nhiên | không seed | 0,0002 | 0,0005 | 0,0026 | 0,0026 | 0,0077 | 0,0091 |
| Độ phổ biến nghệ sĩ | không seed | 0,0001 | 0,0003 | 0,0021 | 0,0022 | 0,0042 | 0,0046 |
| Bài của nghệ sĩ user hay nghe | không seed | 0,0071 | 0,0133 | 0,0295 | 0,0300 | 0,0598 | 0,0641 |
| **LightKG base** | 3 | 0,0013 ± 0,0001 | 0,0026 ± 0,0003 | 0,0107 ± 0,0014 | 0,0104 ± 0,0010 | 0,0202 ± 0,0052 | 0,0216 ± 0,0056 |

**Test:**

| Phương pháp | Số seed | Recall@10 | Recall@20 | NDCG@10 | NDCG@20 | MRR@10 | MRR@20 |
|---|---|---|---|---|---|---|---|
| Ngẫu nhiên | không seed | 0,0002 | 0,0003 | 0,0022 | 0,0019 | 0,0061 | 0,0070 |
| Độ phổ biến nghệ sĩ | không seed | 0,0003 | 0,0005 | 0,0026 | 0,0024 | 0,0058 | 0,0062 |
| Bài của nghệ sĩ user hay nghe | không seed | 0,0059 | 0,0114 | 0,0285 | 0,0285 | 0,0524 | 0,0567 |
| **LightKG base** | 3 | 0,0019 ± 0,0013 | 0,0030 ± 0,0010 | 0,0113 ± 0,0047 | 0,0110 ± 0,0040 | 0,0188 ± 0,0057 | 0,0202 ± 0,0052 |

**Cách đọc:**
- LightKG xếp bài cold tốt hơn ngẫu nhiên khoảng 4 đến 5 lần (NDCG@10 test 0,0113 so với 0,0022), nhưng **kém luật đơn giản** "bài của nghệ sĩ user hay nghe" khoảng 2,5 lần (0,0285). Không nên viết rằng mô hình "dự đoán tốt" bài cold; chỉ nên viết là hơn ngẫu nhiên và độ phổ biến.
- Test của LightKG lệch nhiều giữa các seed (NDCG@10 0,0136 / 0,0144 / 0,0059), nên std lớn.
- Một bài cold chỉ có một cạnh tới nghệ sĩ và embedding riêng của nó gần như chưa học, nên điểm của nó chủ yếu phản ánh nghệ sĩ. Đây là nhận định từ số liệu, chưa kiểm chứng sâu hơn.
- **Hạn chế:** danh sách bài cold được chọn bằng thông tin giai đoạn đánh giá (bài có ≥ 2 user nghe sau `t1`), nên số tuyệt đối lạc quan; mọi phương pháp chịu như nhau nên so sánh vẫn công bằng. Chi tiết: `EXPERIMENT_LOG.md` mục 5.

### 3b. Bảng cold-item sau khi deploy (item-fold, D37, cùng bài/positive với mục 3 nhưng KG edge thêm *sau* khi train — xong 4 seed, 2026-12-08)

Trả lời câu hỏi mục 3 **không** đo được: cổng quyết định (`EXPERIMENT_LOG.md` mục 11) cho thấy bài cold ở mục 3 đã dịch khỏi random init ~45% mức dịch của bài warm trong lúc train, nên không đại diện cho "bài hoàn toàn mới sau khi deploy". Bảng này dùng **đúng 36.222 bài cold và đúng cặp valid/test** của mục 3, chỉ đổi: checkpoint train trên fold đã bỏ cạnh `performed_by` của các bài này (`data/processed/cold_item/fold_main/`), rồi phục hồi cạnh + suy luận một lần (`eval_cold_item_foldin.py`, cơ chế ở D37/`TASKS.md`).

| Phương pháp | Seed | NDCG@10 valid | NDCG@10 test | Trọng số quan hệ `performed_by` đã học |
|---|---|---|---|---|
| LightGCN, thêm hàng ngẫu nhiên lúc chấm (`lightgcn_random_pad`) | — (1 seed) | 0,0032 | 0,0029 | không áp dụng (không có KG) |
| LightKG, vá embedding + suy luận 1 lần (`lightkg_foldin_patch`) | 2020 | 0,0041 | 0,0032 | **≈ 0,0000** |
| LightKG, vá embedding + suy luận 1 lần (`lightkg_foldin_patch`) | 2021 | 0,0235 | 0,0297 | 10,136 |
| LightKG, vá embedding + suy luận 1 lần (`lightkg_foldin_patch`) | 2022 | 0,0224 | 0,0276 | 10,275 |
| LightKG, vá embedding + suy luận 1 lần (`lightkg_foldin_patch`) | 2023 | 0,0021 | 0,0015 | **≈ 0,0000** |
| *Trung bình ± std 4 seed (tham khảo, xem lý do không nên dùng dưới đây)* | — | *0,0130 ± 0,0115* | *0,0155 ± 0,0152* | — |

**Đã tìm nguyên nhân chính xác (agent con đã kiểm lại kỹ, sửa một nhận định sai ban đầu — xem `EXPERIMENT_LOG.md` mục 13):** bảng `relation_embedding` của LightKG có `2n-1` hàng: `n-1` hàng **thuận** (có tên trong vocab, vd `performed_by`) và `n-1` hàng **nghịch** (LightKG tự thêm, không có tên/token). Đọc đủ cả hai chiều cho thấy vấn đề **hẹp hơn** nhận định ban đầu: không phải "mọi trọng số quan hệ sụp về 0". `similar_to` và `[UI-Relation]` (quan hệ user-item) có hệ số **thuận nhỏ, nghịch lớn** ở **mọi** checkpoint (kể cả các checkpoint khỏe mạnh) — đây là hành vi bình thường của mô hình trên dữ liệu này, không phải dấu hiệu lỗi. Riêng `colditem_s2020` **và `colditem_s2023`** có hai điểm khác biệt thật: **`performed_by` chết cả hai chiều** (thuận ≈0 **và** nghịch ≈0 — trong khi `colditem_s2021/s2022` và mọi checkpoint khác đều có chiều thuận ~10,1–10,6) và `[UI-Relation]` chiều thuận cũng ≈0 (bất thường so với 5,3–8,35 ở các checkpoint khác), nhưng chiều **nghịch** của `[UI-Relation]` vẫn khỏe (16,08 ở s2020, 12,10 ở s2023 — nằm trong/trên mức 12,3–15,7 ở các checkpoint khác). Nghĩa là **lan truyền user-item vẫn hoạt động bình thường** qua chiều nghịch ở cả hai checkpoint hỏng (giải thích đúng vì sao NDCG warm vẫn bình thường — 0,089 và 0,088 — không phải suy biến thành MF thuần); chỉ riêng **`performed_by`** — đúng loại cạnh duy nhất nối bài cold tới đồ thị — thật sự chết hoàn toàn ở hai checkpoint này.

**Cập nhật quan trọng sau khi có seed 2023 (2026-12-08, chiều):** seed thứ 4 cũng rơi vào đúng lỗi này — tỉ lệ quan sát được nay là **2/4 seed (50%)**, không phải 1/3 (33%) như ghi lúc chỉ có 3 seed. Đây **không còn là hiện tượng hiếm gặp** mà có vẻ là một thất bại huấn luyện tương đối thường xuyên của riêng tham số `performed_by` trên fold này. 2/4 vẫn là mẫu nhỏ, chưa nói lên tỉ lệ thật chính xác, nhưng đủ để không còn coi đây là ngoại lệ bỏ qua được khi báo cáo cơ chế "thêm cạnh sau deploy, suy luận một lần".

**Đã loại trừ init xấu (seed 2020):** dựng lại đúng giá trị khởi tạo ban đầu (seed 200, giống `train.py`) cho shape của fold này — mọi giá trị ban đầu đều bình thường, nhỏ, không có gì bất thường (`performed_by` thuận khởi tạo ở −0,14, không gần 0 hơn checkpoint khác). Vậy đây là **sụp trong lúc train**, không phải khởi tạo xui; log loss theo epoch gần như giống nhau giữa các seed (không thấy dấu hiệu trong tổng loss), và không còn checkpoint epoch giữa để soi chi tiết hơn nếu không train lại.

**Giả thuyết khả tín nhất (chưa kiểm chứng thêm):** tín hiệu `performed_by` phần lớn trùng lặp với tín hiệu tương tác user-item cho mục tiêu warm ranking (khớp với phát hiện cũ của chính project ở mục 5: "KG tối thiểu ≈ KG đầy đủ" cho warm). Với `weight_decay` kéo các hệ số vô hướng ít dùng về 0 và không có gì ép buộc đối xứng giữa hai chiều, vùng tối ưu quanh các hệ số 1 chiều này khá "phẳng" — các seed khác nhau có thể hội tụ về các điểm tối ưu-ngang-nhau-cho-warm khác nhau, một số trong đó vô tình triệt tiêu hẳn `performed_by`. Tỉ lệ 2/4 (cao hơn dự đoán ban đầu) càng ủng hộ giả thuyết "vùng phẳng" hơn là "ngoại lệ hiếm". Có khả năng đây là đặc tính của cả bộ dữ liệu chính (không riêng item-fold); **chưa kiểm chứng trên dữ liệu chính**.

**Hệ quả cho báo cáo (ghi đủ cả 4 seed, không dùng trung bình ± std vì phân phối hai cực rõ rệt, không phải nhiễu quanh một giá trị trung tâm):** "thêm cạnh sau khi deploy, suy luận một lần, không train lại" có giúp được gì cho bài mới hay không phụ thuộc vào việc lần train đó có học được trọng số **`performed_by`** khác 0 hay không — một thất bại huấn luyện cô lập ở đúng quan hệ này xảy ra ở **2/4 seed quan sát được (50%)**, làm cơ chế vô dụng cho bài cold ở đúng các lần đó, dù NDCG warm vẫn hoàn toàn bình thường (**không phát hiện được** bằng cách chỉ nhìn NDCG warm — phải kiểm trực tiếp trọng số `performed_by`). Với tỉ lệ thất bại cao như vậy, **không nên tuyên bố cơ chế này đáng tin cậy** cho sản phẩm thật nếu không có bước kiểm tra trước. Gợi ý nếu triển khai thật: kiểm `|relation_embedding[performed_by]| > epsilon` (cả hai chiều) sau mỗi lần train, và nếu chết thì cân nhắc train lại với seed khác hoặc dùng fallback (ví dụ heuristic "bài của nghệ sĩ user hay nghe" ở mục 3, hiện vẫn mạnh hơn mọi kết quả LightKG đo được) trước khi tin cơ chế suy luận một lần cho bài mới.

File: `runs/lightkg/gpu/colditem_s{2020,2021,2022,2023}/cold_foldin_result.json`, `runs/lightgcn/lightgcn_s2020/cold_foldin_result.json`. Chi tiết, lệnh chẩn đoán trọng số: `EXPERIMENT_LOG.md` mục 13.

## 4. Bảng cold-user (fold-in BPR trên LightKG, một fold)

Hỏi "cold-item nghe thế nào" đã có mục 3; mục này là cho **cold-user**: user hoàn toàn không có tương tác trong dữ liệu train của mô hình. Fold `fold_2026` (`scripts/prepare_cold_user_fold.py --split-seed 2026 --holdout-frac 0.2`): từ 884 user của cohort eval (sau K-core), giữ ngẫu nhiên-phân tầng 177 user làm holdout, 707 user còn lại dùng để train một checkpoint LightKG **riêng** (`train_seed=2020`, cấu hình base không đổi, không dùng checkpoint `base_s2020` vì checkpoint đó đã học toàn bộ 884 user — xem `EXPERIMENT_LOG.md` mục 10). Catalog warm giữ đủ 64.662 item, coverage 100%. Vector của user holdout được tạo từ đúng K track đầu lộ ra (K ∈ {5,10,20}) bằng hai cách: trung bình embedding LightKG của K track (không tối ưu gì thêm), hoặc **BPR fold-in** (tối ưu riêng vector user bằng BPR trên K track, giữ cố định embedding LightKG đã train, hệ số L2 quét cùng K). So với Pop (từ 707 user còn lại) và artist affinity. Chọn K/L2 bằng valid, chấm test đúng một lần: **K=20, L2=1e-4**.

**Valid** (133 user có target; LightKG và LightGCN nay có 3 seed train (2020/2021/2022) trên cùng fold `fold_2026`, báo trung bình ± độ lệch chuẩn mẫu; K/L2 chọn riêng theo valid của từng seed, LightKG cả 3 seed chọn K=20):

| Phương pháp | NDCG@10 | Recall@10 | NDCG@20 | Recall@20 | MRR@10 |
|---|---|---|---|---|---|
| Pop, K=0 | 0,0450 | 0,0023 | 0,0428 | 0,0035 | 0,0863 |
| Artist affinity, K=20 | 0,0386 | 0,0017 | 0,0382 | 0,0032 | 0,0821 |
| LightKG, trung bình embedding, K=20 (3 seed) | 0,0670 ± 0,0015 | 0,0033 ± 0,0003 | 0,0635 ± 0,0013 | 0,0064 ± 0,0009 | 0,1275 ± 0,0026 |
| **LightKG, BPR fold-in, K=20 (chọn, 3 seed)** | **0,0796 ± 0,0027** | 0,0042 ± 0,0005 | 0,0697 ± 0,0015 | 0,0063 ± 0,0006 | 0,1516 ± 0,0042 |
| LightGCN, trung bình embedding, K=20 (1 seed) | 0,0156 | 0,0005 | 0,0165 | 0,0013 | 0,0336 |
| **LightGCN, BPR fold-in, K=20, L2=1 (chọn, 1 seed)** | **0,0677** | 0,0024 | 0,0617 | 0,0041 | 0,1482 |

**Test** (134 user có target, cấu hình cố định theo valid của từng seed, chấm một lần):

| Phương pháp | NDCG@10 | Recall@10 | NDCG@20 | Recall@20 | MRR@10 |
|---|---|---|---|---|---|
| Pop, K=0 | 0,0336 | 0,0017 | 0,0288 | 0,0036 | 0,0691 |
| Artist affinity, K=20 | 0,0280 | 0,0023 | 0,0274 | 0,0045 | 0,0543 |
| LightKG, trung bình embedding, K=20 (3 seed) | 0,0434 ± 0,0035 | 0,0038 ± 0,0003 | 0,0426 ± 0,0017 | 0,0063 ± 0,0001 | 0,1015 ± 0,0087 |
| **LightKG, BPR fold-in, K=20 (chọn, 3 seed)** | **0,0461 ± 0,0018** | 0,0049 ± 0,0009 | 0,0447 ± 0,0038 | 0,0076 ± 0,0008 | 0,0955 ± 0,0097 |
| LightGCN, trung bình embedding, K=20 (1 seed) | 0,0099 | 0,0017 | 0,0093 | 0,0022 | 0,0251 |
| **LightGCN, BPR fold-in, K=20, L2=1 (chọn, 1 seed)** | **0,0528** | 0,0048 | 0,0460 | 0,0075 | 0,1065 |

**Pop 20% tương tác cuối trên cùng fold** (`experiments/cold_user_recent_pop.py`, chạy local không cần GPU, cùng user, cùng ứng viên, cùng protocol P2; script này tính lại Pop toàn train ra 0,0451 / 0,0337, lệch bảng trên tối đa 0,0004 ở mọi chỉ số):

| Split | NDCG@10 | Recall@10 | NDCG@20 | Recall@20 | MRR@10 |
|---|---|---|---|---|---|
| Valid | 0,0728 | 0,0040 | 0,0623 | 0,0059 | 0,1488 |
| Test | 0,0370 | 0,0031 | 0,0326 | 0,0056 | 0,0898 |

So với Pop này, LightKG BPR fold-in (K=20) chỉ hơn ~9% trên valid và ~25% trên test; trung bình embedding và LightGCN fold-in thấp hơn Pop 20% trên valid.

**Cách đọc:**
- **Cập nhật 2026-12-08: đã có đủ 3 seed train (2020/2021/2022) cho LightKG trên fold `fold_2026`** (trước đó chỉ có seed 2020). Cả 3 seed đều chọn K=20 trên valid (L2 khác nhau: 1e-4, 1e-4, 0,1 — xem `EXPERIMENT_LOG.md` mục 10.3/10.6), Trên valid, cả 3 seed đều xếp theo thứ tự fold-in > trung bình embedding > Pop toàn train > artist affinity. Trên test, **seed 2021 đảo thứ tự hai cách tạo vector** (trung bình embedding 0,0469 > fold-in 0,0444), nên chưa thể khẳng định fold-in tốt hơn trung bình embedding trên test; riêng việc fold-in hơn Pop thì đúng ở cả 3 seed, không phải do may một seed. NDCG@10 fold-in valid 0,0796 ± 0,0027 so với Pop 0,0450 (~1,8 lần); test 0,0461 ± 0,0018 so với Pop 0,0336 (~1,4 lần, độ lệch chuẩn giữa seed 0,0018 không nhỏ so với độ chênh 0,0125, nên biên an toàn hẹp hơn ở test).
- NDCG@10 (fold-in, seed 2020, L2=1e-4) tăng đơn điệu theo K: 0,0604 (K=5) → 0,0716 (K=10) → 0,0826 (K=20) trên valid. L2 ảnh hưởng vừa phải ở K=20: NDCG@10 valid dao động trong khoảng 0,07–0,083 tùy L2 và seed, không đơn điệu theo L2.
- **LightGCN fold-in (baseline mới, 2026-12-08, cùng fold, seed 2020, `eval_cold_user_lightkg.py` đã tổng quát hóa để đọc embedding LightGCN — xem `EXPERIMENT_LOG.md` mục 12):** trên valid, LightGCN fold-in (0,0677) thua rõ LightKG fold-in cùng seed 2020 (0,0826, chênh ~22%) và cả trung bình 3-seed (0,0796) — vì đây là cùng fold/evaluator/protocol, chỉ khác mô hình, nên chênh lệch này là bằng chứng cho "KG tự nó đóng góp thêm, không chỉ nhờ có mạng lan truyền GNN nói chung". "Trung bình embedding" (không tối ưu gì) của LightGCN cũng thấp hơn nhiều so với LightKG (0,0156 so với 0,0670–0,0687) — embedding thô của LightGCN ít hữu ích hơn để fold-in nếu không fit BPR. LightGCN mới có 1 seed (giới hạn thời gian).
- **Quan sát bất thường (ghi lại, chưa giải thích được):** trên **test**, LightGCN fold-in seed 2020 (0,0528) nhích hơn LightKG fold-in cùng seed (0,0479) và hơn cả trung bình 3-seed của LightKG (0,0461), ngược với xếp hạng trên valid. Chỉ có 134 user test và LightGCN mới 1 seed, nên đây nhiều khả năng là nhiễu mẫu nhỏ chứ không phải LightGCN thật sự tốt hơn trên dữ liệu mới; không nên dùng con số test này để đảo kết luận "KG giúp" đã rút ra từ valid (đúng quy ước "chọn/so sánh bằng valid, test chỉ để báo cáo"). Cần thêm seed LightGCN hoặc fold khác để biết đây là nhiễu hay hiệu ứng thật.
- **Không so được với bảng baseline cũ** (`docs/cold_start/COLD_USER_BASELINE_LEGACY.md`, cùng 177 user holdout và `split_seed=2026` nhưng chấm bằng `eval_cold_user.py`): bảng đó chỉ loại đúng K track trong hồ sơ khỏi candidate (protocol P1); bảng này (`eval_cold_user_lightkg.py`) loại **toàn bộ** lịch sử holdout trước thời điểm target (protocol P2, hệ quả là Pop K=0 test đổi từ 0,0145 ở P1 lên 0,0336 ở P2 dù cùng fold). Baseline Pop/artist affinity trong bảng này được tính lại dưới P2 để so công bằng với LightKG fold-in; không trộn số của hai bảng.
- **Còn lại một fold duy nhất (`split_seed=2026`) cho mọi mô hình, và LightGCN mới một seed.** Seed noise cho LightKG đã đo được (xem trên); vẫn chưa tách được "hiệu ứng thật của fold này" khỏi "fold này tình cờ dễ/khó" — cần ít nhất một fold khác (`split_seed` 2027/2028) trước khi viết "LightKG xử lý được cold-user" như kết luận tổng quát (chỉ riêng fold `fold_2026`, qua 3 seed, là kết luận chắc). Chi tiết đầy đủ, lệnh chạy và giới hạn: `EXPERIMENT_LOG.md` mục 10, 12, `COLD_USER_GUIDE.md` mục 10.

## 5. Kết luận cho các ablation: quy tắc và kết quả

**Vấn đề:** chạy lại *cùng một cấu hình* với seed khác thì NDCG@10 valid vẫn lệch khoảng 0,0012. Một biến thể hơn base 0,001 có thể chỉ là may rủi của seed.

**Cách làm:** với mỗi seed, lấy NDCG@10 valid của biến thể trừ NDCG@10 valid của base *cùng seed* (cùng seed thì khởi tạo giống nhau, nên phép trừ loại bớt một phần nhiễu). Có 3 hiệu; lấy trung bình và làm kiểm định t theo cặp (ngưỡng 5%, 2 bậc tự do: |t| phải từ 4,30 trở lên).

**Quy tắc:** chỉ khi |t| ≥ 4,30 *và* trung bình hiệu ≥ 0,003 mới kết luận "hơn" (hoặc "kém"); còn lại ghi **"chưa phân biệt được"** và giữ base (đơn giản hơn, đã được kiểm chứng nhiều hơn).

**Ngưỡng thực tế:** mức hiệu trung bình tối thiểu để |t| ≥ 4,30 là 4,30 × std(hiệu) / √3. Std của hiệu đo được ở các biến thể là 0,0005 đến 0,0025 (gộp lại ≈ 0,0017), tức cần hiệu trung bình khoảng **0,004**; 0,003 chỉ là sàn tối thiểu thêm vào. Không biến thể nào gần ngưỡng.

| Biến thể | Hiệu so với base, seed 2020 / 2021 / 2022 | Trung bình hiệu | Std mẫu của hiệu | t | Kết luận |
|---|---|---|---|---|---|
| `kg_artist_only` | +0,0003 / +0,0019 / +0,0025 | +0,0016 | 0,0011 | +2,39 | chưa phân biệt được |
| `kg_no_tag` | +0,0002 / −0,0003 / +0,0037 | +0,0012 | 0,0022 | +0,95 | chưa phân biệt được |
| `kg_no_similar` | +0,0006 / −0,0003 / −0,0002 | +0,0000 | 0,0005 | +0,12 | chưa phân biệt được |
| `layer3` | +0,0019 / −0,0001 / +0,0048 | +0,0022 | 0,0025 | +1,55 | chưa phân biệt được |
| `item_loss=1e-6` (tune cũ) | +0,0006 / −0,0011 / +0,0014 | +0,0003 | 0,0013 | +0,41 | chưa phân biệt được |

**Kết quả:** không biến thể nào hơn hay kém base một cách phân biệt được. Quan sát (không kiểm chứng nguyên nhân): bốn biến thể ablation đều có trung bình ≥ base (0,0905 đến 0,0927), nên xu hướng nhỏ nghiêng về "bỏ bớt KG không hại"; nhưng với 3 seed không đủ để nói chúng *tốt hơn*. Điều đáng ghi cho báo cáo là **KG tối thiểu (chỉ có nghệ sĩ) ngang với KG đầy đủ**: tag và nghệ sĩ giống nhau không thêm được gì đo được ở thiết lập này. **Chốt: giữ base làm cấu hình triển khai.**

## 6. Giải thích từng hàng

**LightKG base.** Cấu hình mẫu của bài báo LightKG chạy trên dữ liệu của ta, không tune: 2 lớp lan truyền (`layer=2`), embedding 64, learning rate 0,0005, `weight_decay` 5e-5, loss tương phản bật, KG đầy đủ 5 quan hệ (140.142 bộ ba), dừng sớm 8 epoch (`stopping_step=8`). Chọn làm cấu hình triển khai vì không cấu hình nào khác thắng nó rõ ràng (mục 5 ở trên), và đã có đủ 3 seed cả valid lẫn test. Chi tiết cấu hình: `EXPERIMENT_LOG.md` mục 1.

**Ablation (bỏ hoặc đổi một phần so với base; mọi thứ khác giữ nguyên, `stopping_step=8`, 3 seed):**
- **`kg_artist_only`:** KG chỉ giữ quan hệ `performed_by` (bài → nghệ sĩ, 100.884 bộ ba). Câu hỏi: mức KG tối thiểu có đủ không?
- **`kg_no_tag`:** bỏ 3 quan hệ tag (còn `performed_by` và `similar_to`, 124.722 bộ ba). Câu hỏi: tag có giúp không?
- **`kg_no_similar`:** bỏ `similar_to` (nghệ sĩ giống nhau; còn `performed_by` và tag, 116.304 bộ ba). Câu hỏi: quan hệ giống nhau có giúp không?
- **`layer3`:** KG đầy đủ như base nhưng lan truyền 3 lớp thay vì 2 (user → bài → nghệ sĩ → bài cùng nghệ sĩ). Câu hỏi: đi xa hơn một bước khai thác KG tốt hơn không? (không phải ablation KG mà là đổi độ sâu).

**Các cấu hình tune cũ (đổi một tham số so với base):** `item_loss=1e-6` (nhân 10 hệ số loss tương phản của item; 3 seed), `learning_rate=1e-4` (học chậm hơn; chỉ 1 seed, đỉnh ở epoch 20 thay vì epoch 2), `mess_dropout_rate=0.3` (dropout lớn hơn; 1 seed). Mục đích: xem có chỉnh nhẹ nào hơn base không; không cái nào hơn (`EXPERIMENT_LOG.md` mục 2). Các cấu hình đã sập khi thử (`weight_decay=5e-4`, `--no-ssl`) không có trong bảng, xem `EXPERIMENT_LOG.md` mục 6.

**LightGCN.** Mô hình nền: cùng kiến trúc lan truyền đồ thị nhưng **không có KG và không có loss tương phản**, chỉ dùng tương tác user–bài. Dùng để xem KG và loss của LightKG đem lại bao nhiêu. Lưu ý bắt buộc: LightGCN **không cùng điều chuẩn** với LightKG (`weight_decay` 0 và `reg_weight` 1e-5 theo mặc định RecBole, vì `weight_decay` 5e-5 làm nó không học, `EXPERIMENT_LOG.md` mục 6.1), nên phần chênh có thể một phần do điều chuẩn, không chỉ do KG. LightGCN không được tune.

**Pop.** Mô hình không học: đề xuất những bài được nghe nhiều nhất, cho mọi user giống nhau. Là mức sàn để xem mô hình có hơn "cứ đề xuất bài phổ biến" không. Ba cách tính: *toàn train (đếm đúng)* và *20% tương tác cuối* là bản dùng trong báo cáo (script `experiments/pop_baselines.py`, không seed nên một giá trị); *RecBole* là Pop có sẵn trong RecBole chạy 3 seed, **đếm thiếu một chút** (`EXPERIMENT_LOG.md` mục 3), chỉ để đối chiếu; "std" của nó là nhiễu của cách đếm, không phải nhiễu huấn luyện.

**Ba baseline trong bảng cold.** *Ngẫu nhiên*: xếp bài cold bất kỳ. *Độ phổ biến nghệ sĩ*: bài của nghệ sĩ có nhiều lượt nghe trong train lên trước, giống nhau cho mọi user. *Bài của nghệ sĩ user hay nghe*: với mỗi user, bài của nghệ sĩ mà user đã nghe nhiều trong train lên trước. Luật cuối không cần mô hình, và là thước đo LightKG cần vượt.

**`full_base_s2020`.** Không phải thí nghiệm so sánh mà là **mô hình triển khai**: cấu hình base huấn luyện trên *toàn bộ dữ liệu* (train + valid + test, `lastfm1k_full`, 2.165.206 dòng), đúng 3 epoch cố định (đổi từ epoch tốt nhất của base, `EXPERIMENT_LOG.md` mục 8). Không có metric: không còn tập nào chưa thấy để chấm (chấm trên test sẽ cho số cao giả vì mô hình đã học test), nên chất lượng của nó dựa vào số test của base ở bảng 2. Đã kiểm tra: chạy trọn 3 epoch, loss giảm đều (BPR 0,530 → 0,237 → 0,154), có checkpoint và `id_mappings.json` trong `runs/lightkg/gpu/full_base_s2020/checkpoints/`.

**Giới hạn cần ghi trong báo cáo:** mỗi cấu hình chỉ 3 seed; run lớp 3 và các biến thể đều đỉnh sớm (epoch 2–6) nên NDCG@10 valid là điểm cực đại trên ít epoch nhiễu; ablation chỉ có valid; run `learning_rate=1e-4` dài hơn nhiều nên có lợi thế chọn "tốt nhất" so với run ngắn (`EXPERIMENT_LOG.md` mục 2).
