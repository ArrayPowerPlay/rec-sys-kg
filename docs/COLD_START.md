# Cold-start: cold-item và cold-user

Tài liệu này ghi hai protocol cold-start đang có trong repo và cách web demo đang xử lý (mục 4). Cold-item có kết quả LightKG và baseline; cold-user hiện có user-disjoint baseline, chưa có kết quả LightKG.

## 1. Cold-item

### Định nghĩa và kết quả hiện có

Cold-item là track không thuộc catalog huấn luyện nhưng nghệ sĩ đã có trong KG. Danh sách candidate cold hiện có 36.222 track. Cách đo `eval_cold.py` xếp hạng trong nhóm cold; trên test LightKG đạt NDCG@10 0,0113, còn heuristic `user_artist_affinity` đạt 0,0285. LightKG hơn random nhưng heuristic nghệ sĩ mạnh hơn.

### Hai câu hỏi khác nhau

- `eval_cold_hybrid.py` xếp hạng **chỉ các track cold**; trộn sở thích user-artist, artist similarity, popularity và LightKG. Dùng nó để chọn cold track nào nên đứng trước track cold khác.
- `eval_joint.py` xếp hạng **warm và cold chung**; dùng nó để xem cold boost có đưa thêm track cold vào top-K toàn hệ thống hay làm giảm chất lượng tổng thể không.

Chọn tham số bằng valid. Chạy test sau khi đã chốt. Cold candidate pool theo D12 được xác định từ giai đoạn đánh giá (ít nhất hai user nghe sau t1), nên ghi rõ đây là hạn chế của phép đo.

## 2. Cold-user

### Bài toán

Trong dataset hiện tại, user thuộc tập eval đã có lịch sử train do K-core yêu cầu tối thiểu 20 item. Vì thế kết quả LightKG chuẩn không đánh giá user mới. Mô hình hiện không có embedding cá nhân hóa cho một user chưa từng xuất hiện trong quá trình train.

### Protocol baseline user-disjoint

`src/rec_sys_kg/lightkg/eval_cold_user.py` mô phỏng user mới theo cách sau:

1. Chọn ngẫu nhiên cố định 20% user trong tập train làm holdout (`seed=2026`). Không dùng tương tác của họ để đếm popularity hoặc tạo catalog fold.
2. Catalog candidate chỉ gồm item có tương tác từ các user còn lại trong train.
3. Giữ valid/test của user holdout làm target, chỉ tính target item có trong catalog fold. Hiện coverage là 100% trên dữ liệu chạy.
4. Với K=0, không có hồ sơ user: dùng Pop từ train của các user còn lại.
5. Với K=5/10/20, lộ đúng K track đầu tiên của user có mặt trong fold catalog; xếp hạng track catalog theo số track trong profile cùng nghệ sĩ. Ở test, profile được lấy từ lịch sử trước thời điểm test. Đây là heuristic, không phải LightKG.

Chạy validation:

```bash
python -m rec_sys_kg.lightkg.eval_cold_user --split valid
```

Sau khi chọn kịch bản profile bằng valid, chạy test một lần. Ví dụ valid gợi ý K=20:

```bash
python -m rec_sys_kg.lightkg.eval_cold_user --split test --profile-sizes 20
```

### Kết quả của fold hiện tại

Holdout 20% = 177 user, seed 2026; mỗi kết quả là trung bình 5 lần phá hòa. Candidate catalog có 64.662 item.

| Split | Phương pháp | User có target | NDCG@10 | Recall@10 | NDCG@20 | Recall@20 |
|---|---|---:|---:|---:|---:|---:|
| Valid | Pop, K=0 | 142 | 0,0234 | 0,0014 | 0,0203 | 0,0019 |
| Valid | Artist affinity, K=5 | 142 | 0,0217 | 0,0011 | 0,0206 | 0,0021 |
| Valid | Artist affinity, K=10 | 142 | 0,0216 | 0,0013 | 0,0212 | 0,0022 |
| **Valid** | **Artist affinity, K=20** | **142** | **0,0295** | **0,0015** | **0,0277** | **0,0025** |
| Test | Pop, K=0 | 135 | **0,0145** | 0,0007 | **0,0123** | 0,0010 |
| Test | Artist affinity, K=20 (chọn theo valid) | 135 | 0,0102 | **0,0033** | 0,0112 | **0,0051** |

### Diễn giải và giới hạn

- Với K=0, Pop là fallback rõ ràng vì không có tín hiệu cá nhân hóa.
- K=20 artist affinity tăng Recall trên test (0,0033 so với 0,0007), nhưng giảm NDCG@10 (0,0102 so với 0,0145). Nó tìm thấy nhiều positive hơn nhưng xếp chúng thấp hơn; không thể nói heuristic này tốt hơn Pop trên mọi chỉ số.
- K=5/10 không cải thiện NDCG@10 validation so với Pop. Chỉ K=20 được chọn để báo cáo test, dựa trên valid.
- Phép đo là một random holdout fold, chưa lặp nhiều seed user split; kết luận có độ bất định cao.
- Đây chỉ là heuristic dựa trên nghệ sĩ, **không phải** đánh giá cold-user của LightKG. Để đo LightKG inductive cần train lại bỏ hẳn user holdout, sau đó định nghĩa cách tạo user vector từ K track profile (ví dụ trung bình embedding các item profile) và đánh giá trên cùng protocol. Checkpoint base hiện tại không dùng được vì đã train trên các user holdout.

## 3. Khuyến nghị triển khai hiện tại

- User mới chưa có profile: Pop toàn cục.
- Sau khi user cung cấp lịch sử: có thể thử artist affinity như một tín hiệu phụ; trên fold này nó tăng recall nhưng chưa tăng NDCG test.
- Không tuyên bố LightKG đã giải quyết cold-user cho tới khi có fold-specific checkpoint và đánh giá inductive.

## 4. Web demo đang xử lý cold-start thế nào

Mục này mô tả **code đang chạy** ở `web/backend/app/recommender.py` (nhánh `web-demo`), đối chiếu với số đo ở mục 1–2 và chính sách đề xuất ở `COLD_USER_GUIDE.md` mục 8. Cách dựng dữ liệu cho web: `web/README.md`.

Web không chạy PyTorch: `scripts/09_export_vectors.py` xuất vector user và vector bài sau lan truyền của một checkpoint LightKG, web chấm `điểm = vector user · vector bài`. Từ 2026-12-08 web dùng checkpoint triển khai **`full_base_s2020`** (D24: train trên toàn bộ dữ liệu, 980 user, 80.901 bài có vector), cùng bộ `data/processed` của server. Trước đó dùng `base_s2020` (train-only, 884 user, 64.662 bài).

### 4.1 Cold-user

| Tình huống | Web làm gì | Cơ sở |
|---|---|---|
| Vừa đăng ký, chưa thích gì | Pop: bài có nhiều người nghe nhất (đếm trên toàn bộ dữ liệu full) | Khớp khuyến nghị mục 3 |
| Màn hình chọn sở thích | 30 **thể loại** (tag có nhiều nghệ sĩ nhất) và 48 nghệ sĩ phổ biến (tối đa 3 nghệ sĩ cùng tag đầu tiên); hoặc tìm kiếm rồi bấm thích | Theo guide mục 8 (hỏi nghệ sĩ hoặc thể loại); chưa đo |
| Đã thích 1–4 mục | **Luật nghệ sĩ** (guide mục 8, nhánh 2): bài phổ biến của nghệ sĩ đã thích, nghệ sĩ của bài đã thích và 3 nghệ sĩ phổ biến nhất của mỗi thể loại đã chọn → nghệ sĩ nối qua `similar_to` → 30 nghệ sĩ chung nhiều tag nhất → Pop lấp phần còn thiếu. Không dùng mô hình | Theo guide; chưa đo (baseline gần nhất là artist affinity ở mục 2) |
| Đã thích từ 5 mục | **Fold-in trung bình:** vector user = trung bình vector LightKG của các mục đã thích; một nghệ sĩ = trung bình vector của 5 bài phổ biến nhất của họ; một thể loại = trung bình bài của 3 nghệ sĩ phổ biến nhất; mỗi mục thích tính một lần | **Chưa đo.** Đúng biến thể "trung bình embedding" của `eval_cold_user_lightkg.py` (guide mục 10), chưa chạy |
| Tài khoản đóng vai user Last.fm, thích thêm | Trộn vector đã train và vector fold-in, trọng số phần thích = n / (n + 10) | Hằng số chọn tay, chưa đo |

Ở mọi trường hợp: bỏ bài đã nghe và đã thích (bài toán khám phá, D3); tối đa 2 bài mỗi nghệ sĩ; gợi ý đổi ngay khi bấm thích, không train lại. Mỗi gợi ý kèm một dòng giải thích lấy từ đường nối trong KG (cùng nghệ sĩ → `similar_to` → chung tag); dòng này **không phải** lý do mô hình tính ra.

### 4.2 Cold-item

- Danh sách gợi ý chính **chỉ có bài có vector** (bài warm của checkpoint). Bài cold không được xuất vector.
- Mục riêng **"Bài khác từ nghệ sĩ của bạn"** dùng **luật**, không dùng mô hình: lấy nghệ sĩ trong hồ sơ (nghệ sĩ đã thích, nghệ sĩ của bài đã thích, rồi 30 nghệ sĩ có nhiều lượt nghe nhất nếu là user Last.fm), lần lượt lấy tối đa 2 bài cold mỗi nghệ sĩ, tổng 10 bài. Tập bài cold là 40.609 bài cold của bản full (D36).
- Cơ sở: trên bảng cold (mục 1), luật nghệ sĩ đạt NDCG@10 test 0,0285, LightKG 0,0113.
- Bài cold vẫn tìm, xem và thích được; trang của nó không có "bài tương tự" (cần vector).

### 4.3 Vấn đề đã biết

| # | Vấn đề | Hậu quả |
|---|---|---|
| P1 | **Đã hết từ 2026-12-08 (web dùng `full_base_s2020`).** Trước đó: ~16,2 nghìn bài có người nghe sau `t1` (80.901 bài của bản full trừ 64.662 bài có vector) không có vector, mà catalog cũng không coi là cold | Chỉ được gợi ý qua luật nghệ sĩ (dưới 5 lượt thích); với fold-in và user Last.fm thì không bao giờ |
| P2 | Fold-in trung bình chưa có số đo; tài liệu này và `COLD_USER_GUIDE.md` 8.2 cấm nói LightKG giải quyết cold-user | Phần người dùng mới chỉ được báo cáo là heuristic |
| P3 | Thích bài không có vector (bài cold hoặc bài ở P1) không đóng góp vào vector user, chỉ đóng góp nghệ sĩ | Dưới 5 lượt thích: không sao, luật dùng nghệ sĩ của bài. Từ 5 lượt thích mà không mục nào có vector: quay về luật nghệ sĩ |
| P4 | Bài cold cùng một nghệ sĩ xếp theo ID, gần như tùy ý | Bài cold đưa ra là mẫu bất kỳ trong các bài của nghệ sĩ |
| P5 | Luật nghệ sĩ trên web khác bản đã đo: web xếp nghệ sĩ theo lượt thích rồi tổng lượt nghe; `eval_cold.py` dùng số bài train của user với nghệ sĩ, phá hòa bằng độ phổ biến nghệ sĩ | Số 0,0285 chỉ gần đúng cho web |
| P6 | Pop của web đếm trên toàn bộ dữ liệu; chưa chọn giữa Pop toàn bộ và Pop 20% gần nhất bằng valid (`COLD_USER_GUIDE.md` 8.1) | Có thể chưa phải fallback tốt nhất |
| P7 | Nghệ sĩ không có trong KG thì bài của họ không có trong catalog | Không gợi ý được, đúng phạm vi của D12/D36 |
| P8 | Các hằng số (ngưỡng 5 lượt thích để chuyển sang fold-in, 5 bài mỗi nghệ sĩ và 3 nghệ sĩ mỗi thể loại khi fold-in, n / (n + 10), tối đa 2 bài mỗi nghệ sĩ) chọn tay | Chưa tối ưu, không nên trích như kết quả |
| P9 | Khi qua ngưỡng 5, danh sách đổi hẳn từ luật sang mô hình; trung bình vector làm mất sở thích thiểu số. Chạy thử: thích thể loại jazz + Radiohead thì luật đưa Amy Winehouse, Norah Jones; thêm Muse, The Beatles, Coldplay thì fold-in chỉ còn rock, jazz biến mất | Gợi ý "nhảy" khi người dùng thích mục thứ 5; người có gu đa dạng bị kéo về gu chiếm đa số |
| P10 | Chưa có nhánh "nhập lịch sử nghe có sẵn" của guide mục 8 (chỉ có đóng vai user Last.fm) | Thiếu so với chính sách đề xuất |

### 4.4 Đề xuất, theo thứ tự ưu tiên

1. **[Đã làm 2026-12-08]** **Dùng checkpoint `full_base_s2020`** (cần `.pth`, `id_mappings.json` và đúng thư mục `lastfm1k_full` đã train). Giải quyết P1, tăng lên 980 user và 80.901 bài có vector, đúng D24. Chỉ cần chạy lại script 09 và 08.
2. ~~Sửa nhanh P1 và P3~~: đã làm một phần khi thêm giai đoạn luật nghệ sĩ (luật lấy mọi bài có người nghe, không cần vector; bài không có vector vẫn góp nghệ sĩ). Phần còn lại của P1 hết khi làm đề xuất 1.
3. **Chạy fold cold-user trên GPU** theo `COLD_USER_GUIDE.md` 10.4, so trên valid ba cách theo từng K: fold-in trung bình, BPR fold-in, luật nghệ sĩ (có phá hòa bằng độ phổ biến, mục 9 của guide). Kết quả quyết định **ngưỡng chuyển** từ luật sang mô hình (hiện là 5, P8) và có nên chuyển hay không. Đổi trong `Recommender.user_vector` và hằng `FOLD_IN_MIN_LIKES`. Giải quyết P2 và một phần P8.
4. **Giảm P9 nếu số đo ủng hộ:** thay vì đổi hẳn ở ngưỡng, trộn điểm luật và điểm fold-in với trọng số tăng dần theo số lượt thích; hoặc tạo một vector cho mỗi nhóm sở thích rồi xen kẽ kết quả. Chỉ làm sau đề xuất 3.
5. **Chạy `eval_cold_hybrid.py`** trên valid. Nếu bản trộn hơn luật nghệ sĩ thì dùng nó cho mục bài cold. Rẻ hơn nữa: xuất thêm vector LightKG của bài cold (checkpoint có sẵn) và dùng điểm LightKG để xếp **bên trong** mỗi nghệ sĩ, thay cho thứ tự ID (P4); cần đo trước khi tuyên bố tốt hơn. Đồng thời sửa P5 để luật trên web giống bản đã đo.
6. **Chọn loại Pop bằng valid** (P6), dùng `experiments/pop_baselines.py`.
7. **Chỉ trộn bài cold vào danh sách chính** nếu `eval_joint.py` cho thấy không làm giảm chất lượng tổng; trước đó giữ mục riêng như hiện tại.

### 4.5 Cách viết trong báo cáo

- Được nói: web phục vụ được người dùng mới theo chính sách của guide mục 8 (Pop → luật nghệ sĩ/thể loại → fold-in khi đủ lượt thích) và bài cold (luật nghệ sĩ, mục riêng); bài cold được gợi ý bằng luật vì luật hơn LightKG trên bảng cold.
- Không được nói: LightKG giải quyết cold-user; fold-in có hiệu năng X (chưa đo); dòng giải thích là lý do mô hình đưa ra gợi ý.
- Ghi rõ checkpoint web đang dùng (`base_s2020` hay `full_base_s2020`).
