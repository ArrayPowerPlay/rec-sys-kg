# Cold-item: hai tình huống, cách đánh giá và kết quả

Tài liệu này gom toàn bộ cold-item (khác cold-user, xem `COLD_USER_GUIDE.md`) vào một chỗ: định
nghĩa, hai tình huống thực tế khác nhau, script đánh giá của mỗi tình huống, kết quả hiện có và
cách đọc. Số liệu gốc luôn ở `docs/results/EXPERIMENT_RESULTS.md` (mục 3, 3b) và
`docs/results/EXPERIMENT_LOG.md` (mục 5, 11, 13); tài liệu này không lặp lại số mà chỉ trỏ vào,
trừ khi cần để giải thích cách đọc.

## 1. Tóm tắt nhanh

- **Cold-item** = track **ngoài** catalog huấn luyện (không có interaction nào trong train) nhưng
  **nghệ sĩ đã biết** trong KG (D6/D12). Không nhầm với cold-user (user chưa từng tương tác).
- Có **hai tình huống khác nhau**, dễ lẫn vào nhau nếu không đọc kỹ:
  - **(A) Bài cold đã có cạnh KG lúc train** (D12/D26) — tình huống đã đo từ đầu, bảng ở
    `EXPERIMENT_RESULTS.md` mục 3. Đây **không** đại diện cho "bài hoàn toàn mới ra sau khi
    deploy" (xem lý do ở mục 3 dưới).
  - **(B) Bài hoàn toàn mới ra sau khi deploy**, chưa từng có mặt trong đồ thị lúc train, chỉ
    được thêm cạnh + suy luận một lần (D37, 2026-12-08) — bảng ở `EXPERIMENT_RESULTS.md` mục 3b.
- Kết quả (A): LightKG hơn ngẫu nhiên/độ phổ biến nghệ sĩ nhưng **thua** luật đơn giản "bài của
  nghệ sĩ user hay nghe".
- Kết quả (B): dao động mạnh theo seed — 2/4 seed tốt hơn cả (A), **2/4 seed (50%) gần như vô
  dụng** vì một lần train hỏng cụ thể một trọng số quan hệ (`performed_by`) — tỉ lệ cao, không
  phải lỗi hiếm gặp. Đây là hạn chế thật của cơ chế, không phải lỗi thiết kế. Xem mục 4.5.

## 2. Vì sao phải tách hai tình huống

Sản phẩm thật (D23/D26) phải gợi ý được cả hai loại bài mới: bài mới của nghệ sĩ cũ xuất hiện
ngay khi xây KG (được crawl một lần, D12) và bài hoàn toàn mới ra **sau khi** mô hình đã train và
deploy (không nằm trong lần crawl/build KG nào). Ban đầu cả hai bị đo chung bằng một bảng (tình
huống A), tới khi làm "cổng quyết định" (2026-12-08, `EXPERIMENT_LOG.md` mục 11) mới phát hiện
đây là một giả định sai: bài cold ở tình huống A **có nhận gradient gián tiếp qua nghệ sĩ trong
suốt quá trình train** (embedding riêng của nó dịch khỏi random init trung bình bằng 45% mức dịch
của bài warm, độ lệch chuẩn tăng ~11 lần) — khác hẳn một bài chỉ được thêm **sau khi** train xong,
không có đợt gradient nào. Vì vậy tình huống B cần fold và cách đo riêng (D37), không dùng lại
số của tình huống A.

## 3. Tình huống A: bài cold đã có cạnh KG lúc train (D12/D26)

**Định nghĩa candidate:** track của nghệ sĩ đã có trong catalog train, được **≥ 2 user của tập
eval nghe lần đầu sau t1** (D12); hiện có 36.222 track (`data/processed/lastfm1k/cold_tracks.tsv`).
Positive lấy từ `cold_eval_pairs.tsv` (D33, phương án B: bảng cold riêng, không trộn vào
valid/test thường).

**Ba script đánh giá, ba câu hỏi khác nhau** (đều trong `src/rec_sys_kg/lightkg/`):

| Script | Câu hỏi | Candidate |
|---|---|---|
| `eval_cold.py` | LightKG xếp hạng các bài cold với nhau thế nào, so với random/độ phổ biến nghệ sĩ/"bài nghệ sĩ user hay nghe"? Cũng có warm check đối chiếu RecBole. | chỉ 36.222 bài cold |
| `eval_cold_hybrid.py` | Thêm lan truyền sở thích qua `similar_to` có xếp cold-cold tốt hơn không? | chỉ bài cold |
| `eval_joint.py` | Trộn cold vào danh sách gợi ý thật (warm+cold) có làm giảm chất lượng tổng thể không, cold "lọt" vào top-K bao nhiêu? | warm + cold chung |

Cách chạy, quét tham số trên valid rồi chấm test một lần — xem docstring đầu mỗi file. Cần
checkpoint LightKG (CPU đủ, ~1–2 phút/checkpoint); baseline không cần checkpoint.

**Kết quả** (3 seed base, bảng đầy đủ `EXPERIMENT_RESULTS.md` mục 3): test NDCG@10 LightKG
0,0113 ± 0,0047, so với ngẫu nhiên 0,0022, độ phổ biến nghệ sĩ 0,0026, và **"bài của nghệ sĩ user
hay nghe" 0,0285** (luật đơn giản, không cần mô hình). LightKG hơn hai cái đầu ~4–5 lần nhưng
**kém** luật đơn giản ~2,5 lần — không nên viết rằng mô hình "dự đoán tốt" bài cold.

**Hạn chế đã biết:** danh sách candidate chọn bằng thông tin giai đoạn đánh giá (≥2 user nghe
*sau* t1), nên số tuyệt đối lạc quan; công bằng vì mọi phương pháp chịu như nhau. Chi tiết:
`EXPERIMENT_LOG.md` mục 5.

## 4. Tình huống B: bài hoàn toàn mới ra sau khi deploy (D37, item-fold)

### 4.1 Cơ chế

Không thể dùng checkpoint của tình huống A (bài cold đã ở trong đồ thị lúc train). Thay vào đó:

1. **`scripts/prepare_cold_item_fold.py`** tạo fold `data/processed/cold_item/fold_main/lastfm1k/`:
   giống `lastfm1k` chính từng byte, chỉ bỏ 36.222 cạnh `performed_by` của các bài cold khỏi
   `lastfm1k.kg` — các bài này **không còn là entity nào cả** lúc train (khác tình huống A, nơi
   chúng vẫn là entity-chỉ-có-cạnh). `.inter`/`.link` giữ nguyên (symlink), vì bài cold chưa từng
   có interaction hay nằm trong `.link`.
2. Train LightKG bình thường trên fold này (3+ seed, cùng cấu hình base).
3. **`src/rec_sys_kg/lightkg/eval_cold_item_foldin.py --checkpoint ...`**: dựng lại model trên
   **`lastfm1k` gốc** (có đủ cạnh `performed_by` của bài cold), vá các bảng embedding thô
   (user/entity/relation) đã train từ checkpoint fold vào đúng vị trí theo **token** (không theo
   id, vì hai vocab khác kích thước), để nguyên bài cold ở giá trị khởi tạo ngẫu nhiên (vì
   checkpoint fold chưa từng thấy chúng), rồi gọi `model.forward()` **một lần, không gradient** —
   đúng mô phỏng "thêm cạnh sau khi deploy, suy luận một lần, không train lại".
4. **`--lightgcn-checkpoint ...`**: đối chứng LightGCN — không cần fold (LightGCN không đọc KG
   nên dữ liệu train của nó không đổi dù có fold hay không), chỉ thêm một hàng embedding ngẫu
   nhiên cho mỗi bài cold lúc chấm (LightGCN không có kênh nào khác để biết gì về bài đó).

Cả hai mode chấm bằng đúng candidate/positive của tình huống A (`cold_tracks.tsv`,
`cold_eval_pairs.tsv`) nên số **so sánh trực tiếp được** với bảng mục 3 — biến duy nhất thay đổi
là "cạnh có lúc train hay thêm sau".

### 4.2 Cổng quyết định trước khi code (không cần GPU)

Trước khi xây cơ chế trên, đã kiểm bằng `experiments/cold_item_embedding_drift.py`: so embedding
thô của bài cold (tình huống A) với đúng giá trị khởi tạo ban đầu của chính lần train đó (dựng
lại qua `init_seed(200+seed-2020,...)`, không phải một mẫu random độc lập). Kết quả: lệch rõ
(45% mức lệch của bài warm, độ lệch chuẩn tăng ~11 lần) → chọn nhánh "cần fold riêng", xem
`EXPERIMENT_LOG.md` mục 11.

### 4.3 Kết quả

Bảng đầy đủ: `EXPERIMENT_RESULTS.md` mục 3b. Tóm tắt (test NDCG@10):

| Phương pháp | Seed | Kết quả |
|---|---|---|
| LightGCN, thêm hàng ngẫu nhiên | — | 0,0029 (≈ ngẫu nhiên) |
| LightKG, vá + suy luận 1 lần | 2020 | 0,0032 (≈ LightGCN, gần như vô dụng) |
| LightKG, vá + suy luận 1 lần | 2021 | 0,0297 (hơn cả bảng mục 3 cũ 0,0113 ± 0,0047) |
| LightKG, vá + suy luận 1 lần | 2022 | 0,0276 (tương tự 2021) |
| LightKG, vá + suy luận 1 lần | 2023 | 0,0015 (≈ seed 2020, gần như vô dụng) |

**2/4 seed (50%) hỏng, 2/4 bình thường — không dùng trung bình ± std** cho hàng LightKG — phân
phối hai cực rõ rệt, không phải nhiễu ngẫu nhiên quanh một giá trị trung tâm. Tỉ lệ 50% quan sát
được ở đây cao hơn nhiều so với "một lần hiếm gặp" — nên coi đây là rủi ro thường gặp của cơ chế,
không phải ngoại lệ.

### 4.4 Vì sao 2/4 seed gần như vô dụng (đã điều tra, xem `EXPERIMENT_LOG.md` mục 13, 13.1)

Đọc trực tiếp `model.relation_embedding.weight` của hai checkpoint hỏng (`colditem_s2020`,
`colditem_s2023`, không train lại, chỉ load checkpoint) cho thấy cùng một mẫu hình: quan hệ
**`performed_by`** — đúng và duy nhất loại cạnh nối bài cold vào đồ thị — có trọng số **≈ 0 ở cả
hai chiều** (hai checkpoint lành, `colditem_s2021/2022`, và mọi checkpoint khác đều ~10,1–10,6 ở
chiều thuận). Quan hệ user-item (`[UI-Relation]`) vẫn khỏe bình thường ở chiều nghịch ở cả hai
checkpoint hỏng, nên NDCG warm vẫn bình thường (0,089 và 0,088) — **không phải** cả KG bị tắt,
chỉ riêng con đường bài cold cần dùng bị chết. Đã loại trừ khởi tạo xấu (giá trị ban đầu bình
thường, kiểm trên seed 2020); đây là sụp trong lúc train. Giả thuyết khả tín nhất (chưa kiểm
chứng thêm): tín hiệu `performed_by` phần lớn trùng lặp với tín hiệu user-item cho warm ranking,
nên vùng tối ưu quanh hệ số này khá phẳng — các seed có thể hội tụ về các điểm tối-ưu-ngang-nhau-
cho-warm khác nhau, một số trong đó triệt tiêu hẳn `performed_by`. Tỉ lệ 50% quan sát được càng
ủng hộ giả thuyết "vùng phẳng, dễ rơi vào" hơn là "ngoại lệ hiếm". Không phát hiện được chỉ bằng
NDCG warm.

### 4.5 Gợi ý nếu triển khai thật

Trước khi tin cơ chế "thêm cạnh sau deploy, suy luận một lần" cho một checkpoint cụ thể: **kiểm
`|relation_embedding[performed_by]| > epsilon` (cả hai chiều)** ngay sau khi train. Nếu gần 0,
coi như checkpoint đó không dùng KG được cho bài mới, bất kể NDCG warm ra sao — đây là cách duy
nhất phát hiện được vấn đề, NDCG warm không đủ. **Với tỉ lệ hỏng quan sát được là 50%, không nên
coi cơ chế này đáng tin cậy mặc định** — nên luôn kiểm trước, và chuẩn bị phương án dự phòng (ví
dụ train lại với seed khác, hoặc dùng heuristic "bài của nghệ sĩ user hay nghe" ở mục 3 làm
fallback, vì heuristic này vẫn mạnh hơn mọi kết quả LightKG đo được ở cả hai tình huống).

## 5. Khuyến nghị triển khai hiện tại

- Bài mới của nghệ sĩ **đã biết** (có mặt lúc crawl KG, D12): dùng checkpoint thường, gợi ý qua
  `eval_cold.py`-style scoring; kém luật đơn giản "nghệ sĩ user hay nghe" nên **không nên** chỉ
  dựa vào LightKG — nên kết hợp hoặc ưu tiên luật đơn giản làm fallback.
- Bài hoàn toàn mới, nghệ sĩ đã biết, ra **sau khi deploy**: cơ chế "thêm cạnh + suy luận một
  lần" (D37) khả thi nhưng **không ổn định** — phải kiểm trọng số `performed_by` của checkpoint
  đang chạy trước khi tin dùng (mục 4.5). Nếu cần độ ổn định cao hơn, nên ưu tiên hướng có bước
  tối ưu (giống BPR fold-in của cold-user, `COLD_USER_GUIDE.md` mục 10) hơn suy luận thuần túy,
  dù hiện chưa thiết kế phiên bản đó cho item.
- Bài của nghệ sĩ **hoàn toàn mới** (không có trong KG): không có tín hiệu KG nào để dùng, bắt
  buộc phải crawl nghệ sĩ đó trước khi gợi ý được.

## 6. Lệnh tham khảo

```bash
# Tình huống A — chỉ cần checkpoint thường (base), CPU
python -m rec_sys_kg.lightkg.eval_cold --checkpoint runs/lightkg/gpu/base_s2020/checkpoints/*.pth

# Tình huống B — tạo fold (một lần)
uv run python scripts/prepare_cold_item_fold.py

# Tình huống B — train trên fold (GPU, mỗi seed)
python -m rec_sys_kg.lightkg.train --data-dir data/processed/cold_item/fold_main/lastfm1k \
  --implementation gpu --max-epochs 50 --seed 2020 --run-name colditem_s2020

# Tình huống B — chấm (CPU hoặc GPU, sau khi có checkpoint fold)
python -m rec_sys_kg.lightkg.eval_cold_item_foldin \
  --checkpoint runs/lightkg/gpu/colditem_s2020/checkpoints/*.pth --device cuda:0
python -m rec_sys_kg.lightkg.eval_cold_item_foldin \
  --lightgcn-checkpoint runs/lightgcn/lightgcn_s2020/checkpoints/*.pth --device cpu
```

## 7. Thuật ngữ

- **Entity-chỉ-có-cạnh**: bài cold trong tình huống A — có mặt trong `.kg` (một cạnh
  `performed_by`) nhưng không có interaction, không nằm trong `.link`/catalog train.
- **Item-fold**: dataset dùng cho tình huống B — giống `lastfm1k` chính, chỉ bỏ cạnh KG của bài
  cold trước khi train, để chúng hoàn toàn không tồn tại trong đồ thị lúc train.
- **Vá theo token**: copy hàng embedding đã train từ checkpoint fold (vocab nhỏ hơn) vào đúng vị
  trí trong model dựng trên dataset gốc (vocab đủ), khớp bằng tên token (chuỗi), không khớp bằng
  id số (hai vocab có kích thước khác nhau nên id không thẳng hàng).
- **Trọng số quan hệ (`relation_embedding`)**: một số vô hướng LightKG học cho mỗi loại cạnh
  (mỗi chiều riêng), quyết định cạnh đó ảnh hưởng bao nhiêu khi lan truyền. Bảng có `2n-1` hàng:
  `n-1` hàng thuận (có tên trong vocab) và `n-1` hàng nghịch (LightKG tự thêm, không có tên).
