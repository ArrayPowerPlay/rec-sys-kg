<!--
TASKS.md - việc cần làm tiếp theo cho phần MÔ HÌNH (LightKG), để phiên sau đọc và code tiếp.
Mục đích: tóm tắt các thống nhất với chủ dự án ngày 2026-11-25 (sau 3 lần train base) và danh sách việc theo thứ tự ưu tiên.
Số liệu và cấu hình đã đo: docs/EXPERIMENT_RESULTS.md. Quyết định dữ liệu/KG: docs/DECISION_LOG.md.
Tham số và cách chạy train: docs/TRAINING.md. Kế hoạch ablation KG (A0-A7): docs/EXPERIMENTS.md.
Quy ước: hỏi chủ dự án trước khi quyết bất cứ điều gì ghi "chờ chốt"; không tự đổi quyết định đã chốt.
-->

# TASKS.md - việc cần làm (cập nhật 2026-11-26: xong ablation 12 run và run full `full_base_s2020`; cấu hình chốt = base; kết quả ở EXPERIMENT_RESULTS.md)

## Đối chiếu trạng thái mới nhất (2026-11-30)

Phần này được thêm sau khi rà lại `EXPERIMENT_RESULTS.md`, `EXPERIMENT_LOG.md`, code và dữ liệu hiện có. Nếu checklist cũ bên dưới mâu thuẫn với phần này thì dùng trạng thái ở đây; một số mô tả cũ bên dưới là kế hoạch trước khi chạy xong.

- **Đã xong, không cần chạy lại:** LightKG base 3 seed; LightGCN và Pop 3 seed; đánh giá cold-item cho LightKG base 3 seed; 4 biến thể KG/độ sâu × 3 seed; mô hình triển khai `full_base_s2020` trên dữ liệu full 3 epoch. Kết quả đã được tổng hợp trong `EXPERIMENT_RESULTS.md`.
- **Chọn cấu hình:** hiện giữ LightKG `base` làm cấu hình triển khai. `item_loss=1e-6` đã có 3 seed nhưng không hơn base một cách phân biệt được. `learning_rate=1e-4` và `mess_dropout_rate=0.3` mới có 1 seed; `weight_decay=5e-4` và `--no-ssl` bị sập. Vì vậy đây là lựa chọn theo bằng chứng đang có, không phải tìm kiếm siêu tham số toàn diện. Chỉ tiếp tục tune nếu nhóm chủ động muốn dành thêm GPU; chọn bằng valid, tuyệt đối không dùng test để chọn.
- **Cold-item:** bảng hiện có cho thấy LightKG nhỉnh hơn ngẫu nhiên nhưng thua heuristic `user_artist_affinity`. Có hai evaluator với mục tiêu khác nhau: `eval_cold_hybrid.py` (cold-only, thêm lan truyền sở thích qua `similar_to`) xếp hạng các bài cold với nhau; `eval_joint.py` xếp warm+cold chung để đo cold boost và cold exposure trong danh sách gợi ý thực tế. Việc còn lại là chạy đúng evaluator theo câu hỏi nghiên cứu trên GPU server với checkpoint LightKG eval, chọn tham số bằng valid, rồi test đúng một lần. Không cần train lại; cần checkpoint và các file dữ liệu cold.
- **Cold-user:** đã thêm `src/rec_sys_kg/lightkg/eval_cold_user.py` và chạy một user-disjoint fold (20% user holdout, seed 2026). K=20 artist-affinity chọn theo valid tăng Recall test nhưng giảm NDCG test so với Pop; đây là heuristic, chưa phải LightKG. Protocol và số liệu ở `docs/COLD_START.md`. Còn lại nếu muốn tuyên bố LightKG xử lý cold-user: train fold-specific loại bỏ holdout users và thiết kế profile-to-user embedding; checkpoint base cũ không dùng được vì đã học các user đó.
- **Trạng thái máy local của phiên rà soát:** dữ liệu `lastfm1k` và `lastfm1k_full` có mặt, nhưng không có thư mục `runs/`/checkpoint và Windows không có `nvidia-smi`; WSL hiện trả `E_ACCESSDENIED`. Do đó không thể khởi chạy tiếp train hay cold-checkpoint evaluation từ máy này. Checkpoint/log thí nghiệm cũ không được commit (đúng theo `.gitignore`); xem/tải chúng trên GPU server nếu muốn làm thử nghiệm cold-item tiếp.

### Việc tiếp theo nếu tiếp tục nghiên cứu

1. Trên GPU server, lấy đúng checkpoint base và dữ liệu eval; chạy `python -m rec_sys_kg.lightkg.eval_joint --checkpoint PATH_TO_EVAL_CHECKPOINT --mode screen` để quét trên **valid**.
2. Chọn bộ trọng số theo valid, sau đó chạy `eval_joint.py --mode test --model-weight M --artist-weight A --cold-boost B` **một lần** và ghi kết quả mới vào `EXPERIMENT_RESULTS.md`/`EXPERIMENT_LOG.md`.
3. Chỉ làm user cold-start nếu phạm vi báo cáo yêu cầu: xác định holdout user-disjoint, dùng Pop làm fallback, rồi so sánh cách cá nhân hóa sau khi có lịch sử tối thiểu.

Không chạy lại T2/T3/T6 chỉ vì các ô checklist cũ phía dưới vẫn còn `[~]`; kết quả mới hơn xác nhận các phần đó đã chạy xong.

## 0. Bối cảnh ngắn

Đã train LightKG cấu hình mẫu ("base") với 3 seed (2020, 2021, 2022). Kết quả: valid NDCG@10 tốt nhất 0,0905 ± 0,0012 ở epoch 2–3, rồi giảm chậm (quá khớp); test NDCG@10 0,0536 ± 0,0020. Pop theo độ phổ biến gần đây (tự tính) đạt valid 0,0676, test 0,0365. Chi tiết và cấu hình: `EXPERIMENT_RESULTS.md`.

Đã có thêm (chiều 2026-11-25): Pop của RecBole và script Pop chính thức (`EXPERIMENT_LOG.md` mục 3). Chưa có: LightGCN, cấu hình đã tune, kết quả tách warm/cold.

## 1. Quy ước báo cáo đã thống nhất (đã ghi vào `EXPERIMENTS.md` mục "Quy ước chung"; mục này giữ làm bản gốc)

**Bảng 1: so sánh cùng cấu hình mẫu, không ai được tune.** LightKG (đã có), LightGCN, Pop; mỗi mô hình có seed thì chạy 3 seed 2020/2021/2022, báo trung bình ± độ lệch chuẩn. `cos_loss=0` (LightKG bỏ contrastive) chỉ làm **khi đủ thời gian**. Bảng này trả lời "KG có giúp không khi mọi thứ ngang nhau". Phải ghi rõ hạn chế: siêu tham số mẫu có thể hợp mô hình này hơn mô hình khác.

**Bảng 2: kết quả cuối, chỉ tune LightKG.**
1. Sàng lọc: 4 cấu hình chạy song song trên 4 GPU, mỗi cấu hình **1 seed**, chọn theo **valid**. Đây chỉ để tìm hướng; chênh lệch dưới ~0,005 so với base (valid 0,0905) là trong nhiễu của 1 seed.
2. Chọn 1–2 cấu hình dẫn đầu, chạy **3 seed (dùng lại 2020/2021/2022 để so theo cặp với base)**, chốt bằng valid.
3. Chạy **test đúng một lần** cho cấu hình chốt (`--evaluate-test`). Test không dùng để chọn.
4. Nếu cấu hình tune không hơn base quá 1 độ lệch chuẩn (~0,002 NDCG@10) thì coi là hòa và giữ cấu hình mẫu (luật hòa của `EXPERIMENTS.md`).
5. LightGCN và Pop **không được tune** (hết thời gian). Báo cáo phải ghi thẳng điều này. **Không dùng Bảng 2 để kết luận "KG giúp"**, chỉ Bảng 1 mới được dùng cho kết luận đó; Bảng 2 chỉ nói đây là hiệu năng của cấu hình sẽ triển khai.
6. Tùy chọn (rẻ, nếu cấu hình thắng chỉ đổi một tham số đơn giản như `learning_rate` hay `weight_decay`): chạy LightGCN với đúng thay đổi đó, 3 seed, để biết phần chênh lệch có phải do tune.

**Khi nào làm Bảng 2 và xử lý các kết quả bất ngờ (đã chốt với chủ dự án):**
- Bảng 2 (tune LightKG) **luôn làm**, không phụ thuộc kết quả Bảng 1, vì mục tiêu là hệ gợi ý KG cho web (D19) và phải gợi ý được cold-item (D26), việc LightGCN không làm được. Vì vậy **không cần chờ Bảng 1 xong mới chạy đợt sàng lọc 4 GPU**.
- **Nếu LightGCN tốt hơn LightKG ở Bảng 1:** thừa nhận trong báo cáo, nêu giả thuyết (gọi đúng tên là giả thuyết chưa kiểm chứng; ví dụ: cấu hình mẫu chưa hợp với LightKG; KG chưa thêm thông tin so với tương tác; lợi ích của KG nằm ở cold-item). Giả thuyết cold-item kiểm được bằng script tách warm/cold (T3). Vẫn tune LightKG như bình thường.
- **Nếu LightKG thua Pop:** khả năng cao pipeline hoặc split có lỗi, kiểm tra lại **trước khi tune**.
- Mọi quyết định "có đi tiếp hay không" dựa trên **valid**, không dựa trên test (để test còn sạch). "Tốt hơn" nghĩa là hơn quá 1 độ lệch chuẩn giữa các seed (~0,002 NDCG@10); dưới mức đó là hòa.

**Các điểm bắt buộc có trong báo cáo cuối:** số cấu hình đã thử và cách chọn (selection bias); test chỉ để báo cáo; Pop gần đây là baseline mạnh; giải thích valid cao hơn test (sở thích đổi theo thời gian); giải thích Recall@10 thấp (mỗi user ~150–210 item mới nên trần Recall@10 chỉ ~0,05–0,07, NDCG/MRR là chỉ số chính); kết quả tách warm/cold; mô hình triển khai (D24) train lại trên toàn bộ dữ liệu nên không có số test riêng, báo cáo ghi rõ số là của mô hình train-only.

## 2. Việc cần làm, theo thứ tự ưu tiên

Trạng thái: [ ] chưa làm, [~] đã có code/lệnh nhưng chưa chạy xong trên server, [x] xong.

### T1. Pop thật của RecBole [x] (xong 2026-11-25 trên máy local; kết quả `EXPERIMENT_LOG.md` mục 3)
- Kết quả: RecBole `Pop` valid NDCG@10 0,0431 / test 0,0351; script đếm đúng 0,0431 / 0,0340. Chênh ở test vì RecBole 1.1.1 đếm thiếu khi một item lặp trong cùng batch (đã kiểm `item_cnt` trong checkpoint). Số user 669/698 là đúng; "~616" ở D11 là số user có positive ở **cả** valid và test.
- Pop "gần đây" nay là script chính thức `experiments/pop_baselines.py` (chạy lại ra đúng các số cũ; "20% cuối" = 20% số tương tác cuối).
- Việc gốc (để tham khảo):
- Chạy `Pop` của RecBole trên cùng `data/processed/lastfm1k`, cùng `benchmark_filename`, cùng chỉ số (Recall/NDCG/MRR @10,20), full ranking.
- Đối chiếu với số tự tính trong `EXPERIMENT_LOG.md` mục 3 (Pop toàn train valid 0,0431 / test 0,0340). Giải thích chênh lệch số user (669/698 tự tính so với "~616" ở D11).
- Pop theo "gần đây" (20% cuối thời gian train) không có sẵn trong RecBole: nếu muốn giữ biến thể này thì viết riêng và đưa script vào repo (script tự tính hiện nằm ở scratchpad của phiên, có thể mất).

### T2. LightGCN [~] (code xong 2026-11-25: `--model lightgcn`; chạy theo `TRAINING.md` mục 3.3, đợt 2–3)
- Đã làm: `train.py --model lightgcn|pop`, cấu hình chung `configs/common/lastfm1k.yaml`, LightGCN `n_layers` 2, `reg_weight` 0 (điều chuẩn giống LightKG, chỉ `weight_decay`). Chạy thử trên CPU (dữ liệu thu nhỏ; dữ liệu đầy đủ chạy được vài batch, ~0,6 giây/batch trên CPU). Chưa chạy trên GPU.
- Còn lại: 3 seed trên server, rồi ghi `EXPERIMENT_RESULTS.md`.
- Việc gốc (để tham khảo):
- Hiện `src/rec_sys_kg/lightkg/train.py` chỉ có `--implementation {gpu, on-demand, full}`, toàn LightKG; **chưa có đường chạy LightGCN**. Cần thêm nhánh chọn mô hình (RecBole `LightGCN`, không dùng KG), cùng `.inter`, cùng cách chọn checkpoint (NDCG@10 tốt nhất trên valid), cùng log W&B (`--run-name`, vd `lightgcn_s2020`).
- Chạy 3 seed (2020/2021/2022) với siêu tham số mẫu giống LightKG base (`learning_rate` 0,0005, `embedding_size` 64, `layer` 2, `weight_decay` 5e-5, `stopping_step` 8, batch 2048, `sample_num` 10). Ghi cấu hình thật vào `EXPERIMENT_RESULTS.md`.
- Có thể chạy song song với T4 nếu còn GPU trống (LightGCN nhẹ hơn LightKG vì không tính contrastive; thời gian chưa đo).

### T3. Script đánh giá tách warm/cold [~] (cách làm chốt 2026-11-25: phương án B, "bảng cold riêng"; code xong `src/rec_sys_kg/lightkg/eval_cold.py`; chạy theo `TRAINING.md` mục 3.4)
- Warm = số RecBole hiện có (valid/test chỉ chứa bài có trong train). Cold = bảng riêng: mỗi user xếp hạng **chỉ các bài cold** (36.222 bài của `cold_tracks.tsv`), positive lấy từ `cold_eval_pairs.tsv`. So LightKG với ngẫu nhiên, độ phổ biến nghệ sĩ, và "bài của nghệ sĩ user hay nghe". LightGCN không có trong bảng cold (không chấm điểm được bài cold).
- Đã chạy baseline trên dữ liệu đầy đủ (`EXPERIMENT_LOG.md` mục 5). Script tự kiểm: tính lại số warm bằng cùng code và so với RecBole (khớp đúng trên dữ liệu thu nhỏ).
- Còn lại: chạy với checkpoint base (3 seed, ngay được, chỉ cần CPU) và cấu hình chốt (sau T5); ghi kết quả.
- Việc gốc (để tham khảo):
- Mục đích: đo NDCG/Recall/MRR riêng cho (a) positive là item đã có trong catalog train (warm) và (b) positive là cold-item (track ngoài catalog train nhưng nghệ sĩ đã biết; khoảng 25–28% cặp valid/test). Đây là bằng chứng cho D26 và là cách kiểm giả thuyết "lợi ích của KG nằm ở cold-item".
- Cách làm: nạp checkpoint tốt nhất (trên server: `runs/lightkg/gpu/base_s<seed>/checkpoints/`), xếp hạng toàn bộ item, tách positive theo warm/cold. Dữ liệu cold sẵn có: `data/processed/lastfm1k/cold_eval_pairs.tsv`, `cold_tracks.tsv`. **Cần định nghĩa chính xác warm/cold trước khi code** (vd. item không xuất hiện trong `train.inter`); nếu chưa rõ thì hỏi chủ dự án.
- Không train lại; chỉ đọc checkpoint. Áp dụng cho LightKG base, LightGCN, và cấu hình đã tune.
- Cần tải checkpoint về hoặc chạy script trên server.

### T4. Đợt sàng lọc 4 GPU cho Bảng 2 [~] (lệnh sẵn ở `TRAINING.md` mục 3.3, đợt 1: `learning_rate=1e-4`, `item_loss=1e-6`, `weight_decay=5e-4`, `mess_dropout_rate=0.3`; `cos_loss=0` để sau)
- Lưu ý mới: `node_dropout_rate` không được mã LightKG đọc, nên dropout chỉ đổi qua `mess_dropout_rate`.
- Việc gốc (để tham khảo, 1 seed mỗi cấu hình, chọn theo valid, **không** dùng `--evaluate-test`):
Đề xuất 4 cấu hình (qua `--set KEY=VALUE`, xem `TRAINING.md` mục 7/8; `--set` không nhận `seed`, `epochs`, `data_path`, `checkpoint_dir`):
1. `learning_rate=0.0001`: làm đỉnh trải ra nhiều epoch hơn, chọn checkpoint ít nhiễu hơn.
2. `item_loss=1e-6`: làm số hạng contrastive đủ mạnh để có thể chống quá khớp (với 1e-7 nó chỉ ảnh hưởng ở epoch đầu, xem `EXPERIMENT_LOG.md` mục 4).
3. `cos_loss=0` (LightKG không contrastive): thí nghiệm bỏ thử, chỉ làm **khi đủ thời gian**; nếu bỏ thì thay bằng cấu hình dưới đây.
4. `weight_decay=5e-4` hoặc dropout (`mess_dropout_rate`, `node_dropout_rate`) cao hơn (vd. 0,3): chống quá khớp trực tiếp.
- Mỗi cấu hình một `CUDA_VISIBLE_DEVICES` khác nhau, mỗi lệnh có `--run-name` riêng (bắt buộc khi chạy song song). Mẫu lệnh ở `TRAINING.md` mục 3. Kiểm `nvidia-smi` trước (cần ~20–25 GB trống mỗi GPU). Mỗi epoch ~16 phút, base dừng sau ~12–13 epoch (~3,2–3,5 giờ).
- Xem lại có nên bật đánh giá dày hơn mỗi epoch không (RecBole đánh giá theo epoch, đỉnh nằm ở epoch 2–3 nên chọn checkpoint thô); `learning_rate=1e-4` là cách rẻ nhất để làm mịn.

### T5. Xác nhận 3 seed và test một lần [~] (lệnh ở `TRAINING.md` mục 3.3 đợt 2–3; test bằng `--test-checkpoint`, không cần train lại seed 2020)
- Chọn 1–2 cấu hình dẫn đầu của T4, chạy seed 2020/2021/2022, chốt bằng valid, rồi test đúng một lần (`--evaluate-test`). Ghi vào `EXPERIMENT_RESULTS.md` kèm cấu hình đầy đủ.

### T6. Số epoch cho mô hình triển khai (D24) [x] (2026-11-26: đã chạy `full_base_s2020`, 3 epoch, checkpoint ở `runs/lightkg/gpu/full_base_s2020/checkpoints/`; ghi chú cũ bên dưới giữ nguyên) (cách làm đã chốt với chủ dự án 2026-11-25; con số điền sau khi tune. Code train trên `lastfm1k_full` đã có: `--full-data --max-epochs N`, `TRAINING.md` mục 3.5; đã thử trên CPU với dữ liệu thu nhỏ, chưa chạy trên GPU)
- Mô hình cuối train lại trên toàn bộ dữ liệu (train+valid+test), nên không còn valid để chọn checkpoint: **cố định số epoch** theo epoch tốt nhất của cấu hình đã chốt ở T5 (đọc `best_epoch` trong `result.json` của 3 seed). Với base, epoch tốt nhất là 2–3 (đánh số từ 0), tức khoảng **3–4 epoch**. Con số cụ thể chốt ngay sau T5 (bản `lastfm1k_full` lớn hơn nên có thể cần nhiều bước hơn một chút).

### T7. Cập nhật tài liệu [x] (2026-11-25: quy ước vào `EXPERIMENTS.md`, `TRAINING.md` mục 3.1–3.3, 4, 5, 7, 8 sửa trên bản của chủ dự án; số Pop vào `EXPERIMENT_RESULTS.md`)
- Ghi quy ước báo cáo ở mục 1 vào `docs/EXPERIMENTS.md` (mục "Quy ước chung") và liên kết từ `docs/TRAINING.md`. **Lưu ý:** `docs/TRAINING.md` hiện có thay đổi chưa commit của chủ dự án (git status `M`); đừng ghi đè, chỉ sửa tiếp trên bản hiện có.
- `docs/TRAINING.md` mục 7 đang ghi "Không cần tune: `embedding_size`, hai tỉ lệ dropout, `weight_decay`..."; dữ liệu 3 seed cho thấy quá khớp nên **mục này cần xem lại** (xem T4 cấu hình 4).
- Số liệu thời gian đã cập nhật: mỗi run base ~3,2–3,5 giờ (dừng sớm ở epoch 11–12), không phải ~13 giờ cho trần 50 epoch.
- Khi có số liệu mới (T1–T5) thì ghi vào `EXPERIMENT_RESULTS.md` kèm cấu hình, không ghi chỉ ở nơi khác.

### T8. (tùy chọn) Đo gradient contrastive thật trên server [ ]
- Mô phỏng numpy (`EXPERIMENT_LOG.md` mục 4) cho thấy gradient contrastive lớn hơn BPR ~30 lần lúc khởi tạo rồi nhỏ dần; chưa đo trên mô hình thật. Có thể đo bằng cách tính norm gradient của hai thành phần trên vài batch của checkpoint epoch 0, 2, 11. Chỉ làm nếu kết quả `cos_loss=0` / `item_loss=1e-6` khó giải thích.

## 3. Câu hỏi còn mở (hỏi chủ dự án trước khi quyết)

- ~~Định nghĩa warm/cold cho T3~~: đã chốt phương án B (bảng cold riêng, xem T3). Dữ kiện nền: `valid.inter`/`test.inter` chỉ chứa item có trong train (0 item ngoài train, đã đếm), vì cặp trên bài cold-item đã được tách ra `cold_eval_pairs.tsv` (B2 của `DECISION_LOG.md`) và bài cold-item không có trong `.link`. Tức là số đánh giá hiện tại **hoàn toàn là warm**; đánh giá cold cần đưa bài cold vào tập ứng viên, việc RecBole không làm sẵn.
- ~~Số user đánh giá khác "~616" ở D11~~: đã giải thích (616 = user có positive ở cả valid và test), không cần sửa cách tính.
- ~~Số epoch cố định cho mô hình triển khai (T6)~~: đã chốt cách làm (theo epoch tốt nhất của cấu hình chốt sau T5).
- ~~Thứ tự chạy GPU~~: đã chốt (sàng lọc LightKG 4 GPU trước, rồi xác nhận + LightGCN dùng chung GPU), xem `TRAINING.md` mục 3.3.
- ~~Pop nào trong báo cáo~~: đã chốt dùng bản đếm đúng của script `experiments/pop_baselines.py`; số RecBole `Pop` chỉ ghi chú để đối chiếu.
- ~~Warm/cold cho LightGCN~~: LightGCN chỉ có trong bảng warm (Bảng 1/2); bảng cold ghi "không áp dụng" cho LightGCN.
