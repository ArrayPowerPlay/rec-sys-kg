<!--
TASKS.md - việc cần làm tiếp theo cho phần MÔ HÌNH (LightKG), để phiên sau đọc và code tiếp.
Mục đích: tóm tắt các thống nhất với chủ dự án ngày 2026-11-25 (sau 3 lần train base) và danh sách việc theo thứ tự ưu tiên.
Số liệu và cấu hình đã đo: docs/results/EXPERIMENT_RESULTS.md. Quyết định dữ liệu/KG: docs/planning/DECISION_LOG.md.
Tham số và cách chạy train: docs/ops/TRAINING.md. Kế hoạch ablation KG (A0-A7): docs/results/EXPERIMENTS.md.
Quy ước: hỏi chủ dự án trước khi quyết bất cứ điều gì ghi "chờ chốt"; không tự đổi quyết định đã chốt.
-->

# TASKS.md - việc cần làm (cập nhật 2026-11-26: xong ablation 12 run và run full `full_base_s2020`; cấu hình chốt = base; kết quả ở EXPERIMENT_RESULTS.md)

## Đối chiếu trạng thái mới nhất (2026-11-30)

Phần này được thêm sau khi rà lại `EXPERIMENT_RESULTS.md`, `EXPERIMENT_LOG.md`, code và dữ liệu hiện có. Nếu checklist cũ bên dưới mâu thuẫn với phần này thì dùng trạng thái ở đây; một số mô tả cũ bên dưới là kế hoạch trước khi chạy xong.

- **Đã xong, không cần chạy lại:** LightKG base 3 seed; LightGCN và Pop 3 seed; đánh giá cold-item cho LightKG base 3 seed; 4 biến thể KG/độ sâu × 3 seed; mô hình triển khai `full_base_s2020` trên dữ liệu full 3 epoch. Kết quả đã được tổng hợp trong `EXPERIMENT_RESULTS.md`.
- **Chọn cấu hình:** hiện giữ LightKG `base` làm cấu hình triển khai. `item_loss=1e-6` đã có 3 seed nhưng không hơn base một cách phân biệt được. `learning_rate=1e-4` và `mess_dropout_rate=0.3` mới có 1 seed; `weight_decay=5e-4` và `--no-ssl` bị sập. Vì vậy đây là lựa chọn theo bằng chứng đang có, không phải tìm kiếm siêu tham số toàn diện. Chỉ tiếp tục tune nếu nhóm chủ động muốn dành thêm GPU; chọn bằng valid, tuyệt đối không dùng test để chọn.
- **Cold-item:** bảng hiện có cho thấy LightKG nhỉnh hơn ngẫu nhiên nhưng thua heuristic `user_artist_affinity`. Có hai evaluator với mục tiêu khác nhau: `eval_cold_hybrid.py` (cold-only, thêm lan truyền sở thích qua `similar_to`) xếp hạng các bài cold với nhau; `eval_joint.py` xếp warm+cold chung để đo cold boost và cold exposure trong danh sách gợi ý thực tế. Việc còn lại là chạy đúng evaluator theo câu hỏi nghiên cứu trên GPU server với checkpoint LightKG eval, chọn tham số bằng valid, rồi test đúng một lần. Không cần train lại; cần checkpoint và các file dữ liệu cold.
- **Cold-user:** cập nhật 2026-12-08 (chiều) — đã train fold-specific checkpoint cho **3 seed** (707 seen / 177 holdout, `fold_2026`, `train_seed` 2020/2021/2022) và chạy `eval_cold_user_lightkg.py` (BPR fold-in) cho cả ba. Trên fold này, cả 3 seed đều xếp LightKG fold-in > trung bình embedding > Pop > artist affinity ở cả valid và test (không seed nào đảo thứ tự): valid NDCG@10 0,0796 ± 0,0027, test 0,0461 ± 0,0018 so với Pop 0,0336. Cũng đã thêm **LightGCN fold-in** (1 seed, cùng fold) làm đối chứng tách "nhờ KG" khỏi "nhờ GNN nói chung": thua LightKG rõ trên valid (0,0677 so với 0,0796) nhưng nhích hơn trên test (0,0528 so với 0,0461) — quan sát bất thường, có thể là nhiễu 1 seed/134 user, chưa giải thích. Bảng đầy đủ: `EXPERIMENT_RESULTS.md` mục 4; chi tiết: `EXPERIMENT_LOG.md` mục 10, 12, `docs/cold_start/COLD_USER_GUIDE.md` mục 10.5. Baseline-chỉ cũ (`eval_cold_user.py`, protocol khác, kết quả trái chiều) vẫn ở `docs/cold_start/COLD_START.md` làm lịch sử, không so trực tiếp với số mới. **Còn lại:** chỉ còn một fold duy nhất (`split_seed=2026`); muốn tổng quát hóa "LightKG xử lý cold-user" ra ngoài fold này cần thêm fold khác (`split_seed` 2027/2028, chưa làm) và thêm seed cho LightGCN (hiện 1 seed) để biết quan sát test bất thường có phải nhiễu hay không.
- **Cold-item phát sinh sau khi deploy (2026-12-08, chưa làm, phiên sau nghĩ tiếp):** hiện cold-item chỉ cover bài **đã có sẵn** trong `.kg`/`.link` lúc build (36.222 bài, nghệ sĩ đã biết, crawl một lần — D26). Bài hoàn toàn mới ra sau khi deploy **chưa có cách xử lý**: nếu nghệ sĩ đã có trong KG, về nguyên tắc chỉ cần thêm cạnh `performed_by` + 1 ID mới rồi suy luận lan truyền một lần (không train lại toàn mạng) — giống ý tưởng fold-in đã làm cho user, áp dụng cho item; nhưng cơ chế "thêm node/cạnh rồi suy luận không train lại" **chưa có trong code**, KG hiện xây tĩnh một lần. Nếu nghệ sĩ cũng hoàn toàn mới, không có gì để lan truyền tới, bắt buộc phải crawl thêm nghệ sĩ đó trước. Đoạn giải thích ngắn dùng khi bị hỏi: *"Hiện hệ thống chỉ gợi ý được bài đã có cạnh KG tới nghệ sĩ từ lúc build. Bài mới của nghệ sĩ đã biết, về lý thuyết xử lý được bằng cách thêm cạnh rồi suy luận lại (không cần train lại toàn mạng) — tương tự kỹ thuật fold-in đã validate cho user mới, nhưng áp dụng cho item; nhóm chưa triển khai/thử nghiệm phần này do giới hạn thời gian. Bài của nghệ sĩ hoàn toàn mới thì không có tín hiệu KG nào để dùng, cần crawl thêm trước."*

  **Cổng quyết định trước khi code (làm đầu tiên, KHÔNG cần GPU, vài phút):** load checkpoint `base_s2020`, so **embedding riêng của các bài cold hiện có** (36.222 bài trong `cold_tracks.tsv`, có cạnh KG nhưng không có interaction lúc train) với phân phối embedding lúc khởi tạo random (cùng kiểu init, số chiều 64). Hai nhánh:
  - **Nếu embedding cold gần như không lệch so với random init** (ủng hộ giả thuyết "có mặt trong KG lúc train nhưng không có interaction" ≈ "thêm cạnh sau khi train xong, suy luận một lần không train lại"): **không cần code thí nghiệm item-fold mới** — dùng luôn số liệu cold-item đã có (`EXPERIMENT_RESULTS.md` mục 3) làm bằng chứng cho tình huống "bài mới của nghệ sĩ cũ", ghi rõ trong báo cáo đây là suy luận gián tiếp (không phải đo trực tiếp tình huống "thêm sau khi deploy"), và dừng ở đây.
  - **Nếu embedding cold lệch rõ so với random init** (có học được gì đó nhờ gradient gián tiếp qua nghệ sĩ lúc train — giả thuyết từ kiến trúc GNN, chưa kiểm chứng): số liệu cold-item hiện có **không đại diện** cho tình huống "thêm hẳn sau khi train", lúc đó mới cần thiết kế + code fold item mới (script tạo fold item kiểu `prepare_cold_user_fold.py`, evaluator "patch cạnh + suy luận 1 lần không train lại" kiểu `eval_cold_user_lightkg.py`) rồi mới cân nhắc xin GPU cho nó.
  - Ghi rõ nhánh nào được chọn và vì sao vào đây hoặc `EXPERIMENT_LOG.md` sau khi làm, đừng để trống.
  - **Đã làm (2026-12-08): chọn nhánh 2.** Script `experiments/cold_item_embedding_drift.py`, chi tiết số liệu và lý do ở `EXPERIMENT_LOG.md` mục 11. Tóm tắt: embedding thô của bài cold dịch khỏi init trung bình bằng 45% mức dịch của bài warm, và độ lệch chuẩn tăng ~11 lần — không phải "gần như không lệch". Vậy số liệu cold-item hiện có **không đại diện** cho tình huống "thêm hẳn sau khi train"; cần thiết kế + code fold item mới nếu muốn đo đúng tình huống đó.
  - **Chủ dự án đã chốt làm tiếp (2026-12-08): xây item-fold (D37).** Code xong, chưa chạy GPU:
    - `scripts/prepare_cold_item_fold.py` → `data/processed/cold_item/fold_main/lastfm1k` (bỏ 36.222 cạnh `performed_by` của bài cold khỏi `.kg`, `.inter`/`.link` symlink nguyên bản). Đã chạy thật trên CPU: 140.142 → 103.920 triple, `--check-data` xác nhận entity giảm đúng 36.222 (106.391 → 70.169), item/user không đổi.
    - `src/rec_sys_kg/lightkg/eval_cold_item_foldin.py`: `--checkpoint` (LightKG train trên fold) vá bảng embedding thô theo **token** vào mô hình dựng mới trên `lastfm1k` gốc rồi suy luận một lần; `--lightgcn-checkpoint` (đối chứng, không cần fold) thêm hàng ngẫu nhiên cho bài cold vào embedding item đã train. Logic vá token đã unit-test (4 case: coverage từng phần, vocab đổi thứ tự, vocab lệch phải raise, token lạ phải raise) — tất cả qua. Chưa chạy full end-to-end (cần checkpoint thật, chưa có GPU rảnh).
    - **Đợt 2 GPU (đã chốt với chủ dự án, CHƯA CHẠY — chờ GPU rảnh từ đợt 1):**
      ```
      L="bash scripts/server/launch_run.sh"
      $L 0 colditem_s2020 --data-dir data/processed/cold_item/fold_main/lastfm1k --implementation gpu --max-epochs 50 --seed 2020
      $L 1 colditem_s2021 --data-dir data/processed/cold_item/fold_main/lastfm1k --implementation gpu --max-epochs 50 --seed 2021
      $L 2 colditem_s2022 --data-dir data/processed/cold_item/fold_main/lastfm1k --implementation gpu --max-epochs 50 --seed 2022
      ```
      GPU3 = baseline LightGCN đối chứng (`--model lightgcn --max-epochs 50 --seed 2020 --evaluate-test --run-name lightgcn_s2020`, cũng là baseline T2 còn thiếu cho Bảng 1/2). **Lưu ý:** một tiến trình `lightgcn_s2020` y hệt lệnh này đã được một phiên/tiến trình khác khởi động trên CPU lúc 2026-12-08 04:07 (`runs/logs/lightgcn_s2020.log`, PID độc lập) — kiểm `runs/lightgcn/lightgcn_s2020/checkpoints/` trước khi chạy lại trên GPU, tránh trùng `--run-name` (xung đột log/checkpoint).
    - Sau khi 3 seed `colditem_s*` xong: `python -m rec_sys_kg.lightkg.eval_cold_item_foldin --checkpoint runs/lightkg/gpu/colditem_s{seed}/checkpoints/*.pth --device cuda:0` (mỗi seed); sau khi `lightgcn_s2020` có checkpoint: `python -m rec_sys_kg.lightkg.eval_cold_item_foldin --lightgcn-checkpoint runs/lightgcn/lightgcn_s2020/checkpoints/*.pth --device cuda:0`. Ghi bảng mới (method key `lightkg_foldin_patch` / `lightgcn_random_pad`) cạnh bảng cold-item cũ (mục 3) vào `EXPERIMENT_RESULTS.md`, nêu rõ khác biệt protocol (cạnh thêm sau train vs cạnh có sẵn lúc train).

## Lập lịch GPU — đợt 1 đã chốt (2026-12-08), đợt 2 chờ phiên sau

4 GPU, chạy song song, GPU nào xong job của mình thì nhận job tiếp theo luôn (kiểu `scripts/server/run_queue.py`, không có GPU nào rảnh không việc). **Đợt 1 — chạy ngay, mọi job đã có code, không cần thiết kế thêm:**

1. **`full 2020`** (= `full_base_s2020`): train lại trên `lastfm1k_full`, cấu hình base, `--full-data --max-epochs 3 --seed 2020` — checkpoint cũ không còn trên máy nào đang có sẵn, cần train lại (xem `EXPERIMENT_LOG.md` mục 8).
2. **`cold 2021 f2026`**: `train.py --data-dir data/processed/cold_user/fold_2026/lastfm1k --seed 2021 --run-name colduser_f2026_s2021` (giống lệnh seed 2020 đã chạy, chỉ đổi seed).
3. **`cold 2022 f2026`**: như trên, `--seed 2022 --run-name colduser_f2026_s2022`.
4. **`LightGCN fold-in trên fold_2026`** (baseline mới, đã đồng ý — xem mục ngay dưới): train LightGCN (`--model lightgcn`, seed 2020) trên `data/processed/cold_user/fold_2026/lastfm1k`, cùng fold với các checkpoint LightKG trên để so sánh công bằng.

**Đợt 2: CHƯA lên lịch.** Chờ hai điều: (a) kết quả cổng quyết định cold-item ở trên (nếu quyết code tiếp thì đợt 2 mới có job cho nó, nếu không thì đợt 2 không cần 3 slot cho cold-item); (b) bàn lại với chủ dự án ở phiên sau xem đợt 2 còn gồm gì (ví dụ `split_seed` fold khác như `fold_2027`, hoặc baseline GPU khác). Không tự thêm job vào đợt 2 mà chưa bàn.

## Baseline mới đã đồng ý: LightGCN fold-in (để tách "nhờ KG" khỏi "nhờ có GNN nói chung")

Lý do chọn: project đã có quy ước chuẩn "luôn so LightKG với LightGCN" (Bảng 1, `EXPERIMENTS.md`) để biết KG có thật sự giúp hay chỉ nhờ có mạng lan truyền nói chung. Cold-user fold-in hiện chỉ test LightKG; thêm LightGCN fold-in trên **cùng fold `fold_2026`** để trả lời: nếu LightGCN fold-in cũng thắng Pop ngang LightKG fold-in, thì phần "thắng Pop" không phải nhờ KG.

**Việc cần làm trước khi chấm (sau khi train xong ở đợt 1, mục 4):** kiểm `eval_cold_user_lightkg.py` hiện đọc embedding theo kiểu chung cho mọi model RecBole hay viết cứng riêng cho LightKG — nếu viết cứng, cần sửa nhỏ để đọc được embedding item của LightGCN trước khi chạy sweep K/L2 và chấm test. Việc này nhỏ hơn hẳn so với cold-item (không cần thiết kế fold mới, chỉ đọc embedding khác nguồn).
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
- Ghi quy ước báo cáo ở mục 1 vào `docs/results/EXPERIMENTS.md` (mục "Quy ước chung") và liên kết từ `docs/ops/TRAINING.md`. **Lưu ý:** `docs/ops/TRAINING.md` hiện có thay đổi chưa commit của chủ dự án (git status `M`); đừng ghi đè, chỉ sửa tiếp trên bản hiện có.
- `docs/ops/TRAINING.md` mục 7 đang ghi "Không cần tune: `embedding_size`, hai tỉ lệ dropout, `weight_decay`..."; dữ liệu 3 seed cho thấy quá khớp nên **mục này cần xem lại** (xem T4 cấu hình 4).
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
