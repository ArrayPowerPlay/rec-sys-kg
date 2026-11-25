<!--
EXPERIMENT_RESULTS.md - sổ ghi KẾT QUẢ đã đo/train được (số liệu thật, kèm cấu hình tạo ra số đó).
Mục đích: để phiên sau (và người khác) biết con số nào đến từ cấu hình nào, đo ngày nào, độ tin cậy ra sao.
Việc cần làm tiếp nằm ở docs/TASKS.md; kế hoạch thí nghiệm ablation nằm ở docs/EXPERIMENTS.md;
tham số và quy trình train nằm ở docs/TRAINING.md. File này chỉ ghi những gì ĐÃ có kết quả.
Quy ước: mỗi mục có "Cấu hình", "Kết quả", "Độ tin cậy / lưu ý". Số chưa kiểm chứng ghi rõ là chưa kiểm chứng.
-->

# EXPERIMENT_RESULTS.md - kết quả đã đo

Cập nhật lần cuối: 2026-11-25 (thêm Pop của RecBole, script Pop chính thức, giải thích số user, baseline bảng cold ở mục 5). Mọi chỉ số xếp hạng là **full-ranking** (xếp hạng toàn bộ item, bỏ item đã nghe ở các tập trước), trung bình theo user, K = 10 nếu không ghi khác.

## 0. Dữ liệu dùng chung cho mọi kết quả bên dưới

| Mục | Giá trị | Ghi chú |
|---|---|---|
| Thư mục | `data/processed/lastfm1k/` (file sinh ngày 2026-11-04 theo D31) | Bản trên server có thể là bản upload riêng; **chưa đối chiếu** với bản local |
| `train.inter` | 1.655.786 dòng | thời gian đến 2008-10-06 (t1) |
| `valid.inter` | 140.650 dòng | 2008-10-06 → 2009-01-29 |
| `test.inter` | 104.005 dòng | 2009-01-29 → 2009-06-19 |
| User có positive trong valid / test | 669 / 698 | RecBole đánh giá valid và test **riêng rẽ**, mỗi tập trên các user có ≥ 1 positive trong tập đó (RecBole báo cùng số khi chạy Pop, mục 3). **Đã giải thích con số "~616" của D11** (2026-11-25): đó là số user có positive ở **cả** valid lẫn test (669 ∩ 698 = 616, đếm trên file hiện tại). Không có gì sai trong cách tính; khi báo cáo ghi rõ 669 user cho valid, 698 user cho test |
| Positive trung bình mỗi user | ~210 (valid), ~149 (test) | chia số dòng cho số user ở trên; kéo Recall@10 xuống rất thấp (trần ≈ 10/210 ≈ 0,048) |
| KG (`lastfm1k.kg`) | 140.142 bộ ba: `performed_by` 100.884, `similar_to` 23.838, `artist_tag_common` 6.698, `artist_tag_specific` 4.568, `artist_tag_broad` 4.154 | 5 quan hệ theo D20/D31 |
| Cách chia | `benchmark_filename: [train, valid, test]` (chia theo thời gian, sẵn trong file) | trường `eval_args.split RS [8,1,1]` trong config bị bỏ qua vì có benchmark |

## 1. Lần train cơ sở LightKG ("base"), 3 seed

### Cấu hình (giống nhau cho cả 3 seed, chỉ khác `seed`)

Lấy từ `final_config_dict` của W&B; mặc định trong `docs/TRAINING.md` mục 5.

| Tham số | Giá trị |
|---|---|
| Mô hình | `LightKGGpu` (`--implementation gpu`; cùng kết quả với `LightKGOnDemand`, similarity tính trên GPU) |
| `embedding_size` / `layer` | 64 / 2 |
| `learning_rate` / optimizer | 0,0005 / Adam |
| `weight_decay` | 5e-5 |
| `node_dropout_rate` / `mess_dropout_rate` | 0,1 / 0,1 |
| `cos_loss` (loss tương phản) | 1 (bật) |
| `user_loss` (β_u) / `item_loss` (β_i) | 1e-8 / 1e-7 |
| Nhiệt độ loss tương phản | 0,6 (viết cứng trong `on_demand.py`) |
| `train_batch_size` | 2048 (~8.117 batch/epoch) |
| Lấy mẫu âm | `sample_num` 10, phân phối đều, không động |
| `epochs` (trần) / `stopping_step` | 50 / 8 (dừng sau 9 epoch liên tiếp không cải thiện) |
| `valid_metric` | NDCG@10 (chọn 1 checkpoint tốt nhất theo chỉ số này) |
| Chỉ số / top-K | Recall, NDCG, MRR / 10 và 20 |
| `eval_batch_size` | 4096 |
| Seed | 2020, 2021, 2022 (một GPU mỗi seed, 3 run chạy song song) |
| Môi trường | `envs/lightkg` (torch 2.0.0 cu118, RecBole 1.1.1) |
| Mã | commit `60f7f07805c40be4e3d3a634d676508bc00d43b3` (W&B ghi commit của run `4udwnvmo`; chủ dự án xác nhận server dùng commit này). Chưa biết có thay đổi chưa commit trên server hay không |
| GPU | NVIDIA A100-SXM4-40GB (theo W&B) |
| Lệnh | `python -m rec_sys_kg.lightkg.train --implementation gpu --max-epochs 50 --seed <seed> --evaluate-test --wandb --run-name base_s<seed>` (đã đọc từ W&B cho seed 2022; hai seed còn lại suy ra từ tên run và config, chưa đọc lệnh) |
| Thời điểm | 2026-11-25, bắt đầu ~10:13 (+07); mỗi run ~3,2–3,5 giờ (khớp ~16 phút/epoch đo ở `TRAINING.md` mục 4) |
| W&B | project `lightkg-lastfm1k`, entity `rec-sys-kg` |

Run: `base_s2020` = `2oqkbvag`, `base_s2021` = `b8pp21fb`, `base_s2022` = `4udwnvmo`
(ví dụ: `https://forge.coreweave.com/wandb/rec-sys-kg/lightkg-lastfm1k/runs/4udwnvmo`).

### Kết quả theo seed

Epoch đánh số từ 0 (như `train/epoch` trong W&B). Cột test lấy từ `eval/*` trong Summary.

| Seed | Số epoch đã chạy | Epoch tốt nhất | Valid NDCG@10 tốt nhất | Test NDCG@10 | Test Recall@10 | Test MRR@10 |
|---|---|---|---|---|---|---|
| 2020 | 13 (0–12) | 3 | 0,0915 | 0,0514 | 0,0055 | 0,1032 |
| 2021 | 12 (0–11) | 2 | 0,0908 | 0,0550 | 0,0057 | 0,1097 |
| 2022 | 12 (0–11) | 2 | 0,0892 | 0,0545 | 0,0060 | 0,1136 |
| **Trung bình** | | 2–3 | **0,0905** (độ lệch chuẩn 0,0012) | **0,0536** (độ lệch chuẩn 0,0020) | 0,0057 | 0,1088 |

Chỉ số khác, chỉ có cho seed 2022 (chưa lấy cho hai seed còn lại): test NDCG@20 0,0522, Recall@20 0,0096, MRR@20 0,1222; valid tại epoch tốt nhất (epoch 2): Recall@10 0,0057, MRR@10 0,1807, Recall@20 0,0107.

### Đường valid NDCG@10 theo epoch

| Epoch | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s2020 | .0807 | .0836 | .0893 | **.0915** | .0878 | .0881 | .0816 | .0852 | .0892 | .0831 | .0820 | .0802 | .0769 |
| s2021 | .0832 | .0860 | **.0908** | .0859 | .0892 | .0825 | .0836 | .0831 | .0821 | .0818 | .0833 | .0797 | |
| s2022 | .0823 | .0836 | **.0892** | .0887 | .0857 | .0833 | .0828 | .0835 | .0811 | .0795 | .0792 | .0771 | |

### Đường loss (trung bình mỗi batch; seed 2022, hai seed kia gần như giống)

| Epoch | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `train/bpr` | 0,568 | 0,263 | 0,183 | 0,127 | 0,099 | 0,091 | 0,089 | 0,087 | 0,087 | 0,086 | 0,085 | 0,085 |
| `train/contrastive_item` (đã nhân β_i) | 0,409 | 0,409 | 0,403 | 0,401 | 0,401 | 0,401 | 0,401 | 0,401 | 0,401 | 0,401 | 0,401 | 0,401 |
| `train/contrastive_user` (đã nhân β_u) | 0,0446 | 0,0452 | 0,0432 | 0,0424 | 0,0421 | 0,0421 | 0,0421 | 0,0421 | 0,0421 | 0,0421 | 0,0422 | 0,0422 |

`train/train_loss` (tổng cả epoch) giảm từ 8297 xuống 4285 ở seed 2022, bằng ~8.117 batch × tổng ba số hạng trên.

### Nhận xét đã rút ra (từ số liệu, chưa kiểm chứng nguyên nhân)

- **Đỉnh đến rất sớm** (epoch 2–3) rồi giảm chậm; epoch 0 đã đạt ~92% mức đỉnh. Mức giảm sau đỉnh ~14% tương đối (seed 2022: 0,0892 → 0,0771). Early stopping hoạt động đúng thiết kế.
- **Dấu hiệu quá khớp:** BPR train rơi từ 0,57 xuống 0,085 trong khi valid không cải thiện.
- **Số hạng contrastive gần như hằng số** từ epoch 1 (item 0,40, chiếm ~75% tổng loss lúc cuối). Giải thích trong mục 4 (mô phỏng, chưa đo trên mô hình thật).
- **Test thấp hơn valid nhiều** (0,054 so với 0,090), đồng thời Pop gần đây hơn Pop toàn train 57% ở valid nhưng chỉ 7% ở test (mục 3): nghi do sở thích đổi theo thời gian; **chưa kiểm chứng riêng**.
- **Độ dao động:** giữa các epoch liền kề valid dao động ±0,003; độ lệch chuẩn giữa 3 seed ~0,001 (valid tốt nhất) và ~0,002 (test). Theo luật hòa của `EXPERIMENTS.md` (chênh dưới 1 độ lệch chuẩn là hòa), chênh lệch dưới ~0,002 NDCG@10 không phân biệt được với 3 seed.

### Độ tin cậy / lưu ý

- Các số `eval/*` là **kết quả test của checkpoint tốt nhất** (đã kiểm ngày 2026-11-25, không còn là giả định). Bằng chứng:
  1. W&B ghi lệnh chạy của run `4udwnvmo`: `--implementation gpu --max-epochs 50 --seed 2022 --evaluate-test --wandb --run-name base_s2022`, commit `60f7f07805c40be4e3d3a634d676508bc00d43b3` (chủ dự án cũng xác nhận commit trên server là commit này). Cờ `--evaluate-test` làm `train.py:296-302` gọi `trainer.evaluate(test_data)` sau khi train xong.
  2. RecBole 1.1.1 (`recbole/trainer/trainer.py`, `utils/wandblogger.py`): mỗi lần `evaluate()` kết thúc đều ghi đè `summary["eval/..."]` (kể cả lúc đánh giá valid mỗi epoch), nên `eval/*` là kết quả của **lần `evaluate()` cuối cùng**. Lần cuối là test, với `load_best_model=True` mặc định: nạp lại `state_dict` từ file checkpoint, file này chỉ được ghi đè khi NDCG@10 valid cải thiện (`update_flag`). `train.py` còn đặt `model.test = False` trước khi test để mô hình tính lại embedding từ checkpoint đó, thay vì dùng embedding cache của epoch cuối.
  3. Số liệu khớp: seed 2022 có `eval/ndcg@10` 0,0545, khác cả valid epoch cuối (0,0771) lẫn valid tốt nhất (0,0892), nên không phải kết quả valid. Ba seed đều cho `eval/*` khác `valid/*` trong Summary.
  - Chưa chạy lại checkpoint để đo trực tiếp (checkpoint nằm trên server), nên "đúng là checkpoint tốt nhất chứ không phải trọng số epoch cuối" dựa trên đọc mã, không dựa trên đo. Mã đọc là RecBole v1.1.1 tải từ GitHub; chưa so với bản cài trong `envs/lightkg` (cùng số phiên bản và được khóa trong `uv.lock`).
- Chỉ có 3 seed; chưa có LightGCN hay biến thể nào khác. Chưa tách warm/cold. (Pop của RecBole: đã có, mục 3.)
- Checkpoint nằm trên server: `runs/lightkg/gpu/base_s<seed>/checkpoints/` (chưa tải về máy này).

## 2. So sánh nhanh với cấu hình khác: chưa có

Chưa chạy: LightGCN, LightKG không contrastive (`cos_loss=0`), các cấu hình tune. Xem `docs/TASKS.md`; lệnh chạy ở `docs/TRAINING.md` mục 3.

## 3. Baseline Pop (RecBole `Pop` và script `experiments/pop_baselines.py`)

- **Ngày:** 2026-11-25, chạy trên máy local (CPU, Pop không cần GPU).
- **Dữ liệu:** như mục 0 (`train/valid/test.inter` của `lastfm1k`). Pop không có tham số học nên không tune; chỉ số là full-ranking như mọi mô hình khác.
- **Hai cách tính:**
  1. **RecBole `Pop`**: `python -m rec_sys_kg.lightkg.train --model pop --evaluate-test --run-name pop` (cấu hình `configs/common/lastfm1k.yaml` + `configs/pop/lastfm1k.yaml`, tắt lấy mẫu âm vì Pop đếm mọi dòng của batch). Kết quả lưu ở `runs/pop/pop/result.json` (máy local).
  2. **Script tự viết** `experiments/pop_baselines.py` (môi trường `uv` gốc, ~10 giây; kết quả `experiments/results/pop_baselines.json`): điểm item = số lần xuất hiện trong train (hoặc trong phần cuối của train), xếp hạng toàn bộ item, bỏ item user đã có ở tập trước (valid: bỏ item train; test: bỏ item train + valid), trung bình theo user có ≥ 1 positive. Đây là bản chính thức của script tạm trước đây trong scratchpad; chạy lại cho **đúng các số cũ**, nên các số cũ được giữ.

| Biến thể Pop | Valid R@10 | Valid NDCG@10 | Valid MRR@10 | Test R@10 | Test NDCG@10 | Test MRR@10 |
|---|---|---|---|---|---|---|
| RecBole `Pop` (toàn train, đếm kiểu RecBole, xem lưu ý) | 0,0020 | 0,0431 | 0,0958 | 0,0016 | 0,0351 | 0,0839 |
| Toàn bộ train (đếm đúng) | 0,0020 | 0,0431 | 0,0933 | 0,0015 | 0,0340 | 0,0786 |
| **20% tương tác cuối của train** (`pop_last_20pct_inter`, từ 2008-02-18) | 0,0041 | **0,0676** | 0,1413 | 0,0046 | **0,0365** | 0,0856 |
| 5% tương tác cuối của train (`pop_last_5pct_inter`) | 0,0033 | 0,0355 | 0,0739 | 0,0015 | 0,0114 | 0,0276 |
| 20% **khoảng thời gian** cuối của train (`pop_last_20pct_time`, từ ~2008-01) | 0,0042 | 0,0704 | 0,1483 | 0,0046 | 0,0397 | 0,0971 |

(Số user: 669 ở valid, 698 ở test, giống RecBole. Pop không có seed nên là một con số; riêng RecBole `Pop` phụ thuộc nhẹ vào thứ tự xáo batch, xem lưu ý.)

So với LightKG base (trung bình 3 seed): valid 0,0905 so với Pop-20% 0,0676 (+34%); test 0,0536 so với Pop-20% 0,0365 (+47%) và so với Pop toàn train 0,0340 (+58%).

**Lưu ý:**

- **RecBole `Pop` đếm thiếu** (đã kiểm 2026-11-25 bằng cách đọc `item_cnt` trong checkpoint): mã RecBole 1.1.1 tăng đếm bằng `item_cnt[item] = item_cnt[item] + 1` cho cả batch, nên một item xuất hiện nhiều lần trong cùng một batch chỉ được cộng 1. Tổng đếm là 1.610.554 thay vì 1.655.786; item phổ biến nhất được đếm 253 thay vì 295. Thứ hạng vì vậy hơi khác Pop đếm đúng: valid NDCG@10 bằng nhau, nhưng test NDCG@10 0,0351 so với 0,0340. Cả hai đều là "Pop toàn train"; báo cáo nên dùng bản đếm đúng (script) và ghi số RecBole làm đối chiếu, hoặc ngược lại, nhưng ghi rõ bản nào.
- "20% cuối" trong bảng cũ nghĩa là **20% số tương tác cuối** (phân vị 80% của thời điểm), không phải 20% khoảng thời gian; đã xác nhận bằng cách chạy cả hai cách. Biến thể theo khoảng thời gian (dòng cuối) được thêm sau khi đã nhìn valid, nên **không** dùng để thay biến thể chính (tránh chọn baseline theo valid); ghi lại để đầy đủ.
- Pop không phải mô hình được tune; không có cấu hình nào được chọn theo test.
- **Bản dùng trong báo cáo (chốt 2026-11-25):** bản đếm đúng của script (dòng "Toàn bộ train" và "20% tương tác cuối"); số RecBole `Pop` chỉ ghi chú để đối chiếu.

## 4. Mô phỏng gradient của số hạng contrastive (không phải đo trên mô hình thật)

- **Mục đích:** kiểm tra số hạng contrastive item có cho gradient không và lớn cỡ nào so với BPR. Code đọc: `src/rec_sys_kg/lightkg/on_demand.py:366-413` (không có `detach`/`no_grad` nên gradient chảy bình thường).
- **Cách làm:** numpy, batch 2048, `embedding_size` 64, nhiệt độ 0,6, β_i = 1e-7, embedding khởi tạo đều với cận xavier cho N = 130.000 nút (cận ≈ 0,0068; nhân thêm hệ số "scale" để mô phỏng embedding lớn dần). **Đơn giản hóa:** `matrix = 1`, `sim = 1` (chặn trên cho số hạng contrastive); BPR tính trên tích vô hướng trực tiếp (không qua lan truyền đồ thị). Máy local chưa có torch nên không chạy được mô hình thật.

| Scale embedding | Giá trị contrastive item | |grad| mỗi hàng item: contrastive | |grad| mỗi hàng item: BPR | cos trung bình |
|---|---|---|---|---|
| ×1 (khởi tạo) | 0,4286 | 2,2e-4 | 7,7e-6 | ≈ 0 |
| ×10 | 0,4286 | 2,1e-5 | 7,7e-5 | ≈ 0 |
| ×30 | 0,4286 | 9,7e-6 | 2,3e-4 | ≈ 0 |

- **Kết luận (mô phỏng):** lúc đầu gradient contrastive lớn hơn BPR ~30 lần, nhưng khi embedding lớn lên thì BPR chiếm ưu thế. Giá trị ~0,40 là "đáy" (embedding đã gần trực giao, cos trung bình ≈ 0) nên không giảm thêm. Số hạng này vì vậy hoạt động như ràng buộc "rải đều" đã được thỏa, không giúp chống quá khớp ở β_i = 1e-7.
- **Chưa kiểm chứng:** đo gradient thật trên server (xem `TASKS.md`). Giá trị mô phỏng (0,4286) cao hơn giá trị thật (0,4095 → 0,4007) vì `matrix`/`sim` thật nhỏ hơn 1.

## 5. Bảng cold riêng (đánh giá cold-item, phương án B)

- **Ngày:** 2026-11-25. **Script:** `src/rec_sys_kg/lightkg/eval_cold.py` (cách tính ghi đầu file; quy ước ở `EXPERIMENTS.md`).
- **Cách tính:** mỗi user xếp hạng **chỉ** 36.222 bài cold (`cold_tracks.tsv`; mỗi bài có đúng một cạnh `performed_by`, đã kiểm). Positive: `cold_eval_pairs.tsv` (59.178 cặp valid, 55.481 cặp test; 650 / 652 user). Test bỏ khỏi xếp hạng các bài cold user đã nghe ở valid. Chỉ số giống RecBole. Baseline chỉ dùng train (không rò rỉ); hòa điểm phá ngẫu nhiên, lấy trung bình 5 lần.
- **Hạn chế:** tập bài cold chọn theo D12 (≥ 2 user nghe sau t1), tức dùng thông tin giai đoạn đánh giá; số tuyệt đối lạc quan, nhưng mọi phương pháp chịu như nhau.

| Phương pháp | Valid NDCG@10 | Valid R@10 | Valid MRR@10 | Test NDCG@10 | Test R@10 | Test MRR@10 |
|---|---|---|---|---|---|---|
| Ngẫu nhiên | 0,0026 | 0,0002 | 0,0077 | 0,0022 | 0,0002 | 0,0061 |
| Độ phổ biến nghệ sĩ (giống nhau cho mọi user) | 0,0021 | 0,0001 | 0,0042 | 0,0026 | 0,0003 | 0,0058 |
| Bài của nghệ sĩ user hay nghe (đếm lượt nghe nghệ sĩ của user trong train) | 0,0295 | 0,0071 | 0,0598 | 0,0285 | 0,0059 | 0,0524 |
| LightKG base (3 seed) | chưa chạy | | | chưa chạy | | |
| LightGCN | không áp dụng (không chấm được bài cold) | | | | | |

- **Nhận xét (chưa có LightKG):** độ phổ biến nghệ sĩ không hơn ngẫu nhiên, còn "nghệ sĩ user hay nghe" mạnh hơn ~10 lần. Mức này là thước đo LightKG cần vượt để nói KG giúp gợi ý bài cold. Lưu ý: một bài cold trong LightKG nhận tín hiệu chủ yếu qua cạnh tới nghệ sĩ của nó, nên các bài cùng nghệ sĩ có điểm gần nhau.
- **Kiểm tra script:** trên dữ liệu thu nhỏ (60 user), số warm tính lại bằng cùng code khớp RecBole đến 4 chữ số (valid 0,0429 = 0,0429, test 0,0172 = 0,0172), xác nhận cách ánh xạ user/item/entity và cách tính chỉ số.
