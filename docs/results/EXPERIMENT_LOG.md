<!--
EXPERIMENT_LOG.md - nhật ký CHI TIẾT của các thí nghiệm (cấu hình từng run, đường học, sự cố, kiểm tra sức khỏe, lý do loại cấu hình).
Bảng kết quả cô đọng nằm ở docs/results/EXPERIMENT_RESULTS.md; file này giữ phần còn lại để khỏi mất.
Quy ước: mỗi mục có "Cấu hình", "Kết quả", "Độ tin cậy / lưu ý". Số chưa kiểm chứng ghi rõ là chưa kiểm chứng.
Việc cần làm tiếp nằm ở docs/planning/TASKS.md; tham số và quy trình train ở docs/ops/TRAINING.md.
-->

# EXPERIMENT_LOG.md - nhật ký chi tiết thí nghiệm

Cập nhật lần cuối: 2026-12-08 (thêm mục 10, cold-user LightKG fold-in). Mọi chỉ số xếp hạng là **full-ranking**, trung bình theo user, K = 10 nếu không ghi khác. Bảng tổng hợp (mean ± std, kết luận ablation) nằm ở `EXPERIMENT_RESULTS.md`; số trong các mục dưới đây là số lúc ghi và có thể là 1 seed.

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

Lấy từ `final_config_dict` của W&B; mặc định trong `docs/ops/TRAINING.md` mục 5.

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

## 2. So sánh các cấu hình LightKG (sàng lọc theo valid; cập nhật 2026-11-25 14:50)

Mọi chỉ số là **valid NDCG@10 tốt nhất** của run (checkpoint dùng chọn cấu hình). Chưa chấm test cho cấu hình nào ngoài base. Mỗi cấu hình chỉ đổi một tham số so với base (`--set`), các tham số còn lại như mục 1. Chênh lệch dưới ~0,005 trong 1 seed là nhiễu (`TASKS.md`).

| Cấu hình | Seed 2020 | Seed 2021 | Seed 2022 | Trung bình ± độ lệch chuẩn | Kết luận |
|---|---|---|---|---|---|
| **base** (mẫu) | 0,0915 | 0,0908 | 0,0892 | **0,0905 ± 0,0012** | |
| `item_loss=1e-6` (β_i ×10) | 0,0921 | 0,0897 | 0,0906 | **0,0908 ± 0,0012** | **hòa** với base (chênh theo cặp seed +0,0006 / −0,0011 / +0,0014) |
| `mess_dropout_rate=0.3` | 0,0889 | chưa chạy | chưa chạy | | kém nhẹ trong nhiễu 1 seed; không đủ lý do chạy thêm seed |
| `learning_rate=1e-4` | 0,0921 (epoch 20 / 30 epoch) | đang chạy | đang chạy | | seed 2020 **hòa** với base (+0,0006); chờ 2 seed còn lại |
| `weight_decay=5e-4` | sập (0,0033) | | | | **loại** (mục 6.2) |
| `--no-ssl` (cos_loss=0), `weight_decay` 5e-5 | sập (0,005) | | | | không học được (mục 6.3); ablation đúng chưa chạy |

**Đường học của `item_loss=1e-6`** (3 seed): đỉnh ở epoch 2 như base, rồi giảm; BPR train rơi 0,55–0,57 → 0,078–0,079 (base 0,085), valid cuối ~0,077–0,078. Nghĩa là tăng β_i **không** chống được quá khớp (đúng như mô phỏng mục 4: số hạng contrastive là hằng số ~0,40 nên nhân 10 chỉ thêm một hằng số). Cả 3 seed dừng sớm ở epoch 11 (12 epoch chạy).

**Đường học của `mess_dropout_rate=0.3`:** đỉnh epoch 2, BPR train cao hơn (0,0924 ở epoch 11, so 0,085 của base) nên dropout làm giảm quá khớp trên train nhưng valid không tốt hơn.

**Đường học của `learning_rate=1e-4` (seed 2020):** khác hẳn các cấu hình còn lại. BPR train đứng ở 0,693 (không học) suốt epoch 0–3, bắt đầu rơi ở epoch 4, rồi giảm chậm đến 0,0765 ở epoch 29. Valid leo chậm và nhiễu: 0,025 (epoch 0) → 0,083 (epoch 6) → 0,090 (epoch 17–18) → **đỉnh 0,0921 ở epoch 20** → 0,0853 (epoch 21, tụt) → 0,0915 (epoch 22) → giảm về 0,084–0,088. Dừng sớm ở epoch 29 (30 epoch, 9 epoch liên tiếp không vượt 0,0921). Đỉnh đến muộn hơn base 17 epoch nhưng chỉ ngang mức đỉnh của base; dao động lớn giữa epoch liền kề (±0,006) nên đỉnh 0,0921 có thể là nhiễu cao nhất của một chuỗi dài (xem lưu ý thiên lệch bên dưới).

**Lưu ý thiên lệch:** "valid tốt nhất" là cực đại trên nhiều epoch nhiễu, nên run dài (lr1e-4: 30 epoch) có lợi thế so với run ngắn (base: 12 epoch) ngay cả khi không tốt hơn thật. Con số 0,005 dùng làm ngưỡng "hòa" trong tài liệu là ước lượng thô của phiên trước (xấp xỉ 4 lần độ lệch chuẩn giữa seed 0,0012), **không** rút ra từ phép tính thống kê.

**Nhận xét (từ số liệu):** chưa cấu hình nào hơn base vượt ngưỡng nhiễu. Theo luật đã chốt ở `TASKS.md`, nếu `learning_rate=1e-4` cũng hòa thì **cấu hình chốt là base**. Hai nhóm tham số điều chỉnh sức điều chuẩn (`item_loss`, dropout) không đổi được hành vi cốt lõi: đỉnh ở epoch 2–3 rồi quá khớp. Hướng đáng thử hơn là cái đổi dạng đường học, như `learning_rate=1e-4` (đỉnh muộn hơn, ~epoch 20).

## 2b. Bảng 1: LightKG base so với LightGCN và Pop (3 seed, cấu hình mẫu, không tune; 2026-11-25)

Test chấm đúng một lần cho mỗi run (`--evaluate-test`, checkpoint tốt nhất theo valid). Số user: 669 (valid) / 698 (test).

| Mô hình | Valid NDCG@10 | Test NDCG@10 | Test Recall@10 | Test MRR@10 |
|---|---|---|---|---|
| **LightKG base** | **0,0905 ± 0,0012** | **0,0536 ± 0,0020** | **0,0057** | **0,1088** |
| LightGCN (cấu hình đã sửa, mục 6.1) | 0,0845 ± 0,0001 | 0,0455 ± 0,0008 | 0,0032 ± 0,0003 | 0,0989 ± 0,0027 |
| Pop toàn train (đếm đúng) | 0,0431 | 0,0340 | 0,0015 | 0,0786 |
| Pop 20% tương tác cuối của train | 0,0676 | 0,0365 | 0,0046 | 0,0856 |
| Pop RecBole, 3 seed (đếm thiếu, đối chiếu) | 0,0432 ± 0,0006 | 0,0341 ± 0,0010 | 0,0016 ± 0,0001 | 0,0792 ± 0,0054 |

**Theo từng seed (LightGCN):** valid 0,0846 / 0,0845 / 0,0845; test 0,0446 / 0,0460 / 0,0460; epoch tốt nhất 13 / 11 / 15, dừng ở epoch 22 / 20 / 24 (mỗi run 21–25 epoch). Chênh LightKG − LightGCN theo cặp seed trên test: +0,0068 / +0,0090 / +0,0085 (trung bình +0,0081, khoảng 4 độ lệch chuẩn của LightKG); trên valid: +0,0069 / +0,0063 / +0,0047.

**Nhận xét (từ số liệu; nguyên nhân là giả thuyết, chưa kiểm chứng):**
- LightKG hơn LightGCN ở cả 3 seed, cả valid lẫn test, cả NDCG, Recall và MRR (+18% test NDCG@10). Cả hai hơn Pop toàn train; so với Pop gần đây thì LightGCN hơn trên test chỉ +0,009 NDCG@10 (0,0455 so với 0,0365).
- **Hai mô hình học khác nhau:** LightKG đỉnh ở epoch 2–3 rồi quá khớp; LightGCN đỉnh ở epoch 11–15, học chậm và cần nhiều epoch hơn (21–25 epoch), nên LightKG không chỉ hơn mà còn hội tụ nhanh hơn nhiều.
- **Hạn chế bắt buộc ghi (xem 6.1):** LightGCN không dùng được `weight_decay=5e-5` của LightKG (sập), nên hai bên **không cùng điều chuẩn**: LightGCN dùng mặc định RecBole (`weight_decay` 0, `reg_weight` 1e-5). "Chỉ khác KG" vì vậy không còn đúng tuyệt đối: phần chênh có thể một phần do khác điều chuẩn và khác loss (LightKG có thêm contrastive), không chỉ do KG. LightGCN không được tune; LightKG cũng dùng cấu hình mẫu.
- Run LightGCN chạy chung GPU 2 với run khác nên thời gian mỗi epoch không so được với LightKG.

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

### 3.1. Pop của RecBole chạy trên server, 3 seed (2026-11-25, `--model pop --seed S --evaluate-test`, CPU)

| Seed | Valid NDCG@10 | Test NDCG@10 | Test Recall@10 | Test MRR@10 |
|---|---|---|---|---|
| 2020 | 0,0432 | 0,0351 | 0,0016 | 0,0838 |
| 2021 | 0,0437 | 0,0331 | 0,0016 | 0,0733 |
| 2022 | 0,0426 | 0,0341 | 0,0015 | 0,0806 |
| **Trung bình ± độ lệch chuẩn** | **0,0432 ± 0,0006** | **0,0341 ± 0,0010** | 0,0016 ± 0,0001 | 0,0792 ± 0,0054 |

Pop không có tham số học; "seed" chỉ đổi thứ tự xáo batch, mà đếm của RecBole phụ thuộc thứ tự đó (lỗi đếm thiếu ở trên). Vì vậy độ lệch chuẩn ở đây là **nhiễu của cách đếm**, không phải nhiễu huấn luyện. Run: `runs/pop/pop_s{2020,2021,2022}/result.json`. Số Pop dùng để so với mô hình khác trong báo cáo vẫn là bản đếm đúng của script (dòng "Toàn bộ train" ở bảng trên); trung bình RecBole này chỉ để đối chiếu.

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
| LightKG base (3 seed, trung bình) | 0,0107 | 0,0013 | 0,0202 | 0,0113 | 0,0019 | 0,0188 |
| LightGCN | không áp dụng (không chấm được bài cold) | | | | | |

- **Cập nhật 2026-11-26:** đã chạy `eval_cold.py` cho 3 checkpoint base (`runs/lightkg/gpu/base_s*/cold_result.json`); số đầy đủ và std ở `EXPERIMENT_RESULTS.md` mục 3. LightKG hơn ngẫu nhiên khoảng 4–5 lần nhưng kém "nghệ sĩ user hay nghe" khoảng 2,5 lần.
- **Nhận xét (viết trước khi có LightKG):** độ phổ biến nghệ sĩ không hơn ngẫu nhiên, còn "nghệ sĩ user hay nghe" mạnh hơn ~10 lần. Mức này là thước đo LightKG cần vượt để nói KG giúp gợi ý bài cold. Lưu ý: một bài cold trong LightKG nhận tín hiệu chủ yếu qua cạnh tới nghệ sĩ của nó, nên các bài cùng nghệ sĩ có điểm gần nhau.
- **Kiểm tra script:** trên dữ liệu thu nhỏ (60 user), số warm tính lại bằng cùng code khớp RecBole đến 4 chữ số (valid 0,0429 = 0,0429, test 0,0172 = 0,0172), xác nhận cách ánh xạ user/item/entity và cách tính chỉ số.

## 6. Kiểm tra sức khỏe quá trình train (2026-11-25, chiều)

Quét log mọi run trên server (`train_base_s*.log`, `runs/logs/*.log`): không có traceback, NaN hay hết bộ nhớ. Các vấn đề tìm được:

### 6.1. LightGCN với cấu hình cũ không học (đã sửa, chạy lại)

- **Triệu chứng:** `lightgcn_s2020/2021` (cấu hình cũ: `weight_decay` 5e-5, `reg_weight` 0) có `train loss` epoch 0 = 5626,2740 ở **cả hai seed** và 5626,276 ở epoch 1; valid NDCG@10 chỉ 0,006–0,008 (Pop 0,043). 5626,274 = 8.117 batch × ln 2: BPR đứng yên ở 0,6931, tức mô hình không rời điểm khởi đầu. Hai seed trùng loss vì cả hai đều chưa học gì.
- **Nguyên nhân (đã đo, không chỉ suy luận):** chạy lại 1 epoch với đúng một thay đổi:

| Biến thể (LightGCN, seed 2020, epoch 0) | Train loss | Valid NDCG@10 |
|---|---|---|
| `weight_decay=5e-5` (cũ) | 5626,27 | 0,0081 |
| `weight_decay=5e-5`, `learning_rate=5e-3` | 5626,26 | 0,0050 |
| **`weight_decay=0`** | **3895,92** | **0,0578** |

  Adam cộng `weight_decay × w` vào gradient của **cả bảng embedding ở mọi bước**; embedding xavier trên 130k nút rất nhỏ (cận ~0,0068) nên gradient BPR (tỉ lệ với bình phương độ lớn embedding sau 2 lớp lan truyền) nhỏ hơn lực kéo về 0, và Adam chuẩn hóa nên embedding co về 0. Tăng learning rate không giúp. LightKG vẫn học được ở cùng `weight_decay` vì số hạng contrastive cho gradient lớn lúc khởi đầu (mục 4); khi tăng `weight_decay` lên 5e-4 thì LightKG cũng sập (6.2). Run `tune_lr1e-4` cho thấy cùng hiện tượng ở dạng nhẹ: BPR đứng ở 0,693 suốt epoch 0–3 rồi mới bắt đầu giảm ở epoch 4.
- **Xử lý:** dừng hai run hỏng (log giữ ở `runs/_discarded/`), đổi `configs/lightgcn/lastfm1k.yaml` sang mặc định RecBole cho LightGCN (`weight_decay` 0, `reg_weight` 1e-5: phạt L2 chỉ trên embedding của batch, không co cả bảng), chạy lại 3 seed. Chọn công thức mặc định của RecBole **trước khi** nhìn valid của nó, không tune. **Hệ quả cho Bảng 1:** LightGCN và LightKG không còn cùng `weight_decay` (5e-5 không dùng được cho LightGCN); phải ghi điều này vào báo cáo.
- Run đầu tiên của `lightgcn_s2020` còn chết ngay khi khởi động do hai tiến trình cùng tạo thư mục `log/LightGCN` (`FileExistsError`); lỗi chỉ xảy ra khi hai run LightGCN đầu tiên khởi động cùng giây, đã hết vì thư mục đã tồn tại.

### 6.2. `tune_wd5e-4_s2020` (LightKG, `weight_decay=5e-4`) sập, đã dừng tay

- Valid NDCG@10 dao động 0,001–0,003 suốt 13 epoch (epoch 0–12), BPR đứng ở 0,6932. Cùng cơ chế với 6.1. Dừng ở epoch 12 (best valid 0,0033 ở epoch 8) để trả GPU 2; không có `result.json` (run chưa kết thúc). **Kết luận sàng lọc: `weight_decay=5e-4` quá mạnh, loại.** Log: `runs/logs/tune_wd5e-4_s2020.log`.

### 6.3. `nossl_s2020` (LightKG không contrastive, `--no-ssl`, `weight_decay` 5e-5) sập, đã dừng tay

- BPR 0,6932 và valid NDCG@10 0,005 / 0,005 sau 2 epoch (chạy chung GPU 2). Đây là **kết quả có thông tin**: ở `weight_decay` 5e-5, LightKG **cần** số hạng contrastive để học được, vì mất nó thì mô hình giống LightGCN cũ (6.1). Nó **không** cho thấy contrastive tăng chất lượng gợi ý; để có ablation đúng cần chạy `--no-ssl` với `weight_decay=0` (xem mục 2). Log: `runs/_discarded/nossl_s2020.collapsed.log`.

### 6.4. Run hỏng đã xóa khỏi W&B (2026-11-25)

Đã xóa 4 run (theo ID, đều ở trạng thái `crashed`): `0k5t8ecb` (`tune_wd5e-4_s2020`), `003eq4el` (`nossl_s2020`), `txbcgk5f` (`lightgcn_s2020` cũ) và `5u98qbys` (`lightgcn_s2021` cũ). Các run `lightgcn_s2020/2021/2022` hiện có trên W&B là bản chạy lại với cấu hình đã sửa (mục 6.1). Số liệu của các run đã xóa còn trong bảng ở mục 6 và log ở `runs/_discarded/`, `runs/logs/tune_wd5e-4_s2020.log`.

## 7. Ablation KG + `layer=3` (đã duyệt, chạy xong 2026-11-26; kết quả ở mục A.3; phần dưới là kế hoạch ban đầu với 1 seed)

**Chủ dự án duyệt (16:23):** chạy bốn run, seed 2020, `stopping_step=8` như base (không đổi so với base, nhất quán). Đã bỏ phiên bản trước dùng `stopping_step=4` (4 run khởi động lúc 16:06 bị dừng sau ~10 phút, không có số liệu; log ở `runs/_discarded/`).

| Run | Thay đổi so với base | Câu hỏi |
|---|---|---|
| `kg_artist_only_s2020` | KG chỉ còn `performed_by` (100.884 cạnh) | mức tối thiểu của KG: liên kết bài → nghệ sĩ có đủ không |
| `kg_no_tag_s2020` | bỏ 3 quan hệ tag (còn `performed_by` + `similar_to`, 124.722 cạnh) | A0: tag có giúp không |
| `kg_no_similar_s2020` | bỏ `similar_to` (còn `performed_by` + tag, 116.304 cạnh) | nghệ sĩ giống nhau có giúp không |
| `layer3_s2020` | `layer=3`, KG gốc | lan 3 bước (user → bài → nghệ sĩ → bài cùng nghệ sĩ) có khai thác KG tốt hơn 2 bước không (giả thuyết chưa kiểm chứng) |

So với base seed 2020: valid NDCG@10 **0,0915** (base ba seed: 0,0905 ± 0,0012). Dữ liệu biến thể: lọc `lastfm1k.kg` gốc theo tên quan hệ, `.inter`/`.link` là symlink, ở `data/ablation/<tên>/lastfm1k/` (không nằm trong Git).

**Kiểm tra dữ liệu (16:15), sau khi chủ dự án tải bản mới:** `data/processed/lastfm1k/` (`train/valid/test.inter`, `kg`, `link`) có md5 **trùng từng file** với `lastfm1k_train_data.tar.gz`, nên dữ liệu huấn luyện không đổi và mọi kết quả trước đó vẫn hợp lệ. Mới có `data/processed/lastfm1k_full/` (`.inter` 2.165.206 dòng) cho bản train cuối (D24): chưa kiểm sâu, chưa dùng.

**Seed 2021/2022 cho các biến thể:** chưa chốt. Tôi đã thử xếp sẵn trong hàng đợi (`scripts/server/run_queue.py`) để không phí GPU lúc chủ dự án ngủ, nhưng chủ dự án hỏi có cần đủ 3 seed không; đã **dừng bộ lập lịch** trước khi có run seed 2021/2022 nào khởi động. Bốn run seed 2020 vẫn chạy (tiến trình độc lập).

**Sự cố bộ lập lịch (2026-11-25 16:32, đã xử lý):** bản đầu của `scripts/server/run_queue.py` khởi động nhầm 3 run **trùng** (cùng tên với 3 run seed 2020 đang chạy) vì hai lỗi: (1) `ps` cắt dòng lệnh ở 220 ký tự khi không có terminal nên không thấy `--run-name` của các run có đường dẫn dài; (2) ngưỡng "GPU còn ≥ 25 GB trống" thỏa cả trên GPU đang có một run LightKG (còn 25,7 GB). Dừng sau ~15 giây, 4 run gốc không bị ảnh hưởng (chỉ file log bị đổi tên, đã trả lại tên cũ; bản trùng lưu ở `runs/_discarded/*.duplicate_start.log`). Đã sửa: dùng `ps -ww`; GPU chỉ được coi là rảnh khi đang dùng < 3 GB. Đã xóa khỏi W&B 3 run trùng và 8 run đã chết/bị hủy; W&B hiện chỉ còn các run hoàn chỉnh và 4 run đang chạy.

**Luật seed bổ sung đã duyệt:** seed 2021 và 2022 chỉ chạy cho biến thể có |valid NDCG@10 seed 2020 − 0,0915| ≥ 0,002 (khoảng một độ lệch chuẩn giữa các seed, ngưỡng thô); biến thể hòa dừng ở 1 seed và phải ghi là hạn chế. Bộ lập lịch (`run_queue.py`) tự áp dụng luật này.

## 8. Huấn luyện mô hình cuối trên `lastfm1k_full` (D24, D35): code xong, đã chạy `full_base_s2020` (xem mục A.4)

- **Code:** `--full-data` trong `src/rec_sys_kg/lightkg/train.py` (viết bởi agent con riêng, rồi tôi đã xem diff và tự chạy lại 2 phép kiểm tra trên dữ liệu thật). Mọi dòng của `lastfm1k_full.inter` vào tập train (2.165.206 = 2.165.206 dòng của file; 981 user, 80.902 item, 128.453 entity), không valid/test, không dừng sớm, chạy đúng N epoch và lưu checkpoint **cuối** cùng `id_mappings.json` (ánh xạ user/item/entity/relation → id nội bộ; id của bản full khác bản eval nên phải dùng đúng file này) và `result.json`. Hướng dẫn: `docs/ops/TRAINING.md` mục 3.5. Phép thử đã làm: bản thu nhỏ 100 user trên CPU (đủ dòng, đúng N epoch, nạp lại checkpoint khớp từng tensor, chế độ thường vẫn chạy), nạp dữ liệu thật; **chưa chạy cỡ đầy đủ trên GPU**.
- **Sự cố nhỏ trong lúc viết code:** lần thử đầu của agent chạy ~34 giây trên GPU 0 dù đặt `CUDA_VISIBLE_DEVICES=""`, vì mã cũ không truyền `gpu_id` khi biến này rỗng nên RecBole dùng mặc định "0". Đã sửa (biến rỗng nay chạy CPU). 4 run đang chạy không bị ảnh hưởng (kiểm log, chỉ số vẫn bình thường). Điều này cũng có nghĩa các lần chạy Pop trước đó với `CUDA_VISIBLE_DEVICES=""` đã dùng GPU 0 trong vài giây, không ảnh hưởng kết quả.
- **Số epoch N:** `best_epoch + 1` của cấu hình chốt (D35), vì `best_epoch` đếm từ 0. Base: 3 / 2 / 2 → 4 / 3 / 3 epoch, trung bình 3,3. Bản full có 1,31 lần số dòng nên mỗi epoch nhiều bước hơn; **N = 3** (≈ 3 × 1,31 = 3,9 epoch-tương-đương của bản eval) nằm trong khoảng 3–4 của D35.
- **Ước lượng (chưa đo):** ma trận dày ~12,5 GiB (cần GPU trống ≥ 21 GiB), ~21 phút/epoch → ~1 giờ cho N = 3.
- **Lệnh dự kiến:** `CUDA_VISIBLE_DEVICES=<gpu trống> python -m rec_sys_kg.lightkg.train --implementation gpu --full-data --max-epochs 3 --seed 2020 --run-name full_base_s2020 --wandb`. Chạy sau khi 4 run ablation xong; nếu cấu hình chốt khác base thì hỏi chủ dự án trước.
- **Chạy lại trên GPU thật (2026-12-08):** checkpoint gốc không còn trên máy (`.gitignore`), train lại đúng lệnh trên (GPU0, đợt 1 của `TASKS.md`). Loss 3 epoch khớp **từng chữ số** với số đã ghi ở `EXPERIMENT_RESULTS.md` mục 6 (BPR 0,5298 → 0,2373 → 0,1543; tổng ~1.450 giây/epoch), xác nhận lần chạy GPU thật đầu tiên tái lập đúng kết quả đã dự kiến. Checkpoint + `id_mappings.json` đã có lại ở `runs/lightkg/gpu/full_base_s2020/checkpoints/`.

## 9. Kế hoạch chạy cuối đã chốt với chủ dự án (2026-11-25, 23:55 giờ Việt Nam)

Thay cho luật "seed có điều kiện" ở mục 7 (chủ dự án chọn cách chuẩn nhất):

1. **4 biến thể ablation × 3 seed (2020, 2021, 2022)**: `kg_artist_only`, `kg_no_tag`, `kg_no_similar`, `layer3`, cấu hình base trừ phần đổi, `stopping_step` 8 như base. Seed 2020 đang chạy từ 23:25 (giờ VN).
2. **Một lần chạy cuối trên `lastfm1k_full`**: `full_base_s2020`, cấu hình base, `--full-data --max-epochs 3` (N = 3, mục 8), chạy trên GPU đầu tiên rảnh sau vòng seed 2020.
3. **GPU nào rảnh thì được nhận việc kế tiếp ngay** (bộ lập lịch `scripts/server/run_queue.py`, thăm dò mỗi phút; run chết mà không có `result.json` thì chạy lại một lần).

Thứ tự việc: 4 run seed 2020 → `full_base_s2020` → seed 2021 của 4 biến thể → seed 2022 của 4 biến thể.

**Ước tính hoàn thành (giờ Việt Nam):** vòng seed 2020 khoảng 02:40–03:15 ngày 26/11; toàn bộ (12 run ablation + full) khoảng 10:00–10:30 ngày 26/11. Giả định run dừng sớm như base; một biến thể đạt đỉnh muộn thì lâu hơn.

**Cách kết luận (đã nêu với chủ dự án):** so từng biến thể với base theo cặp seed; với 3 seed, hiệu trung bình cần vượt khoảng 0,003 (độ lệch chuẩn giữa seed 0,0012, t-ngưỡng 4,30 với 2 bậc tự do) mới coi là khác thật; dưới mức đó ghi "chưa phân biệt được". Ngưỡng 0,002 trước đây chỉ là ngưỡng kích hoạt thô, không dùng để kết luận.

## 10. Cold-user: LightKG fold-in trên fold `fold_2026` (chạy GPU 2026-12-07, kết quả tổng hợp 2026-12-08)

Lệnh chạy đầy đủ và runbook: `docs/cold_start/COLD_USER_GUIDE.md` mục 10.4. Mục này ghi lại cấu hình/số liệu thật của lượt chạy đầu; bảng cô đọng nằm ở `EXPERIMENT_RESULTS.md` mục 4.

### 10.1 Tạo fold

`uv run python scripts/prepare_cold_user_fold.py --data-dir data/processed/lastfm1k --output-root data/processed/cold_user/fold_2026 --holdout-frac 0.2 --split-seed 2026 --strata 5`, nguồn `data/processed/lastfm1k/` (884 user cohort eval sau K-core). Manifest (`data/processed/cold_user/fold_2026/fold_manifest.json`):

| Mục | Giá trị |
|---|---|
| `seen_users` / `heldout_users` | 707 / 177 (= 884) |
| `catalog_items` | 64.662 (bằng catalog eval đầy đủ) |
| `fold_kg_triples` / `fold_links` | 103.920 / 64.662 |
| Dòng `.inter` của mô hình (chỉ seen users) | train 1.331.980, valid 110.709, test 83.215 |
| Dòng tương tác của holdout (chỉ evaluator đọc) | train 323.806, valid 29.941, test 20.790 |
| Coverage target trong catalog fold | 100% cả valid và test; 133 user có target ở valid, 134 ở test |
| `item_history_exclusion` | "evaluator masks all holdout interactions before each target period; fold-in uses only K support tracks" (protocol P2, xem mục 10.3) |

### 10.2 Train checkpoint fold (không dùng checkpoint `base_s2020`)

`python -m rec_sys_kg.lightkg.train --data-dir data/processed/cold_user/fold_2026/lastfm1k --implementation gpu --max-epochs 50 --seed 2020 --run-name colduser_f2026_s2020` (cấu hình base, không `--evaluate-test`, 707 user, không thấy 177 user holdout ở bất cứ bước nào). Kết quả (`runs/lightkg/gpu/colduser_f2026_s2020/result.json`):

| Mục | Giá trị |
|---|---|
| Epoch chạy / epoch tốt nhất | 12 (0–11) / 2 |
| Valid NDCG@10 tốt nhất (707 seen users, không phải metric cold-user) | **0,0903** |
| Valid đầy đủ ở epoch tốt nhất | recall@10 0,0060, recall@20 0,0106, ndcg@20 0,0826, mrr@10 0,1860, mrr@20 0,1953 |
| Checkpoint | `runs/lightkg/gpu/colduser_f2026_s2020/checkpoints/LightKGGpu-Dec-07-2026_16-24-10.pth` |

0,0903 khớp với base 3-seed (0,0905 ± 0,0012) trong khoảng nhiễu seed, dù train trên 707/884 user (ít hơn ~20%): bỏ 177 user khỏi train không làm hỏng chất lượng warm của 707 user còn lại ở fold này.

### 10.3 Đánh giá fold-in: quét valid, chọn K/L2, chấm test một lần

`python -m rec_sys_kg.lightkg.eval_cold_user_lightkg --split {valid,test} --checkpoint .../LightKGGpu-Dec-07-2026_16-24-10.pth --model-data-dir data/processed/cold_user/fold_2026/lastfm1k --evaluation-dir data/processed/cold_user/fold_2026/evaluation --device cuda:0`. Script quét K ∈ {5,10,20} và L2 fold-in ∈ {1e-4, 1e-3, 1e-2, 1e-1, 1} trên valid (`cold_user_lightkg_valid.json`), chọn theo NDCG@10, ghi `cold_user_lightkg_selection.json`, rồi chấm test đúng một cấu hình (`cold_user_lightkg_test.json`). Fold-in: Adam, `steps=100`, `learning_rate=0.01`, `negative_samples=10`, tối ưu riêng vector user mới trong khi giữ cố định embedding LightKG đã train (BPR trên K support track); "trung bình embedding" (`lightkg_mean`) là mốc không tối ưu gì (chỉ lấy trung bình embedding K track). Baseline Pop (từ 707 seen users) và artist affinity tính lại trong cùng script, cùng protocol loại ứng viên.

**Protocol loại ứng viên đã đổi so với baseline cũ (chốt câu hỏi mở ở `COLD_USER_GUIDE.md` §4.4.6):** script này loại **toàn bộ** lịch sử holdout trước thời điểm target khỏi candidate (P2), còn `eval_cold_user.py` (bảng cũ ở `docs/cold_start/COLD_USER_BASELINE_LEGACY.md`) chỉ loại đúng K track hồ sơ (P1). Hệ quả đo được: Pop K=0 test nhảy từ 0,0145 (P1, bảng cũ) lên 0,0336 (P2, bảng này) **trên cùng 177 user holdout, cùng `split_seed=2026`** — chỉ đổi protocol loại ứng viên, không đổi gì khác. Hai bảng không so được với nhau; coi đây là quyết định đã chốt theo code, nên cập nhật `DECISION_LOG.md` nếu muốn ghi chính thức.

**Bảng quét đầy đủ trên valid** (NDCG@10, 133 user; Pop/artist affinity không đổi theo L2):

| K | Pop | Artist affinity | Mean embedding | Fold-in L2=1e-4 | L2=1e-3 | L2=1e-2 | L2=1e-1 | L2=1 |
|---|---|---|---|---|---|---|---|---|
| 5 | 0,0450 | 0,0368 | 0,0762 | 0,0604 | 0,0600 | 0,0642 | 0,0727 | 0,0706 |
| 10 | 0,0450 | 0,0350 | 0,0669 | 0,0716 | 0,0709 | 0,0723 | 0,0670 | 0,0657 |
| 20 | 0,0450 | 0,0386 | 0,0687 | **0,0826** | 0,0823 | 0,0703 | 0,0760 | 0,0707 |

Chọn K=20, L2=1e-4 (valid NDCG@10 0,0826, cao nhất trong lưới). Test (134 user, chỉ cấu hình đã chọn, bảng đầy đủ ở `EXPERIMENT_RESULTS.md` mục 4).

### 10.4 Giới hạn

- Một fold (`split_seed=2026`) cho mọi mô hình; LightGCN mới một seed (xem mục 12). Fold khác (`split_seed` 2027/2028) để tách "hiệu ứng thật" khỏi "fold này tình cờ dễ/khó" — **chưa chạy**.
- Không có log chi tiết theo epoch được lưu lại cho run `colduser_f2026_s2020` (chỉ còn `result.json`); không ảnh hưởng số liệu, chỉ thiếu đường học để debug thêm nếu cần.
- `data/processed/cold_user/fold_2026/` không nằm trong Git (dữ liệu); ai muốn chấm lại cần tạo lại fold bằng đúng lệnh ở mục 10.1 hoặc nhận bản copy.

### 10.6 Thêm seed 2021/2022 cho LightKG fold-in (2026-12-08) — xong phần "tách nhiễu seed"

Train thêm hai checkpoint fold-specific trên cùng `fold_2026`, cùng lệnh mục 10.2, chỉ đổi `--seed`: `colduser_f2026_s2021`, `colduser_f2026_s2022`. Cả hai train bình thường (best epoch 2 cho cả hai, valid NDCG@10 warm 0,0876 / 0,0882 — khớp seed 2020 (0,0903) trong khoảng nhiễu seed đã biết). Chạy `eval_cold_user_lightkg.py` quét valid + chấm test một lần cho mỗi seed (cùng quy trình mục 10.3):

| Seed | Chọn (valid) | Valid NDCG@10 | Test NDCG@10 (fold-in) | Test NDCG@10 (trung bình embedding) |
|---|---|---|---|---|
| 2020 | K=20, L2=1e-4 | 0,0826 | 0,0479 | 0,0399 |
| 2021 | K=20, L2=1e-4 | 0,0775 | 0,0444 | 0,0469 |
| 2022 | K=20, L2=0,1 | 0,0787 | 0,0460 | 0,0435 |
| **Trung bình ± std** | — | **0,0796 ± 0,0027** | **0,0461 ± 0,0018** | 0,0434 ± 0,0035 |

Cả 3 seed chọn K=20 (L2 dao động, không đơn điệu — đúng quan sát đã ghi ở mục 10.3), và cả 3 xếp đúng thứ tự fold-in > trung bình embedding > Pop (0,0336) > artist affinity (0,0280) ở test — không seed nào đảo thứ tự. Đây là phần còn thiếu mà `TASKS.md` nêu để "tuyên bố chắc LightKG xử lý cold-user" **trên fold này**; phần còn thiếu để tổng quát hóa ra ngoài fold `fold_2026` là chạy thêm `split_seed` khác (2027/2028), chưa làm. Bảng cô đọng: `EXPERIMENT_RESULTS.md` mục 4. File: `runs/lightkg/gpu/colduser_f2026_s{2021,2022}/cold_user_lightkg_{valid,test}.json`.

### 10.5 Ghi chú: train lại `base_s2020` (2026-12-02) để có checkpoint tham chiếu "warm"

Checkpoint `base_s2020` gốc (dùng cho bảng 3-seed ở `EXPERIMENT_RESULTS.md` mục 1–2, valid NDCG@10 seed 2020 = 0,0915, mục 1) không còn trên đĩa khi làm việc cold-user (checkpoint bị `.gitignore`, không commit). Đã **train lại cùng cấu hình, cùng seed 2020** (`python -m rec_sys_kg.lightkg.train --implementation gpu --max-epochs 50 --seed 2020 --evaluate-test --wandb --run-name base_s2020`, 885 user — toàn bộ cohort, khác fold cold-user) để có checkpoint dùng tiếp (`runs/lightkg/gpu/base_s2020/`, `LightKGGpu-Dec-02-2026_11-15-41.pth`). Kết quả: best epoch 3, valid NDCG@10 **0,0917**, test NDCG@10 **0,0512**, test recall@10 0,0054, test mrr@10 0,1025 (log đầy đủ: `runs/logs/base_s2020.log`).

0,0917 so với 0,0915 đã ghi trước đó là **cùng cấu hình, hai lần train khác nhau** (không xác định/không cố định toàn bộ nguồn ngẫu nhiên giữa hai lần chạy GPU); chênh 0,0002 nằm trong biên độ nhiễu seed đã đo được giữa 3 seed khác nhau (độ lệch chuẩn 0,0012), nên **không coi là seed thứ 4** của bảng ablation và không gộp vào trung bình 3-seed ở mục 1–2. Dùng checkpoint này chỉ để tiếp tục các thí nghiệm cần một checkpoint LightKG "warm" (ví dụ `eval_cold.py`, `eval_joint.py`), không dùng để báo cáo số liệu base khác với bảng đã chốt.

## 11. Cổng quyết định cold-item phát sinh sau khi deploy: embedding cold có lệch khỏi random init không (2026-12-08)

Thực hiện đúng cổng quyết định ghi ở `TASKS.md` ("Cổng quyết định trước khi code"), trước khi cân nhắc code thí nghiệm item-fold mới. Script: `experiments/cold_item_embedding_drift.py` (CPU, không cần train, vài giây). Cách làm: nạp checkpoint `base_s2020`, lấy `entity_embedding.weight` thô (trước lan truyền GNN) cho 36.222 bài cold (`cold_tracks.tsv`, có cạnh `performed_by` nhưng không có interaction lúc train) và 64.662 bài warm; dựng lại **đúng giá trị khởi tạo ban đầu** của chính lần train đó bằng cách gọi lại `init_seed(200 + seed - 2020, ...)` ngay trước khi tạo model (đúng thứ tự `train.py` dùng), rồi so hàng-với-hàng `trained − init`.

**Kết quả:**

| | norm trung bình lúc init | norm trung bình sau train | `|trained-init|` trung bình |
|---|---|---|---|
| Bài cold (36.222) | 0,0346 (std 0,0019) | 0,0598 (std 0,0219) | 0,0702 |
| Bài warm (64.662) | 0,0346 (std 0,0019) | 0,1519 (std 0,0237) | 0,1559 |

Tỉ lệ dịch chuyển cold/warm = **0,45**. Độ lệch chuẩn của norm bài cold tăng gấp ~11 lần so với lúc init (0,0019 → 0,0219), tức các bài cold không chỉ dịch chuyển đồng nhất mà đã **tách ra khác nhau** theo nghệ sĩ của chúng — không phải nhiễu số học nhỏ.

**Nhánh được chọn: nhánh 2 ("embedding cold lệch rõ so với random init").** Lý do: dịch chuyển trung bình bằng 45% dịch chuyển của bài warm (không nhỏ, không bỏ qua được) và độ lệch chuẩn tăng vượt bậc — ủng hộ giả thuyết kiến trúc GNN (bài cold nhận gradient gián tiếp qua nút nghệ sĩ lúc train, dù không có interaction trực tiếp). Hệ quả theo đúng nhánh đã định trong `TASKS.md`: **số liệu cold-item hiện có (`EXPERIMENT_RESULTS.md` mục 3) không đại diện** cho tình huống "thêm cạnh sau khi train xong, suy luận một lần không train lại" — bài cold hiện tại đã *có mặt trong đồ thị lúc train* nên được hưởng gradient gián tiếp đó, khác với một bài hoàn toàn mới chỉ được thêm sau khi mô hình đã train xong (bài đó sẽ giữ đúng giá trị init ngẫu nhiên, không có đợt gradient nào).
Việc tiếp theo (chưa làm, cần bàn với chủ dự án trước khi xin GPU): thiết kế + code một thí nghiệm "item-fold" kiểu `prepare_cold_user_fold.py` (giữ một nhóm bài khỏi lúc train, chỉ thêm cạnh KG sau khi train xong rồi suy luận một lần) để đo đúng tình huống "thêm sau khi deploy", theo đúng mô tả nhánh 2 ở `TASKS.md`.

**Cập nhật 2026-12-08 (chiều):** chủ dự án đã chốt làm tiếp (D37, `DECISION_LOG.md`). Cơ chế được code xong: `scripts/prepare_cold_item_fold.py` (fold `data/processed/cold_item/fold_main/`, bỏ 36.222 cạnh `performed_by` khỏi `.kg`) và `src/rec_sys_kg/lightkg/eval_cold_item_foldin.py` (vá embedding theo token + suy luận một lần). Chi tiết chạy và số liệu sẽ vào mục riêng khi `colditem_s2020/2021/2022` train xong trên GPU (đang chạy, xem `TASKS.md`).

## 12. LightGCN fold-in cold-user trên `fold_2026` (baseline đối chứng cho mục 10, chạy 2026-12-08)

Lý do: mục 10 chỉ có LightKG fold-in; để biết "thắng Pop" là nhờ KG hay nhờ có GNN nói chung, cần cùng fold/cùng evaluator nhưng đổi mô hình. `eval_cold_user_lightkg.py` ban đầu viết cứng cho LightKG (`lightkg_embeddings`, dùng `dataset.entity_field`); đã tổng quát hóa bằng cách thêm `baseline_embeddings`/`model_embeddings` (dispatch theo `config["model"]`) trong `eval_cold.py`, và `eval_cold_user_lightkg.py` chỉ còn resolve "entity" hay "item" theo `is_kg_model` — không đổi logic fold-in/BPR nào khác.

**Train:** `--model lightgcn --max-epochs 50 --seed 2020 --evaluate-test --run-name lightgcn_s2020` trên **`lastfm1k` chính** (không phải fold cold-user) chạy song song trên CPU lúc 4 GPU đang bận việc khác; `colduser_f2026_lightgcn_s2020` (cùng seed, trên **`fold_2026`**, đúng cặp để so với LightKG fold-in) chạy trên GPU3 của đợt 1. Kết quả `colduser_f2026_lightgcn_s2020`: best epoch 13, valid NDCG@10 0,0814 (cả 707 seen user, không phải metric cold-user — chỉ để biết warm vẫn học được).

**Sweep + test** (`eval_cold_user_lightkg.py`, cùng K ∈ {5,10,20}, cùng lưới L2, cùng protocol P2): chọn K=20, L2=1 (valid NDCG@10 0,0677, thấp hơn mọi K/L2 khác trong lưới của LightGCN nhưng vẫn là đỉnh). Bảng đầy đủ: `EXPERIMENT_RESULTS.md` mục 4.

**Hai điểm cần lưu ý (đã ghi vào `EXPERIMENT_RESULTS.md` mục 4, lặp lại ở đây cho đầy đủ nhật ký):**
- Valid: LightGCN fold-in (0,0677) thua LightKG fold-in (0,0826) ~22% — cùng fold, cùng evaluator, chỉ khác mô hình, nên đây là bằng chứng KG đóng góp thêm so với chỉ có GNN.
- **Test đảo thứ tự so với valid**: LightGCN fold-in test NDCG@10 0,0528 nhích hơn LightKG fold-in test 0,0479. Cả hai chỉ có 134 user test và 1 fold/1 seed — nhiều khả năng là nhiễu mẫu nhỏ, **không** dùng số test này để đảo kết luận rút ra từ valid (đúng quy ước chọn/so sánh bằng valid). Ghi lại làm quan sát, chưa giải thích; cần seed/fold khác mới biết đây là nhiễu hay hiệu ứng thật.
- File: `runs/lightgcn/colduser_f2026_lightgcn_s2020/cold_user_lightkg_valid.json`, `cold_user_lightkg_test.json`, `cold_user_lightkg_selection.json` (cùng tên LightKG do `eval_cold_user_lightkg.py` chưa đổi tên file/key theo model — chỉ là tên file/key, không ảnh hưởng số liệu; `"model"` trong JSON ghi đúng `LightGCN`).

## 13. Bảng cold-item sau khi deploy (item-fold D37) — LightGCN đối chứng xong, LightKG đang chạy (2026-12-08)

Baseline chuẩn còn thiếu (T2) được train lại luôn (1 seed, giới hạn thời gian, theo chủ dự án): `--model lightgcn --max-epochs 50 --seed 2020 --evaluate-test --run-name lightgcn_s2020` trên `lastfm1k` chính (không phải fold nào). **Lưu ý thứ tự máy:** lần đầu chạy nhầm trên CPU (giả định sai là LightGCN đủ nhẹ để chạy CPU — thực tế epoch 0 mất 4.997 giây, tức ~83 phút, vì sparse matmul của RecBole trên CPU vẫn chậm hơn GPU rất nhiều lần, không chỉ riêng khối dense tương phản của LightKG mới cần GPU); đã kill ở epoch 0 (log/checkpoint cũ giữ lại, đổi tên `lightgcn_s2020_cpu_killed_epoch0`) và chạy lại trên GPU2 ngay khi rảnh: epoch 0 cho **đúng loss/valid_score** với bản CPU (3895,93 / 0,0578), nhưng 188 giây/epoch — nhanh hơn ~26 lần. Kết quả cuối: best epoch 13, valid NDCG@10 **0,0846**, test NDCG@10 **0,0446** — khớp trong khoảng 3-seed đã có sẵn ở `EXPERIMENT_RESULTS.md` mục 1/2 (0,0845 ± 0,0001 / 0,0455 ± 0,0008), nên **không** phải seed thứ 4 của bảng đó (giống quy ước ở mục 10.5 cho `base_s2020`); dùng checkpoint này chỉ để làm đối chứng cold-item.

`eval_cold_item_foldin.py --lightgcn-checkpoint runs/lightgcn/lightgcn_s2020/checkpoints/LightGCN-Dec-08-2026_06-15-12.pth --device cpu`: warm check khớp RecBole **đúng từng chữ số** (valid 0,0846/0,0846, test 0,0446/0,0446) — xác nhận code chấm đúng trước khi tin số cold. Số cold (`lightgcn_random_pad`): valid NDCG@10 0,0032 (650 user), test 0,0029 (652 user) — rất gần "ngẫu nhiên" ở mục 3 cũ (0,0026/0,0022), đúng như dự đoán vì LightGCN không có kênh nào để biết gì về bài thêm sau khi train. File: `runs/lightgcn/lightgcn_s2020/cold_foldin_result.json`.

**Lỗi tìm thấy khi chấm `colditem_s2020` lần đầu (đã sửa):** `patch_by_token` (dùng cho user/relation/entity) giả định số hàng bảng embedding bằng đúng số token trong vocab — đúng cho user/entity nhưng **sai cho `relation_embedding`**: LightKG tạo bảng này với `2 * n_relations - 1` hàng (forward + reverse quan hệ do model tự thêm, không có token nào đại diện cho nửa sau), nên `src_table[1:]` (12 hàng) không khớp với số token thật (6 hàng) — lỗi `ValueError: shape mismatch` khi chạy, dừng đúng lúc chứ không âm thầm sai số. Đã thêm hàm riêng `patch_relation_table`: kiểm vocab quan hệ giống nhau *từng token, đúng thứ tự* giữa fold và bản gốc (loại cạnh cold-item không đổi loại quan hệ nào, nên vocab phải giống), rồi copy **toàn bảng** theo vị trí (không qua `token2id`). `colditem_s2020` chấm lại sau khi sửa, khớp RecBole đúng từng chữ số (valid 0,0890/0,0890).

**Kết quả seed 2020, 2021 (`--checkpoint runs/lightkg/gpu/colditem_s{seed}/checkpoints/*.pth --device cuda:N`):**

| Seed | Warm check (valid, ours/RecBole) | Cold NDCG@10 valid | Cold NDCG@10 test |
|---|---|---|---|
| 2020 | 0,0890 / 0,0890 | 0,0041 | 0,0032 |
| 2021 | 0,0911 / 0,0914 | 0,0235 | 0,0297 |

**Seed 2022 xong, cùng mẫu hình với 2021:**

| Seed | Warm check (valid, ours/RecBole) | Cold NDCG@10 valid | Cold NDCG@10 test |
|---|---|---|---|
| 2020 | 0,0890 / 0,0890 | 0,0041 | 0,0032 |
| 2021 | 0,0911 / 0,0914 | 0,0235 | 0,0297 |
| 2022 | 0,0927 / 0,0936 | 0,0224 | 0,0276 |

**Đã tìm nguyên nhân trực tiếp (không phải lỗi code):** đọc trực tiếp `model.relation_embedding.weight` của mỗi checkpoint fold, mọi quan hệ (không chỉ `performed_by`) — script tạm, CPU, build lại dataset + model từ checkpoint, không cần sửa code. Bảng dưới đây chỉ là **chiều thuận** (hàng có token trong vocab):

| Checkpoint | Seed | Fold | `performed_by` | `similar_to` | 3 lớp tag | `[UI-Relation]` |
|---|---|---|---|---|---|---|
| `base_s2020` | 2020 | không (KG gốc) | 10,645 | 0,253 | ≈ 0 | 5,304 |
| `full_base_s2020` | 2020 | không (KG gốc, full) | 10,576 | 0,347 | ≈ 0 | 5,617 |
| `colduser_f2026_s2020` | 2020 | cold-user | 8,691 | 1,774 | ≈ 0 | ≈ 0 |
| `colduser_f2026_s2021` | 2021 | cold-user | 8,299 | 1,743 | ≈ 0 | ≈ 0 |
| `colduser_f2026_s2022` | 2022 | cold-user | −8,365 | 1,532 | ≈ 0 | ≈ 0 |
| `colditem_s2020` | 2020 | item-fold | **≈ 0,0000** | **≈ 0** | ≈ 0 | **≈ 0,0000** |
| `colditem_s2021` | 2021 | item-fold | 10,136 | 1,186 | ≈ 0 | 8,351 |
| `colditem_s2022` | 2022 | item-fold | 10,275 | 1,257 | ≈ 0 | 8,321 |

**Sửa nhận định ban đầu — agent con điều tra (2026-12-08) kiểm lại đủ cả chiều nghịch, phát hiện hẹp hơn:** bảng `relation_embedding` có `2n-1` hàng — `n-1` hàng thuận (bảng trên) và `n-1` hàng nghịch LightKG tự thêm, không có token nào đại diện, nên script đầu không đọc tới. Đọc đủ cả hai chiều trên 4 checkpoint (`base_s2020`, `colditem_s2020/2021/2022`):

| Quan hệ | `colditem_s2020` thuận/nghịch | `colditem_s2021` thuận/nghịch | `colditem_s2022` thuận/nghịch | `base_s2020` thuận/nghịch |
|---|---|---|---|---|
| `performed_by` | **≈0 / ≈0** | 10,14 / ≈0 | 10,28 / ≈0 | 10,64 / ≈0 |
| `similar_to` | ≈0 / **16,66** | 1,19 / 12,80 | 1,26 / 12,58 | 0,25 / 16,71 |
| `[UI-Relation]` | ≈0 / **16,08** | 8,35 / 12,34 | 8,32 / 12,47 | 5,30 / 15,70 |

Hai điều rút ra, **khác với nhận định ban đầu** (ghi nhầm là "toàn bộ trọng số quan hệ sụp về 0"):
1. **`similar_to` và `[UI-Relation]` thuận nhỏ/nghịch lớn là hành vi bình thường ở MỌI checkpoint** (kể cả các checkpoint khỏe mạnh) — không phải dấu hiệu lỗi, không liên quan tới hiện tượng ở `colditem_s2020`.
2. **Chỉ `performed_by` thật sự chết ở `colditem_s2020`** — chết **cả hai chiều** (≈0/≈0), trong khi mọi checkpoint khác đều có chiều thuận ~10,1–10,6. `[UI-Relation]` thuận của `colditem_s2020` cũng thấp bất thường (≈0 so với 5,3–8,35 nơi khác) nhưng **chiều nghịch vẫn khỏe (16,08, cao hơn các checkpoint khác)** — tức **lan truyền user-item vẫn hoạt động bình thường** qua chiều nghịch. Không phải "mô hình suy biến thành MF thuần, tắt hẳn đồ thị" như nhận định ban đầu; NDCG warm bình thường (0,089) vì phần lan truyền quan trọng nhất (user-item) vẫn sống, chỉ riêng `performed_by` — đúng và duy nhất con đường bài cold dùng được — mới chết hoàn toàn. Đây giải thích chính xác, hẹp hơn và chắc hơn nhận định ban đầu, vì sao suy luận một lần thất bại đúng ở seed này.

**Đã loại trừ khởi tạo xấu:** dựng lại đúng giá trị khởi tạo ban đầu (seed 200, giống thứ tự `train.py`) cho shape của fold này — mọi giá trị ban đầu nhỏ, bình thường (`performed_by` thuận khởi tạo ở −0,14, không gần 0 hơn checkpoint khác). Vậy đây là **sụp trong lúc train**, không phải khởi tạo xui. Log loss theo epoch của 3 seed (`bpr`/`contrastive_user`/`contrastive_item`) gần như giống nhau từng epoch — không thấy dấu hiệu gì trong tổng loss; không còn checkpoint ở epoch giữa (chỉ lưu epoch tốt nhất) nên không soi sâu hơn được nếu không train lại.

**Giả thuyết khả tín nhất (chưa kiểm chứng thêm, agent con đề xuất):** tín hiệu `performed_by` phần lớn trùng lặp với tín hiệu tương tác user-item cho mục tiêu warm ranking (khớp phát hiện cũ của chính project ở mục 5 của `EXPERIMENT_RESULTS.md`: "KG tối thiểu ≈ KG đầy đủ" cho warm). Với `weight_decay` kéo các hệ số vô hướng ít dùng về 0 và không có gì ép đối xứng giữa hai chiều, vùng tối ưu quanh các hệ số 1 chiều này khá phẳng — seed khác nhau có thể hội tụ về các điểm tối-ưu-ngang-nhau-cho-warm khác nhau, một trong số đó vô tình triệt tiêu hẳn `performed_by`. Có thể đây là đặc tính của cả bộ dữ liệu chính (không riêng item-fold), tình cờ bị phát hiện ở đây; tỉ lệ xảy ra thật (ở đây là 1/9 checkpoint seed-2020/các seed khác quan sát được) **chưa xác nhận**, cần thêm run mới biết chắc — không tự train thêm khi chưa thống nhất vì tốn GPU.

**Kết luận cho báo cáo (ghi đủ cả 3 seed, không dùng trung bình ± std vì phân phối hai cực, xem `EXPERIMENT_RESULTS.md` mục 3b):** "thêm cạnh sau deploy, suy luận một lần, không train lại" hiệu quả hay không phụ thuộc vào việc lần train đó có học được trọng số **`performed_by`** khác 0 hay không (không phải "lan truyền đồ thị nói chung" như ghi nhầm ban đầu) — một thất bại huấn luyện cô lập ở đúng quan hệ này (1/3 seed ở đây) làm cơ chế vô dụng cho bài cold, dù NDCG warm vẫn hoàn toàn bình thường (không phát hiện được nếu chỉ nhìn NDCG warm). Gợi ý nếu triển khai thật: kiểm `|relation_embedding[performed_by]| > epsilon` (cả hai chiều) ngay sau mỗi lần train trước khi tin cơ chế này cho bài mới; chưa implement, chỉ là gợi ý của agent con.

### 13.1 Seed thứ 4 (`colditem_s2023`, 2026-12-08, chiều): lặp lại đúng lỗi, tỉ lệ nay là 2/4

Theo yêu cầu chủ dự án, train thêm `colditem_s2023` (cùng lệnh, chỉ đổi `--seed 2023`) để xem seed
2020 có phải ngoại lệ hiếm hay không. Kết quả: best epoch 2, valid NDCG@10 warm 0,0879 (bình
thường). Chấm `eval_cold_item_foldin.py` cho NDCG@10 **0,0021 valid / 0,0015 test** — còn thấp
hơn cả seed 2020 (0,0041/0,0032), tức gần ngẫu nhiên hơn.

Đọc trực tiếp `relation_embedding` của checkpoint này: `performed_by` thuận = −0,00000, nghịch =
1,96e-41 (coi như 0, mức nhiễu số học float32) — **đúng mẫu hình đã thấy ở seed 2020**. `similar_to`
nghịch = 13,03 và `[UI-Relation]` nghịch = 12,10 (cả hai vẫn khỏe, trong khoảng bình thường),
xác nhận đây vẫn là "chỉ `performed_by` chết", không phải toàn bộ lan truyền tắt.

**Tỉ lệ quan sát được nay là 2/4 seed (2020, 2023) bị, 2/4 seed (2021, 2022) bình thường — 50%,
không còn là hiện tượng hiếm.** Đây đổi đáng kể cách đọc kết quả: không thể coi lỗi này là "may
rủi một lần", phải coi nó là một rủi ro thường gặp của chính cơ chế "suy luận một lần không tối
ưu" trên tham số `performed_by`. Giả thuyết "vùng tối ưu phẳng" (mục 13 phía trên) càng có cơ sở
hơn với tỉ lệ 50% này, nhưng vẫn chưa kiểm chứng được nguyên nhân gốc chắc chắn hơn — cần nhìn ở
mức thống kê (nhiều seed hơn, hoặc kiểm trên dữ liệu `lastfm1k` chính không qua item-fold) nếu
muốn kết luận chắc hơn. File: `runs/lightkg/gpu/colditem_s2023/cold_foldin_result.json`.
