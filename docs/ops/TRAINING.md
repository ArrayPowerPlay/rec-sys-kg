# TRAINING.md - quá trình huấn luyện LightKG

File này mô tả cách ta train LightKG (và hai baseline LightGCN, Pop) trên Last.fm-1K, các tham số đã chọn và lý do, và những tham số có thể cần tune. Quyết định về dữ liệu và KG nằm ở `DECISION_LOG.md`; các thí nghiệm ablation KG và **quy ước báo cáo (Bảng 1 / Bảng 2)** nằm ở `EXPERIMENTS.md` mục "Quy ước chung"; số liệu đã đo nằm ở `EXPERIMENT_RESULTS.md`; việc cần làm ở `TASKS.md`. Hướng dẫn lệnh ngắn của code nằm ở `src/rec_sys_kg/lightkg/README.md`.

**Trạng thái (2026-11-25):** đã train LightKG cấu hình mẫu ("base") đủ 3 seed trên A100 (kết quả: `EXPERIMENT_LOG.md` mục 1) và chạy Pop của RecBole (mục 3 của file đó). Runner đã có thêm `--model lightgcn|pop` và `--test-checkpoint` (mục 3 dưới đây); hai tính năng này mới chạy thử trên CPU với dữ liệu thu nhỏ, chưa chạy trên GPU. Mọi con số về thời gian dưới đây được ghi rõ là **đo** hay **ước lượng**.

---

## 1. Dữ liệu đưa vào mô hình

Thư mục `data/processed/lastfm1k/` (không nằm trong Git, tạo bằng pipeline bước 1–7):

| File | Nội dung | Quy mô |
|---|---|---|
| `lastfm1k.train.inter` | cặp (user, track) nghe lần đầu trước t1 | 1.655.786 dòng, 884 user, 64.662 item |
| `lastfm1k.valid.inter` | cặp nghe lần đầu trong (t1, t2] | 140.650 dòng |
| `lastfm1k.test.inter` | cặp nghe lần đầu sau t2 | 104.005 dòng |
| `lastfm1k.kg` | triple KG, 5 quan hệ | 140.142 triple |
| `lastfm1k.link` | track ↔ entity | 64.662 item được nối |

- Chia theo thời gian (D4): t1 ≈ 2008-10-06, t2 ≈ 2009-01-29. Mọi cặp là positive (D2). Mỗi cặp nằm đúng một tập.
- Năm quan hệ KG: `performed_by`, `similar_to`, `artist_tag_specific`, `artist_tag_common`, `artist_tag_broad` (D31).
- `benchmark_filename: ['train','valid','test']` bắt RecBole dùng đúng ba file đã chia, không tự chia lại. Khối `eval_args.split` trong yaml vì thế không có tác dụng.
- Mô hình cuối sẽ train lại trên `lastfm1k_full` (D24): code đã có (`--full-data`, mục 3.5), chưa chạy trên GPU.

## 2. Mô hình và ba cách tính similarity

LightKG: lan truyền tuyến tính trên đồ thị gộp user-item-KG (mỗi loại quan hệ một hệ số vô hướng cho mỗi chiều), loss = BPR + loss tương phản (contrastive) giữa các nút cùng loại. Loss tương phản cần một khối similarity cỡ `batch × batch` cho mỗi batch, gồm số đường đi hai bước `A²` và cạnh trực tiếp `A`.

Code ở `src/rec_sys_kg/lightkg/`, chọn bằng `--implementation`:

| Giá trị | Cách tính khối similarity | Dùng khi |
|---|---|---|
| `gpu` (**dùng để train**) | Ma trận kề dày float16 trên GPU (~8,6 GB), mỗi khối là một phép nhân ma trận float32 | Có GPU lớn (A100 40 GB) |
| `on-demand` | scipy trên CPU | Chỉ để đối chiếu; **đo được ~8 giây/batch trên CPU 16 luồng của máy local, tức ~18 giờ/epoch** |
| `full` | Dựng trước toàn ma trận `A²` | Không chạy nổi trên dữ liệu này (~38,6 GB RAM) |

Ba bản cho cùng giá trị similarity. Bản `gpu` đã được kiểm trên CPU: khớp công thức scipy trên đồ thị ngẫu nhiên (chênh lệch 0,0), cho cùng loss một batch với bản `on-demand` và chạy trọn vẹn 3 epoch + đánh giá test trên dữ liệu thu nhỏ (80 user). Ngày 2026-11-25 bản này đã được kiểm trên dữ liệu đầy đủ và GPU A100 thật (các bước 1–4 của mục 3 đều đạt): một batch forward và backward chạy xong với loss 0,693 (xấp xỉ ln 2, đúng giá trị mong đợi khi chưa học), và khối similarity trên GPU khớp phép tính tham chiếu trên các cặp user-user và item-item được lấy mẫu.

## 3. Chạy train (trên server)

Mã lấy bằng `git clone`/`git pull` (xem `SERVER_SETUP.md`); dữ liệu `data/processed/lastfm1k/` không có trên Git nên upload riêng một lần. Môi trường: `cd envs/lightkg && uv sync --frozen && source .venv/bin/activate`. Chạy từ thư mục gốc repo:

```bash
export PYTHONPATH="$PWD/src"
export CUDA_VISIBLE_DEVICES=0

# 1. Đọc dữ liệu và các split
python -m rec_sys_kg.lightkg.train --implementation gpu --check-data

# 2. Một batch forward + backward
python -m rec_sys_kg.lightkg.train --implementation gpu --check-train-step --train-batch-size 16 --negative-samples 1

# 3. Khối similarity GPU khớp phép tính scipy gốc trên dữ liệu thật
python -m rec_sys_kg.lightkg.train --implementation gpu --check-similarity

# 4. Đo tốc độ thật: in giây/batch và phút/epoch
python -m rec_sys_kg.lightkg.train --implementation gpu --benchmark-batches 50

# 5. Train một seed (chạy nền); --max-epochs 50 chỉ là mức trần, dừng sớm có thể cắt ngắn
nohup python -m rec_sys_kg.lightkg.train --implementation gpu --max-epochs 50 --seed 2020 \
  --evaluate-test --wandb --run-name base_s2020 > train_base_s2020.log 2>&1 &
tail -f train_base_s2020.log
```

Chạy 3 seed song song (cấu hình mặc định, có loss tương phản), mỗi seed một GPU. Kiểm tra `nvidia-smi` trước để chắc mỗi GPU còn trống ≥ 25 GB:

```bash
for i in 0 1 2; do
  seed=$((2020 + i))
  CUDA_VISIBLE_DEVICES=$i nohup python -m rec_sys_kg.lightkg.train \
    --implementation gpu --max-epochs 50 --seed $seed --evaluate-test \
    --wandb --run-name base_s$seed > train_base_s$seed.log 2>&1 &
done
```

`--evaluate-test` được dùng vì cấu hình là mặc định, không chọn theo test, nên test chỉ chạy một lần cho mỗi seed, sau khi dừng.

- Test **không** được đánh giá trong lúc chọn cấu hình. Chỉ thêm `--evaluate-test` khi đã chốt cấu hình, và chạy một lần (quy ước ở `EXPERIMENTS.md`).
- Môi trường: project riêng `envs/lightkg/` (khác `pyproject.toml` gốc của pipeline dữ liệu vì RecBole 1.1.1 cần `numpy<1.24`, `pandas<2`): Python 3.9–3.11, torch 2.0.0 CUDA 11.8, `torch_sparse`/`torch_scatter` bản dựng sẵn, RecBole 1.1.1, wandb; phiên bản được khóa trong `uv.lock`. `torch_sparse` import cả `torch_scatter` dù metadata không khai báo, nên cả hai đều phải có.
- Kết quả: checkpoint ở `runs/lightkg/gpu/<run-name>/checkpoints/*.pth` (chỉ một file: checkpoint tốt nhất theo valid), tóm tắt máy đọc được ở `runs/lightkg/gpu/<run-name>/result.json` (valid tốt nhất, epoch tốt nhất, số epoch, test nếu có, lệnh chạy), log RecBole ở `log/LightKGGpu/`. Baseline: `runs/lightgcn/<run-name>/`, `runs/pop/<run-name>/`. Tải về bằng Jupyter (chuột phải → Download).
- Code chỉ chạy một tiến trình, một GPU. Bốn GPU chỉ có ích khi chạy bốn cấu hình hoặc bốn seed song song (mỗi lệnh một `CUDA_VISIBLE_DEVICES` khác nhau).

### 3.1. Baseline: LightGCN và Pop

Cùng runner, chọn bằng `--model` (mặc định `lightkg`). Mọi mô hình dùng chung `configs/common/lastfm1k.yaml` (split, `learning_rate`, `weight_decay`, `embedding_size`, lấy mẫu âm, dừng sớm, chỉ số) cộng file riêng `configs/<model>/lastfm1k.yaml`, nên ngoài KG ra mọi thứ giống LightKG base (Bảng 1 của `EXPERIMENTS.md`).

```bash
# LightGCN một seed (GPU; không đọc .kg/.link). Không tune nên chạy kèm --evaluate-test như base
python -m rec_sys_kg.lightkg.train --model lightgcn --max-epochs 50 --seed 2020 \
  --evaluate-test --wandb --run-name lightgcn_s2020

# Pop của RecBole (không cần GPU, ~15 giây trên CPU); đã chạy, kết quả ở EXPERIMENT_LOG.md mục 3
python -m rec_sys_kg.lightkg.train --model pop --evaluate-test --run-name pop
```

- `--implementation`, `--no-ssl`, `--check-similarity` chỉ dành cho LightKG (dùng với baseline sẽ báo lỗi). `--check-data`, `--check-train-step`, `--benchmark-batches`, `--set`, `--seed` dùng được cho mọi mô hình.
- Biến thể Pop "gần đây" (không có sẵn trong RecBole) tính bằng `uv run python experiments/pop_baselines.py` ở môi trường gốc.

### 3.2. Đánh giá test từ checkpoint có sẵn (`--test-checkpoint`)

Lần chạy sàng lọc không có `--evaluate-test` (để test sạch). Khi đã chốt cấu hình, chấm test **một lần** từ checkpoint của chính lần chạy đó, không cần train lại:

```bash
python -m rec_sys_kg.lightkg.train --implementation gpu --set learning_rate=0.0001 \
  --run-name tune_lr1e-4_s2020 --test-checkpoint runs/lightkg/gpu/tune_lr1e-4_s2020/checkpoints/*.pth
```

- Phải truyền **cùng** `--model`/`--implementation`/`--set` như lần train; runner so với cấu hình lưu trong checkpoint và dừng với thông báo nếu khác (ví dụ quên `--set`).
- Kết quả in ra màn hình và ghi `test_result.json` cạnh thư mục `checkpoints/`. Không ghi W&B.
- Đã kiểm trên CPU, dữ liệu thu nhỏ: số test từ `--test-checkpoint` trùng từng chữ số với `--evaluate-test` của cùng lần chạy (LightGCN và LightKG).

### 3.3. Kế hoạch dùng 4 GPU (thứ tự đã thống nhất với chủ dự án ngày 2026-11-25)

Ưu tiên tune LightKG trước vì dùng được cả 4 GPU; LightGCN chạy khi có GPU trống. Mọi lệnh dùng `scripts/server/launch_run.sh <gpu> <run-name> [tùy chọn train]`: script kiểm GPU còn trống ≥ 25 GB (đổi bằng `MIN_FREE_MB`), thêm `--wandb --run-name`, chạy nền và ghi log ở `runs/logs/<run-name>.log`. Xem kết quả mọi run: `python scripts/server/summarize_runs.py`.

**Bước 0 (15 giây, nên làm): kiểm dữ liệu trên server trùng bản local.** `NO_WANDB=1 MIN_FREE_MB=2000 bash scripts/server/launch_run.sh 0 pop_server --model pop --evaluate-test`, rồi `python scripts/server/summarize_runs.py`. Phải thấy valid NDCG@10 0,0431 và test ~0,0351 như bản local (`EXPERIMENT_LOG.md` mục 3; số test có thể lệch chút ít ở chữ số cuối vì RecBole Pop phụ thuộc thứ tự batch); valid khác thì dữ liệu upload khác bản local, dừng lại kiểm trước khi train.

**Đợt 1: sàng lọc 4 cấu hình LightKG, 1 seed (2020), không test** (T4 trong `TASKS.md`; ~3,5 giờ, riêng `learning_rate=1e-4` có thể lâu hơn vì đỉnh đến muộn hơn):

```bash
L="bash scripts/server/launch_run.sh"
C="--implementation gpu --max-epochs 50 --seed 2020"
$L 0 tune_lr1e-4_s2020   $C --set learning_rate=0.0001
$L 1 tune_il1e-6_s2020   $C --set item_loss=1e-6
$L 2 tune_wd5e-4_s2020   $C --set weight_decay=5e-4
$L 3 tune_mdrop0.3_s2020 $C --set mess_dropout_rate=0.3
```

- Bốn cấu hình này là cấu hình 1, 2 và hai biến thể của cấu hình 4 trong `TASKS.md` T4. `cos_loss=0` (cấu hình 3) để sau, chỉ chạy khi đủ thời gian (quy ước Bảng 1).
- Dropout dùng `mess_dropout_rate`, **không** dùng `node_dropout_rate`: mã LightKG không hề đọc `node_dropout_rate` (đã kiểm bằng tìm trong `src/`), đổi nó không có tác dụng.
- **Cách chọn:** so valid NDCG@10 tốt nhất với base **cùng seed 2020 (0,0915)**. Chênh dưới ~0,005 là trong nhiễu của 1 seed: coi như hòa với base.

**Đợt 2: xác nhận cấu hình dẫn đầu + LightGCN.** Lần chạy seed 2020 của cấu hình thắng đã có ở đợt 1, nên chỉ cần thêm seed 2021 và 2022; GPU còn lại dành cho LightGCN. Ví dụ cấu hình thắng là `learning_rate=1e-4`:

```bash
$L 0 tune_lr1e-4_s2021 --implementation gpu --max-epochs 50 --seed 2021 --set learning_rate=0.0001
$L 1 tune_lr1e-4_s2022 --implementation gpu --max-epochs 50 --seed 2022 --set learning_rate=0.0001
$L 2 lightgcn_s2020 --model lightgcn --max-epochs 50 --seed 2020 --evaluate-test
$L 3 lightgcn_s2021 --model lightgcn --max-epochs 50 --seed 2021 --evaluate-test
```

- Không thêm `--evaluate-test` cho cấu hình đang xác nhận: chốt bằng trung bình valid 3 seed trước, rồi mới chấm test (đợt 3). LightGCN không tune nên chạy `--evaluate-test` ngay như base.
- Nếu **không** cấu hình nào hơn base rõ ràng: cấu hình chốt là base (đã có đủ 3 seed và test), đợt 2 thành LightGCN 3 seed trên GPU 0–2, GPU 3 có thể chạy `cos_loss=0` seed 2020 (`--no-ssl`).
- Nếu hai cấu hình sát nhau (TASKS cho phép 1–2 cấu hình): mỗi cấu hình thêm seed 2021/2022 (4 GPU), LightGCN dời sang đợt 3.
- Thời gian một epoch LightGCN chưa đo (nhẹ hơn LightKG vì không có loss tương phản); có thể chạy `--model lightgcn --benchmark-batches 50` trước để biết.

**Đợt 3: LightGCN seed còn lại + test một lần cho cấu hình chốt.**

```bash
$L 2 lightgcn_s2022 --model lightgcn --max-epochs 50 --seed 2022 --evaluate-test
# Cấu hình chốt (ví dụ learning_rate=1e-4): test một lần cho từng seed, vài phút mỗi lệnh
for seed in 2020 2021 2022; do
  CUDA_VISIBLE_DEVICES=0 python -m rec_sys_kg.lightkg.train --implementation gpu --set learning_rate=0.0001 \
    --run-name tune_lr1e-4_s$seed --test-checkpoint runs/lightkg/gpu/tune_lr1e-4_s$seed/checkpoints/*.pth
done
```

Kế hoạch ban đầu là "3 GPU cho cấu hình tốt nhất + 1 GPU LightGCN"; chủ dự án đồng ý (2026-11-25) đổi sang cách trên vì GPU thứ ba chỉ chạy lại seed 2020 đã có ở đợt 1, không thêm thông tin, và cách trên rút được cả một đợt chạy.

### 3.4. Bảng cold riêng (`eval_cold.py`, chỉ cần CPU)

Xếp hạng chỉ các bài cold cho mỗi user và so LightKG với baseline đơn giản (định nghĩa: đầu file `src/rec_sys_kg/lightkg/eval_cold.py`; quy ước: `EXPERIMENTS.md`). Không train, chỉ đọc checkpoint; cấu hình lấy từ checkpoint nên **không** cần truyền `--set`. Chạy trên CPU (~1–2 phút mỗi checkpoint), nên chạy được cả khi 4 GPU đang bận. Cần `cold_eval_pairs.tsv` và `cold_tracks.tsv` trong `data/processed/lastfm1k/` (`SERVER_SETUP.md` bước 4).

```bash
# LightKG base: chạy được ngay (checkpoint đã có từ 3 lần train base)
for seed in 2020 2021 2022; do
  python -m rec_sys_kg.lightkg.eval_cold --checkpoint runs/lightkg/gpu/base_s$seed/checkpoints/*.pth
done
# Cấu hình chốt (sau đợt 3), ví dụ learning_rate=1e-4
for seed in 2020 2021 2022; do
  python -m rec_sys_kg.lightkg.eval_cold --checkpoint runs/lightkg/gpu/tune_lr1e-4_s$seed/checkpoints/*.pth
done
```

- Mỗi lệnh in bảng cold (valid và test) và ghi `cold_result.json` cạnh thư mục `checkpoints/`.
- Dòng "Warm check" so số warm tính lại với RecBole; phải khớp đến ~4 chữ số. Các run base được train trước khi có `result.json` nên dòng này ghi `n/a`: so tay với `EXPERIMENT_LOG.md` mục 1 (valid NDCG@10 0,0915 / 0,0908 / 0,0892, test 0,0514 / 0,0550 / 0,0545 cho seed 2020 / 2021 / 2022).
- Baseline (không cần checkpoint) đã chạy, kết quả ở `EXPERIMENT_LOG.md` mục 5: `python -m rec_sys_kg.lightkg.eval_cold`.

### 3.5. Mô hình triển khai: train trên toàn bộ dữ liệu (`--full-data`, D24)

Sau khi chốt cấu hình (T5), mô hình cuối train lại trên `data/processed/lastfm1k_full/` (train+valid+test gộp, một file `lastfm1k_full.inter`, 2.165.206 dòng, 981 user, 80.901 item; `.kg` 171.742 triple). Không còn valid nên **không** đánh giá, **không** dừng sớm, **không** chọn checkpoint: train đúng N epoch rồi lưu mô hình sau epoch cuối.

```bash
# N = best_epoch + 1 của cấu hình chốt (best_epoch trong result.json đếm từ 0; D35). Ví dụ base: best_epoch 2–3 -> N = 3–4
CUDA_VISIBLE_DEVICES=0 python -m rec_sys_kg.lightkg.train --implementation gpu --full-data --max-epochs 4 \
  --seed 2020 --run-name full_base_s2020 --wandb
# Cấu hình chốt khác thì thêm đúng các --set của nó, ví dụ --set learning_rate=0.0001
# Kiểm dữ liệu trước (CPU, ~25 giây, không dựng mô hình):
CUDA_VISIBLE_DEVICES="" python -m rec_sys_kg.lightkg.train --full-data --check-data
```

- `--full-data` bắt buộc có `--max-epochs N` và `--run-name`; không đi cùng `--evaluate-test`/`--test-checkpoint`. `--data-dir` mặc định là `data/processed/lastfm1k_full` (thư mục phải tên `lastfm1k_full`). `--set`, `--seed`, `--model`, `--no-ssl`, `--check-train-step`, `--benchmark-batches` dùng như chế độ thường.
- Runner đếm dòng của `lastfm1k_full.inter` và dừng nếu số dòng train RecBole nạp khác số đó (đã kiểm trên dữ liệu thật: 2.165.206 = 2.165.206).
- Lưu trong `runs/lightkg/gpu/<run-name>/`: `checkpoints/LightKGGpu-<thời gian>.pth` (mô hình sau epoch cuối), `checkpoints/id_mappings.json` (bảng token ↔ id nội bộ của RecBole cho `user_id`, `item_id`, `entity_id`, `relation_id`; phần tử thứ i là token của id i, id 0 là `[PAD]`), và `result.json` (`mode: "full"`, lệnh, seed, `--set`, số dòng train, loss và các thành phần loss từng epoch).
- **Id nội bộ của bản full khác bản đánh giá** (số user/item khác, thứ tự khác), nên khi dùng mô hình phải tra `id_mappings.json` của chính checkpoint đó, không dùng id của `lastfm1k`.
- Ước lượng (chưa đo): dữ liệu lớn hơn bản train ~1,31 lần nên mỗi epoch ~21 phút; ma trận dày của `gpu` cỡ (981 + 80.902)² × 2 byte ≈ 13,4 GB = 12,5 GiB (bản đánh giá ~8,6 GB); `dense_block.py` chỉ dựng ma trận khi nó ≤ 60% bộ nhớ GPU còn trống, tức cần **≥ ~21 GiB trống** lúc khởi động, nên nên dùng một GPU trống hẳn. Mới chạy thử trên CPU với dữ liệu thu nhỏ (100 user), chưa chạy cỡ thật trên GPU.
- Đặt `CUDA_VISIBLE_DEVICES=""` thì runner chạy trên CPU (trước đây RecBole tự đổi lại thành GPU 0).

## 4. Thời gian dự kiến

| Mục | Giá trị | Nguồn |
|---|---|---|
| Số batch mỗi epoch | 8.117 (tính thô 1.655.786 × 10 / 2048 ≈ 8.085; số thật do RecBole báo hơi lớn hơn) | **đo** (2026-11-25) |
| Bản `on-demand` (CPU) | ~8 giây/batch → ~18 giờ/epoch | **đo** (microbenchmark khối similarity, không chạy mô hình đầy đủ) |
| Bản `gpu`, 1 A100 | **0,119 giây/batch → ~16,1 phút/epoch** | **đo** (2026-11-25, `--benchmark-batches 50`, trung bình 49 batch; chưa gồm thời gian đánh giá valid) |
| 30 epoch | ~8,1 giờ | tính từ số đo, chưa gồm đánh giá valid |
| **50 epoch (mức trần đang dùng)** | **~13,4 giờ** | tính từ số đo; dừng sớm có thể rút ngắn |
| 100 epoch | ~26,8 giờ | tính từ số đo |

**Đo trên 3 lần train base (2026-11-25):** mỗi run dừng sớm sau 12–13 epoch và mất ~3,2–3,5 giờ (khoảng 16 phút mỗi epoch kể cả đánh giá valid, nên đánh giá valid chỉ tốn khoảng một phút hoặc ít hơn). Vì đỉnh valid đến ở epoch 2–3, mức trần 50 epoch gần như không bao giờ chạm tới; ước lượng ~13 giờ cho 50 epoch chỉ là trường hợp xấu nhất.

## 5. Tham số đã chọn

Nguồn là `configs/common/lastfm1k.yaml` (phần dùng chung với baseline) cộng `configs/lightkg/lastfm1k.yaml` (phần riêng của LightKG); hai file này cho đúng cấu hình như file yaml duy nhất trước đây (đã so `final_config_dict`: không khác khóa nào). Giá trị lấy từ file yaml Last.FM của LightKG gốc (bài báo dò 30 lượt Bayesian trên tập nhỏ hơn dữ liệu ta khoảng 40 lần), chưa tune lại cho dữ liệu của ta.

| Tham số | Giá trị | Ghi chú |
|---|---|---|
| `embedding_size` | 64 | Bài báo cố định 64 cho mọi mô hình |
| `layer` | 2 | Bài báo dò {1,2,3,4} |
| `learning_rate` | 0,0005 | Bài báo dò {0,01 … 0,0001} |
| `train_neg_sample_args.sample_num` | 10 | Bài báo dò {1,2,5,10}; 10 là giá trị lớn nhất, và chi phí mỗi epoch tăng tuyến tính theo giá trị này |
| `cos_loss` | 1 (bật) | Bật loss tương phản (quyết định của nhóm; xem mục 7) |
| `user_loss` (β_u), `item_loss` (β_i) | 1e-8, 1e-7 | Bài báo dò {1e-4 … 1e-9} |
| `node_dropout_rate`, `mess_dropout_rate` | 0,1 / 0,1 | Giữ từ LightKG gốc |
| `weight_decay` | 5e-5 | Giữ từ LightKG gốc |
| nhiệt độ loss tương phản | 0,6 | Viết cứng trong `on_demand.py`, không nằm ở yaml |
| `train_batch_size` | 2048 (mặc định RecBole) | Bài báo cũng dùng 2048. Không đổi: loss tương phản là tổng trên khối `batch × batch`, nên đổi batch làm đổi cả độ lớn của loss |
| Bộ tối ưu | Adam (mặc định RecBole) | |
| `seed` | 2020 mặc định, đổi bằng `--seed N` (khởi tạo mô hình dùng `(200 + N - 2020) mod 2^32`, nên mặc định giống LightKG gốc: 200 rồi 2020) | |
| `valid_metric` | `NDCG@10` | Chọn checkpoint theo chỉ số này |
| `metrics`, `topk` | Recall, NDCG, MRR; K = 10, 20 | Xếp hạng toàn bộ item (`mode: full`) |
| **Số epoch tối đa** | **50 cho lần chạy đầu** (`--max-epochs`; mặc định trong code là 100) | LightKG gốc không đặt số epoch cố định mà để RecBole dừng sớm. Mỗi epoch của ta có ~8.000 lần cập nhật, nhiều gấp khoảng 40 lần bài báo nên dự kiến hội tụ sau ít epoch hơn; **chưa kiểm chứng**. Đây chỉ là mức trần: dừng sớm (`stopping_step`) cắt ngắn nếu hội tụ sớm. Chọn 50 thay vì 30 để không phải chạy lại cả lần (~8 giờ) nếu NDCG@10 valid còn tăng sau epoch 30. Nếu còn tăng ở epoch 50 thì nâng trần lên |
| **`stopping_step`** | **8** (bài báo: 20) | Ngừng khi 8 epoch liên tiếp không cải thiện. Đổi vì mỗi epoch tốn hàng phút; patience 20 trong giới hạn 50 epoch ít khi dừng sớm. Chỉ ảnh hưởng lúc dừng, không ảnh hưởng checkpoint tốt nhất |

**Baseline (cùng phần chung ở trên, chỉ khác phần riêng):**

| Mô hình | Tham số riêng | Ghi chú |
|---|---|---|
| LightGCN (`configs/lightgcn/lastfm1k.yaml`) | `n_layers` 2, `reg_weight` 0 | `n_layers` = `layer` của LightKG. `reg_weight` (phạt L2 trên embedding trong loss, mặc định RecBole 1e-5) đặt 0 để điều chuẩn **giống hệt** LightKG: chỉ có `weight_decay` 5e-5 của Adam. Giữ cả hai thì LightGCN bị điều chuẩn hai lần (RecBole cũng cảnh báo điều này), và Bảng 1 không còn "chỉ khác KG". Không có dropout (LightGCN của RecBole không có) |
| Pop (`configs/pop/lastfm1k.yaml`) | `train_neg_sample_args: ~` (tắt lấy mẫu âm) | Pop đếm mọi dòng của batch, nếu có negative thì đếm cả item ngẫu nhiên. Chạy 1 epoch (RecBole tự đặt) |

Cả hai dùng cùng cách khởi tạo seed như LightKG (`200 + seed - 2020` khi tạo mô hình, rồi `seed` khi train).

## 6. Log, dừng sớm và cách đọc kết quả

**Cơ chế log (có sẵn từ RecBole, ta chưa thêm gì):**

- File log: `log/LightKGGpu/LightKGGpu-lastfm1k-<thời gian>-<mã>.log` (tính từ thư mục chạy lệnh), cũng in ra màn hình. Mỗi epoch có hai dòng: thời gian và `train loss`, rồi `valid_score` cùng bảng chỉ số valid (Recall@10/20, NDCG@10/20, MRR@10/20). Khi dừng có dòng `Finished training, best eval result in epoch N`.
- TensorBoard (`log_tensorboard/`): chỉ có train loss và `Vaild_score` (đúng chính tả sai của RecBole) theo epoch.
- Chưa có file số liệu dạng máy đọc (CSV/JSON); muốn vẽ đường học thì dùng **Weights & Biases** (cờ `--wandb`, xem dưới) hoặc đọc từ file log.
- **Weights & Biases:** thêm `--wandb --run-name <tên>` vào lệnh train. RecBole tự gửi `train/train_loss` và toàn bộ `valid/*` (NDCG@10, Recall, MRR…) theo epoch, dùng để xem tiến độ từ xa và so nhiều lần chạy cạnh nhau (rất tiện khi chạy 4 cấu hình trên 4 GPU). `wandb` đã nằm trong `envs/lightkg`; đặt `WANDB_API_KEY` trong `/home/jovyan/dinh/.wandb_env` và `source` file đó (xem `SERVER_SETUP.md`). Nếu server không ra Internet được: đặt `WANDB_MODE=offline`, train xong tải thư mục `wandb/` về và chạy `wandb sync wandb/offline-run-*` trên máy có mạng; cách này **không** xem được tiến độ khi đang train. Lưu ý: mục `eval/*` trong phần Summary của run bị ghi đè sau mỗi lần valid, và cuối cùng là kết quả test nếu có `--evaluate-test`.
- `train loss` trong log RecBole là **một số tổng** (BPR + loss tương phản). Vì vậy `train.py` ghi thêm sau mỗi epoch một dòng `loss parts` gồm trung bình mỗi batch của `bpr`, `contrastive_user`, `contrastive_item` (hai số sau đã nhân hệ số β, ba số cộng lại bằng loss thật), và gửi lên W&B dưới `train/bpr`, `train/contrastive_user`, `train/contrastive_item`. Dùng để xem loss tương phản có lấn át BPR không.
- Thanh tiến trình tắt (RecBole gọi `fit` với `show_progress=False`), nên khi chạy `nohup` log gọn, chỉ một ít dòng mỗi epoch.

**Dừng sớm dựa trên gì:** dựa vào **chỉ số xếp hạng trên tập valid** (`valid_metric: NDCG@10`, càng lớn càng tốt), không dựa vào valid loss (RecBole không hề tính valid loss). Cụ thể, sau mỗi epoch (`eval_step: 1`):

1. Chạy xếp hạng toàn bộ item cho các user trong valid, tính NDCG@10.
2. Nếu NDCG@10 ≥ mức tốt nhất từ trước: lưu checkpoint, đặt bộ đếm về 0. Nếu không: tăng bộ đếm.
3. Dừng khi bộ đếm vượt `stopping_step`. Với giá trị 8, mô hình dừng sau **9** epoch liên tiếp không cải thiện (RecBole dùng `>` chứ không phải `≥`).

Checkpoint lưu là của epoch tốt nhất, không phải epoch cuối.

**Vì sao không dừng theo valid loss:** loss của LightKG là BPR với negative lấy ngẫu nhiên cộng loss tương phản. Hai thứ này không đo thứ ta cần (xếp hạng đúng các bài sẽ nghe lần đầu trong cả catalog 64 nghìn bài). Loss có thể giảm hoặc đi ngang trong khi NDCG đã xấu đi, đặc biệt khi mô hình học quá khớp với train. Ngoài ra loss tương phản phụ thuộc kích thước batch nên khó so giữa các cấu hình. Chọn theo NDCG@10 trực tiếp là chuẩn cho bài toán này và khớp với bài báo.

Hai điểm cần nhớ khi dùng NDCG@10 valid:

- Chỉ khoảng 600 user đánh giá nên đường NDCG@10 nhiễu; dùng `stopping_step: 8` (thay vì 3–5) để không dừng nhầm vì một vài epoch tụt nhẹ.
- Chọn epoch có điểm cao nhất trên valid làm điểm valid lạc quan hơn thực tế một chút. Vì vậy số cuối cùng phải lấy từ test, chạy một lần.

**Lỗi đã sửa liên quan tới test:** LightKG giữ sẵn embedding đã lan truyền và chỉ tính lại khi cờ `model.test` là `False`. Sau lần valid cuối, cờ này vẫn là `True` nên `--evaluate-test` sẽ chấm test bằng embedding của **epoch cuối**, không phải checkpoint tốt nhất mà RecBole vừa nạp lại. Ta đã đặt lại cờ trong `train.py` trước khi đánh giá test. Khi viết code phục vụ (web) sau này, cũng phải đặt `model.test = False` sau khi nạp checkpoint. (Code gốc của LightKG, `main.py`, có cùng điểm này.)

**So sánh với bài báo và độ tin cậy:**

- Số của ta không so trực tiếp được với bài báo: bài báo chia ngẫu nhiên 8:1:1 trên dữ liệu nhỏ hơn nhiều, ta chia theo thời gian (`CLAUDE.md`).
- Theo `EXPERIMENTS.md`: ít nhất 3 seed, và chênh lệch nhỏ hơn một độ lệch chuẩn thì coi là hòa.

## 7. Có cần tune tham số không?

**Cập nhật 2026-11-25 sau 3 lần train base:** có, nhưng có giới hạn. Đường học của base (`EXPERIMENT_LOG.md` mục 1) cho thấy đỉnh valid ở epoch 2–3 rồi giảm chậm trong khi BPR train tiếp tục rơi (0,57 → 0,085), tức **quá khớp**; số hạng tương phản gần như hằng số từ epoch 1 nên ở β_i = 1e-7 nó không chống quá khớp. Vì vậy câu cũ "không cần tune dropout, `weight_decay`" **không còn đúng**: hai tham số này nay là ứng viên chính.

**Quy ước:** chỉ tune LightKG; LightGCN và Pop không tune (hết thời gian). Cách chọn và cách báo cáo (Bảng 1 so sánh cùng cấu hình mẫu, Bảng 2 kết quả cuối) ghi ở `EXPERIMENTS.md` mục "Quy ước chung". Tóm tắt: sàng lọc 1 seed trên valid, xác nhận 3 seed, test đúng một lần, chênh dưới 1 độ lệch chuẩn (~0,002 NDCG@10) là hòa và giữ cấu hình mẫu.

**Đợt sàng lọc (4 GPU, đã chốt, lệnh ở mục 3.3):**

1. `learning_rate=0.0001`: làm đỉnh trải ra nhiều epoch hơn, checkpoint tốt nhất ít phụ thuộc vào việc đánh giá thưa (mỗi epoch một lần).
2. `item_loss=1e-6`: số hạng tương phản đủ mạnh để có thể chống quá khớp (ở 1e-7 nó chỉ có tác dụng ở epoch đầu, xem `EXPERIMENT_LOG.md` mục 4). Lưu ý: ở 1e-6 số hạng này lớn hơn BPR khoảng 6 lần lúc đầu (0,40 × 10 so với 0,69), có thể làm chậm việc học BPR; đó chính là điều đợt sàng lọc kiểm.
3. `weight_decay=5e-4` (gấp 10 lần): chống quá khớp trực tiếp.
4. `mess_dropout_rate=0.3`: chống quá khớp bằng dropout. (`node_dropout_rate` không được mã đọc.)

**Để sau:** `cos_loss=0` (bỏ loss tương phản; chỉ khi đủ thời gian), `layer=3`, `sample_num=5` (chủ yếu để giảm chi phí), `learning_rate=0.001` (ngược hướng với 1, không ưu tiên khi đỉnh đã đến quá sớm). Nhiệt độ 0,6 và `embedding_size` giữ nguyên.

**Khuyến nghị về phạm vi:** mục tiêu cuối là hệ gợi ý cho web, không phải bài ablation (D19). Mỗi lần chạy mất vài giờ và test chỉ chạy một lần, nên không quét lưới: bốn cấu hình song song, chọn tối đa hai cấu hình dẫn đầu để xác nhận với 3 seed.

**Thứ tự so với thí nghiệm KG:** các nút của KG (A0–A7 trong `EXPERIMENTS.md`) ảnh hưởng nhiều hơn các siêu tham số trên. Siêu tham số nên được chốt **trước** các thí nghiệm KG ở mức "đủ ổn", vì mọi so sánh KG sau đó dùng chung một cấu hình; không tune lại cho từng biến thể KG.

## 8. Việc còn lại

- **Log:** đã có W&B, dòng `loss parts` (mục 6) và `result.json` mỗi run (gom bằng `python scripts/server/summarize_runs.py`). Đường học theo epoch vẫn chỉ có ở W&B và file log.
- **Công cụ:** đã có `--set KEY=VALUE` (lặp lại được, ví dụ `--set learning_rate=0.001 --set layer=3 --set item_loss=1e-6`) và `--seed N`. `--set` không nhận `seed`, `epochs`, `data_path`, `checkpoint_dir` (đã có cờ riêng). Các cờ này đã chạy thử cùng RecBole trên dữ liệu thu nhỏ (CPU); chưa chạy trên GPU thật.
- **Chạy song song:** khi có `--run-name X`, checkpoint nằm ở `runs/lightkg/<implementation>/X/checkpoints/` (baseline: `runs/<model>/X/`), nên nhiều lần chạy khởi động cùng giây không ghi đè nhau. Luôn đặt `--run-name` khi chạy song song; `scripts/server/launch_run.sh` làm việc này.
- **GPU dùng chung:** cần ~20–25 GB trống trên một GPU (ước lượng); nếu người khác chiếm lại bộ nhớ giữa chừng, lần train sẽ lỗi hết bộ nhớ (checkpoint tốt nhất vẫn còn).
- **So sánh LightGCN** cùng split (D19): code đã có (`--model lightgcn`, mục 3.1), chưa chạy trên GPU. **Đánh giá tách warm/cold** (T3 trong `TASKS.md`): chưa làm, chờ chốt định nghĩa.
- **Mô hình cuối** train lại trên `lastfm1k_full` (D24): chưa làm.
