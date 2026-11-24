# TRAINING.md - quá trình huấn luyện LightKG

File này mô tả cách ta train LightKG trên Last.fm-1K, các tham số đã chọn và lý do, và những tham số có thể cần tune. Quyết định về dữ liệu và KG nằm ở `DECISION_LOG.md`; các thí nghiệm ablation KG nằm ở `EXPERIMENTS.md`. Hướng dẫn lệnh ngắn của code nằm ở `src/rec_sys_kg/lightkg/README.md`.

**Trạng thái (2026-11-24):** chưa có lần train đầy đủ nào. Mọi con số về thời gian dưới đây được ghi rõ là **đo** hay **ước lượng**.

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
- Mô hình cuối sẽ train lại trên `lastfm1k_full` (D24). Phần đó chưa làm.

## 2. Mô hình và ba cách tính similarity

LightKG: lan truyền tuyến tính trên đồ thị gộp user-item-KG (mỗi loại quan hệ một hệ số vô hướng cho mỗi chiều), loss = BPR + loss tương phản (contrastive) giữa các nút cùng loại. Loss tương phản cần một khối similarity cỡ `batch × batch` cho mỗi batch, gồm số đường đi hai bước `A²` và cạnh trực tiếp `A`.

Code ở `src/rec_sys_kg/lightkg/`, chọn bằng `--implementation`:

| Giá trị | Cách tính khối similarity | Dùng khi |
|---|---|---|
| `gpu` (**dùng để train**) | Ma trận kề dày float16 trên GPU (~8,6 GB), mỗi khối là một phép nhân ma trận float32 | Có GPU lớn (A100 40 GB) |
| `on-demand` | scipy trên CPU | Chỉ để đối chiếu; **đo được ~8 giây/batch trên CPU 16 luồng của máy local, tức ~18 giờ/epoch** |
| `full` | Dựng trước toàn ma trận `A²` | Không chạy nổi trên dữ liệu này (~38,6 GB RAM) |

Ba bản cho cùng giá trị similarity. Bản `gpu` đã được kiểm trên CPU: khớp công thức scipy trên đồ thị ngẫu nhiên (chênh lệch 0,0), cho cùng loss một batch với bản `on-demand` và chạy trọn vẹn 3 epoch + đánh giá test trên dữ liệu thu nhỏ (80 user). **Chưa kiểm trên dữ liệu đầy đủ và GPU thật**; việc đó là các bước 2–4 của mục 3.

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

# 5. Train (chạy nền); chốt --max-epochs theo bước 4
nohup python -m rec_sys_kg.lightkg.train --implementation gpu --max-epochs 30 > train.log 2>&1 &
tail -f train.log
```

- Test **không** được đánh giá trong lúc chọn cấu hình. Chỉ thêm `--evaluate-test` khi đã chốt cấu hình, và chạy một lần (quy ước ở `EXPERIMENTS.md`).
- Môi trường: project riêng `envs/lightkg/` (khác `pyproject.toml` gốc của pipeline dữ liệu vì RecBole 1.1.1 cần `numpy<1.24`, `pandas<2`): Python 3.9–3.11, torch 2.0.0 CUDA 11.8, `torch_sparse`/`torch_scatter` bản dựng sẵn, RecBole 1.1.1, wandb; phiên bản được khóa trong `uv.lock`. `torch_sparse` import cả `torch_scatter` dù metadata không khai báo, nên cả hai đều phải có.
- Kết quả: checkpoint ở `runs/lightkg/gpu/checkpoints/*.pth`, log RecBole ở `log/LightKGGpu/`. Tải về bằng Jupyter (chuột phải → Download).
- Code chỉ chạy một tiến trình, một GPU. Bốn GPU chỉ có ích khi chạy bốn cấu hình hoặc bốn seed song song (mỗi lệnh một `CUDA_VISIBLE_DEVICES` khác nhau).

## 4. Thời gian dự kiến

| Mục | Giá trị | Nguồn |
|---|---|---|
| Số batch mỗi epoch | 8.085 (1.655.786 × 10 negative / 2048) | tính |
| Bản `on-demand` (CPU) | ~8 giây/batch → ~18 giờ/epoch | **đo** (microbenchmark khối similarity, không chạy mô hình đầy đủ) |
| Bản `gpu`, 1 A100 | ~0,1 giây/batch → ~8–20 phút/epoch | **ước lượng**, chưa đo; số thật lấy từ `--benchmark-batches` |
| 30 epoch | ~4–10 giờ | ước lượng |
| 100 epoch | ~13–33 giờ | ước lượng |

## 5. Tham số đã chọn

Nguồn là `configs/lightkg/lastfm1k.yaml`. Giá trị lấy từ file yaml Last.FM của LightKG gốc (bài báo dò 30 lượt Bayesian trên tập nhỏ hơn dữ liệu ta khoảng 40 lần), chưa tune lại cho dữ liệu của ta.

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
| **Số epoch tối đa** | **30 cho lần chạy đầu** (`--max-epochs`) | LightKG gốc không đặt số epoch cố định mà để RecBole dừng sớm. Mỗi epoch của ta có ~8.000 lần cập nhật, nhiều gấp khoảng 40 lần bài báo nên dự kiến hội tụ sau ít epoch hơn; **chưa kiểm chứng**. Nếu NDCG@10 valid còn tăng ở epoch 30 thì chạy lại với 50 |
| **`stopping_step`** | **8** (bài báo: 20) | Ngừng khi 8 epoch liên tiếp không cải thiện. Đổi vì mỗi epoch tốn hàng phút; patience 20 trong giới hạn 30 epoch gần như không bao giờ dừng sớm. Chỉ ảnh hưởng lúc dừng, không ảnh hưởng checkpoint tốt nhất |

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

**Trước lần chạy đầu: không tune gì.** Chạy cấu hình mục 5 để có mốc, đo thời gian thật, và xem đường học.

**Sau đó, theo thứ tự ưu tiên** (từ chắc chắn đáng làm đến tùy chọn). Mỗi lần chỉ đổi một tham số, so trên valid:

1. **Kiểm tra loss tương phản có giúp không** (`cos_loss: 0` so với `1`, cùng seed). Đây là câu hỏi quan trọng nhất vì loss tương phản làm mỗi epoch chậm đi nhiều. Nếu bỏ nó mà NDCG@10 valid không thua cấu hình đầy đủ, ta tiết kiệm được cả thời gian train lẫn bộ nhớ GPU. Chạy bản `--no-ssl` rất rẻ nên nên làm.
2. **`item_loss` (β_i)**: thử 1e-6 và 1e-8 quanh 1e-7. Loại tham số này nhạy với dữ liệu. Ước tính thô: với batch 2048, số hạng β_i ≈ 1e-7 nhân khoảng 4 triệu phần tử `exp(...)` cho ra phần đóng góp cỡ 0,4, cùng bậc với BPR (~0,7 lúc đầu); đó là lý do không nên mặc định rằng giá trị của bài báo vẫn hợp. `user_loss` đi theo cùng tỉ lệ (1/10), không cần tune riêng.
3. **`learning_rate`**: thử 0,001 (nhanh hơn, có thể đỡ tốn epoch). Đổi sang 0,0005 hay 0,001 chủ yếu ảnh hưởng tốc độ hội tụ.
4. **`layer`**: thử 3 (bài báo cho thấy 2 hay 3 thường là tốt nhất). Tốn thêm một lần lan truyền mỗi batch.
5. **`sample_num` (negative)**: thử 5. Chủ yếu để giảm chi phí (một nửa thời gian mỗi epoch), không để tăng độ chính xác.

**Không cần tune:** `embedding_size`, hai tỉ lệ dropout, `weight_decay`, nhiệt độ 0,6. Các giá trị này ổn định trong bài báo và tác động nhỏ so với 1–2 ở trên; chỉ đụng tới khi kết quả bất thường.

**Khuyến nghị về phạm vi:** mục tiêu cuối là hệ gợi ý cho web, không phải bài ablation (D19). Chỉ cần làm mục 1, rồi 2–3 nếu cần. Mỗi lần chạy mất vài giờ và test chỉ chạy một lần, nên không quét lưới. Có bốn GPU nên chạy bốn cấu hình song song, rồi chọn tối đa hai cấu hình dẫn đầu để xác nhận với 3 seed.

**Thứ tự so với thí nghiệm KG:** các nút của KG (A0–A7 trong `EXPERIMENTS.md`) ảnh hưởng nhiều hơn các siêu tham số trên. Siêu tham số nên được chốt **trước** các thí nghiệm KG ở mức "đủ ổn" (mục 1–3), vì mọi so sánh KG sau đó dùng chung một cấu hình; không tune lại cho từng biến thể KG.

## 8. Việc còn lại

- **Log:** đã có W&B và dòng `loss parts` (mục 6). Chưa có file CSV/JSON; nếu cần thì đọc từ file log hoặc xuất từ W&B.
- **Công cụ:** đã có `--set KEY=VALUE` (lặp lại được, ví dụ `--set learning_rate=0.001 --set layer=3 --set item_loss=1e-6`) và `--seed N`. `--set` không nhận `seed`, `epochs`, `data_path`, `checkpoint_dir` (đã có cờ riêng). Các cờ này đã chạy thử cùng RecBole trên dữ liệu thu nhỏ (CPU); chưa chạy trên GPU thật.
- **Chạy song song:** khi có `--run-name X`, checkpoint nằm ở `runs/lightkg/<implementation>/X/checkpoints/`, nên nhiều lần chạy khởi động cùng giây không ghi đè nhau. Luôn đặt `--run-name` khi chạy song song.
- **GPU dùng chung:** cần ~20–25 GB trống trên một GPU (ước lượng); nếu người khác chiếm lại bộ nhớ giữa chừng, lần train sẽ lỗi hết bộ nhớ (checkpoint tốt nhất vẫn còn).
- **So sánh LightGCN** cùng split (D19) và **đánh giá cold-item/cold-user**: chưa làm.
- **Mô hình cuối** train lại trên `lastfm1k_full` (D24): chưa làm.
