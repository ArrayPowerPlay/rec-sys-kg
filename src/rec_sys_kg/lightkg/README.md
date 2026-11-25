# Huấn luyện LightKG

## Có những file nào?

| File | Dùng để làm gì? |
|---|---|
| `on_demand.py` | Mô hình LightKG tính các khối similarity khi batch cần. Đây là bản nên dùng với Last.fm-1K hiện tại. |
| `full_matrix.py` | Mô hình LightKG dựng trước toàn bộ ma trận similarity. Giữ lại để so sánh cách tính. |
| `train.py` | Đọc dữ liệu, chọn mô hình (`--model` = lightkg, lightgcn hoặc pop) và phiên bản LightKG, train, chọn checkpoint theo validation, tùy chọn đánh giá test (`--evaluate-test`, hoặc `--test-checkpoint FILE` không cần train lại), ghi `result.json`. |
| `eval_cold.py` | Bảng cold riêng: xếp hạng chỉ các bài cold từ checkpoint LightKG, so với baseline đơn giản, kèm kiểm tra số warm khớp RecBole (`docs/TRAINING.md` mục 3.4). |
| `configs/common/lastfm1k.yaml` | Phần cấu hình dùng chung cho mọi mô hình (split, tối ưu, lấy mẫu âm, dừng sớm, chỉ số). |
| `configs/lightkg/lastfm1k.yaml` | Siêu tham số riêng của LightKG, dùng chung cho các phiên bản. |
| `configs/lightgcn/lastfm1k.yaml`, `configs/pop/lastfm1k.yaml` | Phần riêng của hai baseline. |

Lệnh chạy trên server GPU, baseline và kế hoạch 4 GPU: `docs/TRAINING.md` mục 3.

Hai phiên bản dùng chung forward pass, BPR loss, contrastive loss và dữ liệu.
Khác nhau ở cách lưu/tính ma trận similarity:

- `on-demand`: giữ ma trận kề sparse, chỉ tính khối cần cho batch hiện tại.
- `full`: tính trước toàn ma trận. Với dữ liệu hiện tại, phép tính này từng cần
  khoảng 38,6 GB RAM và không chạy được trên máy thử nghiệm. Chỉ dùng để so sánh
  trên máy đủ bộ nhớ hoặc dữ liệu nhỏ.

## Trước khi chạy

1. Tạo dữ liệu bằng các bước 1–7 ở README ngoài cùng. Runner cần các file nằm
   trong `data/processed/lastfm1k/`; dữ liệu này đang được giữ local và không
   nằm trong Git.
2. Cài môi trường mô hình riêng trong WSL/Conda `lightkg` (Python 3.9,
   PyTorch 2.0.0, RecBole 1.1.1 cùng các dependency của LightKG). Môi trường
   `uv` của pipeline dữ liệu dùng Python 3.11 và không thay thế môi trường này.
3. Mở WSL tại thư mục gốc repo và khai báo đường dẫn package:

   ```bash
   export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
   ```

Các lệnh bên dưới đều chạy từ thư mục gốc repo trong WSL.

## Kiểm tra trước khi train

Kiểm tra RecBole đọc được dữ liệu và các split:

```bash
conda run --no-capture-output -n lightkg \
  python -m rec_sys_kg.lightkg.train --check-data
```

Kiểm tra các khối similarity của bản `on-demand` khớp với phép tính tham chiếu
trên một số cặp user/item:

```bash
conda run --no-capture-output -n lightkg \
  python -m rec_sys_kg.lightkg.train --check-similarity
```

Chạy thử một batch train có forward và backward, không train hết một epoch:

```bash
conda run --no-capture-output -n lightkg \
  python -m rec_sys_kg.lightkg.train \
  --check-train-step --train-batch-size 16 --negative-samples 1
```

## Train và chọn mô hình

Train bản khuyến nghị, dùng validation để chọn checkpoint và dừng sớm khi
validation không cải thiện:

```bash
conda run --no-capture-output -n lightkg \
  python -m rec_sys_kg.lightkg.train \
  --implementation on-demand --max-epochs 100
```

Mặc định runner dùng cấu hình trong YAML, gồm 10 negative samples và chọn theo
`NDCG@10`. `--max-epochs 100` là số epoch tối đa; `stopping_step: 20` cho phép
dừng sớm. Thời gian train phụ thuộc máy; lượt epoch đầy đủ trên CPU ở máy thử
nghiệm đã chạy hơn một giờ nhưng chưa kết thúc, nên chưa có thời gian epoch đo
được.

Checkpoint và log của từng cách tính được tách theo thư mục:

- `runs/lightkg/on-demand/`
- `runs/lightkg/full/`

Log của RecBole nằm trong `log/LightKGOnDemand/` hoặc
`log/LightKGFullMatrix/`. Thư mục `runs/` và `log/` được Git bỏ qua, không
push lên repo.

### Chạy bản dựng full matrix

```bash
conda run --no-capture-output -n lightkg \
  python -m rec_sys_kg.lightkg.train \
  --implementation full --max-epochs 1
```

**Cảnh báo:** không chạy lệnh này trên máy hiện tại với dữ liệu đầy đủ; bước
khởi tạo có thể cần hàng chục GB RAM và dừng trước epoch đầu tiên.

## Đánh giá test

Không bật test trong lúc chọn siêu tham số. Sau khi đã chọn cấu hình dựa trên
validation, mới chạy lại cấu hình đó với `--evaluate-test`, ví dụ:

```bash
conda run --no-capture-output -n lightkg \
  python -m rec_sys_kg.lightkg.train \
  --implementation on-demand --max-epochs 100 --evaluate-test
```

## Việc còn lại

- Train đủ epoch và ghi nhận metric validation để chọn siêu tham số.
- So sánh LightKG với LightGCN trên cùng split.
- Thiết kế cách đánh giá riêng cold-item/cold-user; hiện chưa có kết quả cho hai
  trường hợp này.
- Sau khi chọn cấu hình, train lại trên bộ `lastfm1k_full` cho mô hình cuối.

