# Web demo hệ gợi ý

FastAPI + SQLite (`backend/`) và React + Vite (`frontend/`). Backend không cần PyTorch: nó đọc
vector đã xuất sẵn và chấm điểm `vector user · vector bài`.

```
scripts/08_build_catalog.py   -> data/serving/catalog.db    (bài, nghệ sĩ, tag, lịch sử nghe)
scripts/09_export_vectors.py  -> data/serving/vectors.npz   (vector user và bài)
backend                       -> data/web/app.db            (tài khoản, lượt thích)
```

Cần: `uv`, Node.js 22, và dữ liệu đã qua stage 3 và 6. Mọi lệnh chạy từ thư mục gốc repo.

## Chạy lần đầu

```bash
uv run --project web/backend python scripts/08_build_catalog.py
uv run --project web/backend python scripts/09_export_vectors.py svd   # vector tạm, xem bên dưới
cd web/frontend && npm install && npm run build && cd ../..
cd web/backend && uv run uvicorn app.main:create_app --factory
```

Mở http://127.0.0.1:8000. Tài liệu API tự sinh ở `/docs`.

## Khi phát triển

Hai terminal:

```bash
cd web/backend  && uv run uvicorn app.main:create_app --factory --reload
cd web/frontend && npm run dev          # http://localhost:5173, chuyển /api sang cổng 8000
```

Test backend (dùng dữ liệu giả, không cần dataset): `cd web/backend && uv run pytest`.

## Thay vector tạm bằng LightKG

Vector `svd` là SVD trên ma trận nghe, **không dùng đồ thị tri thức**; giao diện hiện băng thông báo
khi đang dùng nó. Không dùng nó để nhận xét chất lượng LightKG.

1. Lấy từ server: thư mục `checkpoints/` của run full (`.pth` và `id_mappings.json`) **và** đúng thư mục
   `data/processed/lastfm1k_full/` đã dùng để train (`.inter`, `.kg`, `.link`, `entities.tsv`).
   **Không dùng bản `data/processed` tự dựng lại trên máy khác:** cache crawl mỗi máy hơi khác nhau nên
   số tag và thứ tự entity lệch (đã gặp: 171.752 so với 171.742 bộ ba, 260 tag lệch số). Script 09 so
   cả 4 bảng của `id_mappings.json` và dừng nếu lệch, vì khi đó lan truyền sai mà không báo lỗi.
   Vì vậy cũng **đừng chạy lại stage 4–7** trên máy đang chạy web, nếu không sẽ ghi đè bộ của server.
2. Xuất vector trong môi trường mô hình `envs/lightkg` (xem `docs/SERVER_SETUP.md`), CPU là đủ.
   Chạy ngay trên server cũng được rồi tải `vectors.npz` về.

   ```bash
   export PYTHONPATH="$PWD/src"
   python scripts/09_export_vectors.py lightkg --checkpoint <đường dẫn file .pth>
   ```
3. Tạo lại catalog từ đúng thư mục dữ liệu đó (tắt backend trước), rồi khởi động lại:

   ```bash
   uv run --project web/backend python scripts/08_build_catalog.py
   ```

Checkpoint của run **đánh giá** (`dataset = lastfm1k`, không có `id_mappings.json`) cũng xuất được: cần
đúng thư mục `data/processed/lastfm1k/` (stage 4, 6, 7). Kiểm tra ánh xạ bằng
`python -m rec_sys_kg.lightkg.eval_cold --checkpoint <file>`: dòng "valid: ours NDCG@10" phải bằng
`best_valid_score` của run. Model này chỉ học 884 user và 64.662 bài (trước `t1`), không phải model
triển khai D24.

Trên Windows không có GPU, môi trường CPU để xuất vector (đã chạy được):

```powershell
uv venv envs/lightkg/.venv --python 3.9
$py = "envs/lightkg/.venv/Scripts/python.exe"
uv pip install --python $py torch==2.0.0 numpy==1.23.5 "scipy<1.11" "pandas<2" recbole==1.1.1 thop tensorboard pyyaml colorlog colorama
uv pip install --python $py torch-scatter torch-sparse --no-index --find-links https://data.pyg.org/whl/torch-2.0.0+cpu.html
$env:PYTHONPATH = "src"
& $py scripts/09_export_vectors.py lightkg --checkpoint <đường dẫn file .pth>
```

Đã chạy với run full `full_base_s2020` (2026-12-08): 980 user, 80.901 bài có vector, 4 bảng ánh xạ khớp.
Run full không có tập để chấm; kiểm tra thô là bài user đã nghe chiếm ~72% top-100 của chính user đó
(ngẫu nhiên ~2,8%), chỉ để biết vector không hỏng, không phải số đo chất lượng.

Tài khoản và lượt thích nằm trong `app.db` nên không mất khi tạo lại catalog. ID bài hát phụ thuộc
dữ liệu: nếu đổi sang bộ dữ liệu được sinh trên máy khác, hãy xóa `data/web/app.db` để lượt thích cũ
không trỏ nhầm bài.

## Cách gợi ý

| Người dùng | Vector dùng để chấm |
|---|---|
| Mới, chưa chọn gì | không có: trả bài nhiều người nghe |
| Mới, thích 1–4 mục (bài, nghệ sĩ, thể loại) | không dùng vector: luật nghệ sĩ → nghệ sĩ giống (`similar_to`) → chung tag → Pop |
| Mới, thích từ 5 mục | trung bình vector các mục đã thích (nghệ sĩ = 5 bài phổ biến nhất, thể loại = bài của 3 nghệ sĩ phổ biến nhất) |
| Đóng vai user Last.fm | vector đã train |
| Đóng vai, thích thêm | trộn hai vector trên, trọng số lượt thích = n / (n + 10) |

- Bỏ bài đã nghe và đã thích; tối đa 2 bài mỗi nghệ sĩ.
- Mục "Bài khác từ nghệ sĩ của bạn": bài cold (chưa ai nghe) chọn theo luật nghệ sĩ, không dùng mô hình
  (trên bảng cold, luật này hơn LightKG, xem `docs/EXPERIMENT_RESULTS.md` mục 3).
- Dòng giải thích lấy từ đường nối trong KG (cùng nghệ sĩ → `similar_to` → chung tag). Đây **không phải**
  lý do mô hình tính ra.

**Tạm thời, chưa chốt:** luật nghệ sĩ, ngưỡng 5 lượt thích, cách tạo vector cho người dùng mới (fold-in, mục E của `DECISION_LOG.md`) và
các hằng số trong `backend/app/recommender.py` chưa được đánh giá.

## Giới hạn của bản demo

Chỉ chạy cục bộ: không giới hạn số lần đăng nhập sai, không HTTPS, token lưu ở `localStorage`.
Ai đăng ký cũng xem được lịch sử của user Last.fm (ID ẩn danh) mà họ chọn đóng vai.
Dataset chỉ cho dùng phi thương mại.
