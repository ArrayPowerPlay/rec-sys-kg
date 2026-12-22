# rec-sys-kg

Hệ gợi ý nhạc dùng **đồ thị tri thức** (knowledge graph) và mô hình **LightKG** (KDD 2025), xây trên bộ dữ liệu lịch sử nghe nhạc Last.fm-1K. Repo gồm đủ các phần: xử lý dữ liệu, dựng đồ thị, huấn luyện, đánh giá và một trang web demo.

**Mục lục:** [Mô hình](#mô-hình-làm-được-gì) · [Kết quả](#kết-quả) · [Dữ liệu và đồ thị](#dữ-liệu-và-đồ-thị-tri-thức) · [Web demo](#web-demo-làm-được-gì) · [Cài đặt](#cài-đặt) · [Tài liệu](#tài-liệu) · [Nguồn và giấy phép](#nguồn-và-giấy-phép)

## Mô hình làm được gì

Mục tiêu là giúp người dùng **khám phá nhạc mới**: gợi ý những bài họ chưa từng nghe nhưng có khả năng sẽ thích.

Mô hình học từ hai nguồn:

- **Lịch sử nghe**: ai đã nghe bài nào, từ đó nhận ra những người có gu giống nhau.
- **Đồ thị tri thức**: bài hát do nghệ sĩ nào trình bày, nghệ sĩ nào giống nhau, mỗi nghệ sĩ thuộc thể loại hay phong cách gì.

Nhờ vậy mô hình có thể:

- Gợi ý một danh sách bài hát riêng cho từng người dùng.
- Tận dụng mối liên hệ giữa bài hát, nghệ sĩ và thể loại, không chỉ dựa vào việc nhiều người cùng nghe.
- Cho điểm cả những bài chưa ai nghe, nếu bài đó đã được nối vào đồ thị qua nghệ sĩ của nó.
- Tạo hồ sơ cho người dùng mới từ vài bài họ chọn, không cần huấn luyện lại toàn bộ mô hình.

## Kết quả

Dữ liệu được chia theo thời gian: học từ các lượt nghe trước, dự đoán những bài người dùng nghe lần đầu ở giai đoạn sau. Mỗi mô hình xếp hạng toàn bộ 64.662 bài trong danh mục, trừ các bài người dùng đã nghe. NDCG@10 càng cao càng tốt.

| Mô hình | NDCG@10 (valid) | NDCG@10 (test) |
|---|---|---|
| **LightKG** (dùng đồ thị) | **0,0905 ± 0,0012** | **0,0536 ± 0,0020** |
| LightGCN (không dùng đồ thị) | 0,0845 ± 0,0001 | 0,0455 ± 0,0008 |
| Bài phổ biến gần đây | 0,0676 | 0,0365 |

LightKG và LightGCN: trung bình ± độ lệch chuẩn của 3 lần train.

Những điểm còn hạn chế:

- **Bài chưa ai nghe:** LightKG tốt hơn chọn ngẫu nhiên, nhưng kém luật đơn giản "bài của nghệ sĩ mà người dùng hay nghe" (test 0,0113 so với 0,0285). Vì vậy web demo dùng luật này.
- **Người dùng mới:** với 20 bài đầu tiên của mỗi người, LightKG đạt 0,0461 ± 0,0018 trên test, hơn bài phổ biến gần đây (0,0370). Kết quả này mới đo trên một cách chia người dùng, và LightGCN (mới train 1 lần) đạt 0,0528 trên cùng tập test.
- **Từng phần của đồ thị:** bỏ bớt tag hoặc mối nối nghệ sĩ giống nhau chưa cho thấy khác biệt rõ.

Bảng đầy đủ và cách đọc: [`docs/results/EXPERIMENT_RESULTS.md`](docs/results/EXPERIMENT_RESULTS.md).

## Web demo làm được gì

- Đăng ký, đăng nhập, tìm bài hát, xem trang bài hát và trang nghệ sĩ.
- Người dùng mới chọn thể loại, nghệ sĩ hoặc bài hát mình thích để nhận gợi ý ngay. Khi chưa chọn gì, web hiện các bài phổ biến.
- Bấm thích thêm thì danh sách gợi ý đổi ngay.
- Đóng vai một người dùng có sẵn trong Last.fm-1K để xem gợi ý dựa trên lịch sử nghe của họ.
- Giới thiệu thêm bài chưa ai nghe từ các nghệ sĩ bạn quan tâm.
- Kèm một dòng giải thích cho mỗi gợi ý, ví dụ cùng nghệ sĩ hoặc nghệ sĩ tương tự.

Khi người dùng mới thích quá ít, và với mục bài chưa ai nghe, web dùng luật đơn giản theo nghệ sĩ thay cho mô hình. Dòng giải thích cũng được lấy từ đồ thị, không phải là lý do mô hình tính ra.

## Dữ liệu và đồ thị tri thức

Last.fm-1K gồm 992 người dùng và khoảng 19,15 triệu lượt nghe (2005 – 2009). Sau khi làm sạch và lọc, repo tạo hai bản dữ liệu:

| | `lastfm1k` (để đánh giá) | `lastfm1k_full` (để chạy web) |
|---|---|---|
| Người dùng | 884 | 980 |
| Bài hát | 64.662 | 80.901 |
| Cặp (người dùng, bài hát) để học | 1.655.786 | 2.165.206 |
| Mối nối trong đồ thị | 140.142 | 171.742 |

Đồ thị có 3 loại nút (bài hát, nghệ sĩ, tag thể loại/phong cách) và các mối nối:

| Mối nối | Ý nghĩa |
|---|---|
| Bài hát → Nghệ sĩ | Ai trình bày bài này |
| Nghệ sĩ → Nghệ sĩ | Hai nghệ sĩ có phong cách giống nhau |
| Nghệ sĩ → Tag | Thể loại, phong cách của nghệ sĩ (chia ba mức: hiếm, vừa, rộng) |

![Sơ đồ đồ thị tri thức](docs/kg/KG.svg)

## Cấu trúc repo

| Thư mục | Nội dung |
|---|---|
| `scripts/` | Pipeline xử lý dữ liệu và dựng đồ thị |
| `src/rec_sys_kg/lightkg/` | Huấn luyện và đánh giá mô hình |
| `configs/` | Cấu hình mô hình |
| `envs/lightkg/` | Môi trường riêng để huấn luyện (PyTorch, RecBole) |
| `web/` | Web demo: backend FastAPI, giao diện React |
| `experiments/` | Các script phân tích, thử nghiệm |
| `reports/` | Số liệu thống kê do pipeline sinh ra |
| `docs/` | Tài liệu chi tiết |

## Cài đặt

1. Cài [uv](https://docs.astral.sh/uv/), rồi tải repo:

   ```bash
   git clone https://github.com/ArrayPowerPlay/rec-sys-kg.git
   cd rec-sys-kg
   uv sync
   ```

2. Đăng ký API key Last.fm (miễn phí): https://www.last.fm/api/account/create
3. Chạy `export LASTFM_API_KEY=<key của bạn>`, hoặc ghi dòng `LASTFM_API_KEY=<key của bạn>` vào file `.env` ở thư mục gốc (Git đã bỏ qua file này).

### Tạo dữ liệu

Chạy theo thứ tự, từ thư mục gốc repo:

| # | Lệnh | Mất bao lâu | Việc làm |
|---|---|---|---|
| 0 | `uv run python scripts/download_dataset.py` | lâu (tải ~670 MB, tự tiếp tục khi đứt) | Tải dữ liệu; lần sau chỉ kiểm tra tính toàn vẹn |
| 1 | `uv run python scripts/01_clean_ids.py` | ~2 phút | Làm sạch, thống nhất ID bài hát và nghệ sĩ |
| 2 | `uv run python scripts/02_build_pairs.py` | vài giây | Gộp lượt nghe thành cặp (người dùng, bài hát) |
| 3 | `uv run python scripts/03_split_kcore.py` | vài giây | Chia tập theo thời gian, lọc bài và người dùng quá ít dữ liệu |
| 4 | `uv run python scripts/04_crawl_list.py` | vài giây | Lập danh sách cần lấy thông tin |
| 5 | `uv run python scripts/05_crawl_lastfm.py` | ~1 giờ | Lấy thông tin nghệ sĩ từ Last.fm. Cần `LASTFM_API_KEY`; thử trước với `--limit 50`; dừng và chạy lại thoải mái |
| 6 | `uv run python scripts/06_build_kg.py` | ~15 giây | Dựng đồ thị tri thức |
| 7 | `uv run python scripts/07_export_recbole.py` | vài giây | Xuất file cho mô hình; phải in `all consistency checks passed` |

Dữ liệu và mô hình đã train không nằm trong repo, nên máy mới cần chạy lại các bước này.

### Huấn luyện mô hình

Cần máy Linux có GPU NVIDIA (nên còn trống từ 25 GB bộ nhớ) và môi trường riêng ở `envs/lightkg`:

```bash
(cd envs/lightkg && uv sync --frozen)
source envs/lightkg/.venv/bin/activate
export PYTHONPATH="$PWD/src"
python -m rec_sys_kg.lightkg.train --implementation gpu --max-epochs 50 --seed 2020 --run-name base_s2020
```

Các tùy chọn khác, cách chạy LightGCN và cách đánh giá: [`docs/ops/TRAINING.md`](docs/ops/TRAINING.md) và [`docs/ops/SERVER_SETUP.md`](docs/ops/SERVER_SETUP.md).

### Chạy web demo

Cần `uv`, Node.js 22 và dữ liệu đã tạo ở trên:

```bash
uv run --project web/backend python scripts/08_build_catalog.py
uv run --project web/backend python scripts/09_export_vectors.py svd   # vector tạm, không cần mô hình đã train
cd web/frontend && npm install && npm run build && cd ../..
cd web/backend && uv run uvicorn app.main:create_app --factory
```

Mở http://127.0.0.1:8000. Vector tạm (`svd`) chỉ học từ lịch sử nghe, **không dùng đồ thị tri thức**, nên không phản ánh chất lượng của LightKG. Cách thay bằng vector LightKG: [`web/README.md`](web/README.md).

## Tài liệu

- [`docs/REPO_GUIDE.md`](docs/REPO_GUIDE.md): vai trò từng file và luồng làm việc
- [`docs/dataset/DATASET.md`](docs/dataset/DATASET.md): mô tả bộ dữ liệu
- [`docs/dataset/data_processing/`](docs/dataset/data_processing/): chi tiết từng bước xử lý
- [`docs/kg/KG.md`](docs/kg/KG.md): đồ thị tri thức
- [`docs/cold_start/`](docs/cold_start/): cách xử lý người dùng mới và bài hát mới
- [`docs/planning/DECISION_LOG.md`](docs/planning/DECISION_LOG.md): các quyết định đã chốt và còn mở

## Nguồn và giấy phép

- **Mô hình:** Li và cộng sự, *LightKG: Efficient Knowledge-Aware Recommendations with Simplified GNN Architecture*, KDD 2025 ([bài báo](https://arxiv.org/abs/2506.10347), [mã gốc](https://github.com/1371149/LightKG)).
- **Lịch sử nghe:** [Last.fm-1K](http://ocelma.net/MusicRecommendationDataset/lastfm-1K.html), Òscar Celma, *Music Recommendation and Discovery*, Springer, 2010. Bộ dữ liệu chỉ cho dùng **phi thương mại**.
- **Tag và nghệ sĩ giống nhau:** [Last.fm API](https://www.last.fm/api). Cần đọc điều khoản của API trước khi công khai dịch vụ.
- **Web demo** chỉ nên chạy cục bộ, chưa đủ an toàn để đưa lên Internet.
- **Mã nguồn của nhóm:** giấy phép [MIT](LICENSE). Giấy phép này **không** áp dụng cho dữ liệu Last.fm và phần mã lấy từ repo LightKG gốc: `src/rec_sys_kg/lightkg/on_demand.py` được sửa từ mã gốc, mà repo gốc chưa công bố giấy phép.
