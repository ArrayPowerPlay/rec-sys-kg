# rec-sys-kg

Hệ gợi ý nhạc dùng **đồ thị tri thức** (knowledge graph) và mô hình **LightKG** (KDD 2025), xây trên bộ dữ liệu lịch sử nghe nhạc Last.fm-1K. Repo gồm đủ các phần: xử lý dữ liệu, dựng đồ thị, huấn luyện mô hình và một trang web demo.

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

## Web demo làm được gì

- Đăng ký, đăng nhập, tìm bài hát, xem trang bài hát và trang nghệ sĩ.
- Người dùng mới chọn thể loại, nghệ sĩ hoặc bài hát mình thích để nhận gợi ý ngay. Khi chưa chọn gì, web hiện các bài phổ biến.
- Bấm thích thêm thì danh sách gợi ý đổi ngay.
- Đóng vai một người dùng có sẵn trong Last.fm-1K để xem gợi ý dựa trên lịch sử nghe của họ.
- Giới thiệu thêm bài chưa ai nghe từ các nghệ sĩ bạn quan tâm.
- Kèm một dòng giải thích cho mỗi gợi ý, ví dụ cùng nghệ sĩ hoặc nghệ sĩ tương tự.

Khi người dùng mới thích quá ít, và với mục bài chưa ai nghe, web dùng luật đơn giản theo nghệ sĩ thay cho mô hình. Dòng giải thích cũng được lấy từ đồ thị, không phải là lý do mô hình tính ra.

## Đồ thị tri thức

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
| `docs/` | Tài liệu chi tiết |

## Chuẩn bị (một lần)

1. Cài [uv](https://docs.astral.sh/uv/), rồi chạy `uv sync`.
2. Đăng ký API key Last.fm (miễn phí): https://www.last.fm/api/account/create
3. `export LASTFM_API_KEY=<key của bạn>` (không ghi key vào repo).

## Tạo dữ liệu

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

Thư mục `data/` không được push lên repo, nên máy mới cần chạy lại các bước này.

## Huấn luyện mô hình

Cần GPU và môi trường riêng ở `envs/lightkg`. Xem [`docs/ops/TRAINING.md`](docs/ops/TRAINING.md) và [`docs/ops/SERVER_SETUP.md`](docs/ops/SERVER_SETUP.md).

## Chạy web demo

Cần `uv`, Node.js 22 và dữ liệu đã tạo ở trên:

```bash
uv run --project web/backend python scripts/08_build_catalog.py
uv run --project web/backend python scripts/09_export_vectors.py svd   # vector tạm, không cần mô hình đã train
cd web/frontend && npm install && npm run build && cd ../..
cd web/backend && uv run uvicorn app.main:create_app --factory
```

Mở http://127.0.0.1:8000. Cách thay vector tạm bằng vector LightKG: [`web/README.md`](web/README.md).

## Tài liệu

- [`docs/REPO_GUIDE.md`](docs/REPO_GUIDE.md): vai trò từng file và luồng làm việc
- [`docs/dataset/DATASET.md`](docs/dataset/DATASET.md): mô tả bộ dữ liệu
- `docs/dataset/data_processing/stage_1.md` … `stage_7.md`: chi tiết từng bước xử lý
- [`docs/kg/KG.md`](docs/kg/KG.md): đồ thị tri thức
- [`docs/cold_start/`](docs/cold_start/): cách xử lý người dùng mới và bài hát mới
- [`docs/planning/DECISION_LOG.md`](docs/planning/DECISION_LOG.md): các quyết định đã chốt và còn mở

## Lưu ý sử dụng

Bộ dữ liệu Last.fm-1K chỉ cho dùng phi thương mại. Trước khi công khai dịch vụ, cần kiểm tra quyền sử dụng dữ liệu và điều khoản Last.fm API. Web demo hiện chỉ nên chạy cục bộ.
