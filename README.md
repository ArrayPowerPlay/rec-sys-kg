# rec-sys-kg

Gợi ý nhạc bằng knowledge graph (mô hình LightKG) trên Last.fm-1K. File này chỉ liệt kê **việc bạn cần làm**; chi tiết từng bước nằm trong `docs/`.

## Chuẩn bị (một lần)

1. Cài [uv](https://docs.astral.sh/uv/), rồi `uv sync`.
2. Đăng ký API key Last.fm (miễn phí): https://www.last.fm/api/account/create
3. `export LASTFM_API_KEY=<key của bạn>` (không ghi key vào repo).

## Chạy theo thứ tự

| # | Lệnh | Mất bao lâu | Ghi chú |
|---|---|---|---|
| 0 | `uv run python scripts/download_dataset.py` | lâu (tải ~670 MB, tự tiếp tục khi đứt) | Lần sau chỉ kiểm tra tính toàn vẹn |
| 1 | `uv run python scripts/01_clean_ids.py` | ~2 phút | Xem `reports/stage1_merge_review.csv` để duyệt tay các nhóm gộp |
| 2 | `uv run python scripts/02_build_pairs.py` | vài giây | |
| 3 | `uv run python scripts/03_split_kcore.py` | vài giây | |
| 4 | `uv run python scripts/04_crawl_list.py` | vài giây | |
| 5 | `uv run python scripts/05_crawl_lastfm.py` | **~6 giờ** | Cần `LASTFM_API_KEY`. Thử trước với `--limit 50`. Dừng (Ctrl-C) và chạy lại thoải mái, không gọi lại cái đã có |
| 6 | `uv run python scripts/06_build_kg.py` | ~15 giây | Ngưỡng KG đã chốt (D31, xem `stage_6.md`); kiểm tra mục `similar_to` trong `reports/stage6_kg.json` |
| 7 | `uv run python scripts/07_export_recbole.py` | vài giây | Phải in `all consistency checks passed` |

Bước 1–4 đã được chạy thử trên dữ liệu thật; bước 5 chưa chạy (cần key của bạn), bước 6–7 mới chạy thử trên dữ liệu giả.

## Việc còn lại của bạn

- Chạy lại giai đoạn 6–7 với ngưỡng KG đã chốt (D31) và kiểm tra ngưỡng chặn `similar_to`.
- Quyết các mục "chờ chốt / còn mở" trong `docs/DECISION_LOG.md`.
- Phần mô hình (cài LightKG/RecBole với torch 2.0.0, file YAML, so sánh với LightGCN) và phần web chưa làm.
- Dữ liệu chỉ dùng phi thương mại; đọc điều khoản API Last.fm trước khi công khai web.

## Tài liệu

- `docs/DECISION_LOG.md`: các quyết định đã chốt và còn mở
- `docs/dataset/DATASET.md`: mô tả bộ dữ liệu và các trường
- `docs/dataset/data_processing/stage_1.md` … `stage_7.md`: chi tiết từng bước xử lý
