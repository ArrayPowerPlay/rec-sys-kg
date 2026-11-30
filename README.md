# rec-sys-kg

Gợi ý nhạc bằng knowledge graph (mô hình LightKG) trên Last.fm-1K. File này chỉ liệt kê **việc bạn cần làm**; chi tiết từng bước nằm trong `docs/`.

Muốn hiểu cấu trúc toàn repo, vai trò từng file, luồng dữ liệu/train và trạng thái hiện tại: xem [`docs/REPO_GUIDE.md`](docs/REPO_GUIDE.md).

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
| 6 | `uv run python scripts/06_build_kg.py` | ~15 giây | Ngưỡng KG đã chốt (D31, xem `docs/dataset/THRESHOLD.md`) |
| 7 | `uv run python scripts/07_export_recbole.py` | vài giây | Phải in `all consistency checks passed` |

Bước 1–7 đã được chạy trên dữ liệu thật ở máy local. Các file trong `data/`
không được push lên repo; máy khác cần chạy lại pipeline để tạo dữ liệu.

## Trạng thái và việc tiếp theo

Theo kết quả hiện có, pipeline 1–7 đã chạy trên dữ liệu thật; LightKG, LightGCN, Pop, thí nghiệm ablation KG, cold-item cơ bản và mô hình full cũng đã có kết quả. Xem [`docs/EXPERIMENT_RESULTS.md`](docs/EXPERIMENT_RESULTS.md) và [`docs/TASKS.md`](docs/TASKS.md) thay vì các checklist cũ trong những tài liệu hướng dẫn khác.

- Cold-item: chạy thí nghiệm joint warm+cold bằng `eval_joint.py` trên GPU server với checkpoint LightKG eval; chọn trọng số trên valid rồi đánh giá test một lần. Hướng dẫn ở [`docs/REPO_GUIDE.md`](docs/REPO_GUIDE.md).
- Cold-user: đã có đánh giá baseline user-disjoint tại `docs/COLD_START.md`; chưa có đánh giá LightKG inductive trên user holdout.
- Backend phục vụ gợi ý chưa có trong repo này.
- Nếu clone repo sang máy khác, dữ liệu trong `data/` không được push nên phải tạo lại theo bảy bước ở trên.
- Trước khi công khai dịch vụ, kiểm tra quyền sử dụng dataset và điều khoản Last.fm API.

## Tài liệu

- `docs/DECISION_LOG.md`: các quyết định đã chốt và còn mở
- `docs/dataset/DATASET.md`: mô tả bộ dữ liệu và các trường
- `docs/dataset/data_processing/stage_1.md` … `stage_7.md`: chi tiết từng bước xử lý
- `src/rec_sys_kg/lightkg/README.md`: cách kiểm tra và train hai phiên bản LightKG
