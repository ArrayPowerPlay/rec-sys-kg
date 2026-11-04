# EXPERIMENTS.md - ablation study

File này ghi các thí nghiệm **ablation** (thử đổi một tham số để xem mô hình tốt hơn hay kém đi), tách khỏi các quyết định chính trong `DECISION_LOG.md`. Số liệu chọn ngưỡng nằm ở `docs/dataset/THRESHOLD.md`. Nhật ký các phép đo hệ số tín hiệu (không chạy mô hình) nằm ở `experiments/EXPERIMENTS.md`.

Mỗi mục: mục đích, cách làm, trạng thái, kết quả (điền khi chạy xong).

---

## A1. `--max-degree-frac` 0,10 so với 0,13

- **Trạng thái:** chưa làm (làm khi có thời gian, sau khi mô hình LightKG chạy được).
- **Vì sao:** ngưỡng 0,10 đã chốt (D31), nhưng so với 0,13 thì chưa có bằng chứng bên nào hơn (`THRESHOLD.md` mục 4.3). Hệ số tín hiệu và độ phủ không phân biệt được; chỉ chạy mô hình mới biết.
- **Hai cấu hình:**
  - 0,10 (mặc định): bỏ 7 tag `rock`, `indie`, `electronic`, `alternative`, `female vocalists`, `pop`, `indie rock`.
  - 0,13: như trên nhưng **giữ thêm `indie rock`** (khoảng 570 cạnh, +3,8%). Tag này vào lớp `artist_tag_broad`. Cap trong khoảng 0,12–0,14 cho cùng bộ tag ở cả bản eval lẫn bản full; nên dùng 0,13 (giữa khoảng).
- **Cách làm:**
  1. Dựng KG với `uv run python scripts/06_build_kg.py --max-degree-frac 0.13` (các tham số khác như `config.py`), rồi `07_export_recbole.py`, cho mỗi cấu hình.
  2. Cùng cấu hình mô hình (LightKG), cùng seed; chạy nhiều seed (ít nhất 3) vì chênh lệch dự kiến nhỏ.
  3. So Recall@K, NDCG@K, MRR trên tập **valid** (không dùng test để chọn). Chênh lệch nhỏ hơn độ lệch giữa các seed thì coi là hòa và giữ 0,10.
- **Kết quả:** (chưa có)
- **Kết luận:** (chưa có)

---

Các ablation khác (thêm tại đây khi làm): `--similar-top-k` 5 so với 10; bật/tắt lớp `broad` (`--broad-degree-frac 0`) (hai núm đã nêu ở D31).
