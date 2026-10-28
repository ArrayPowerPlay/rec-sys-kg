# Giai đoạn 3 — Chia train/valid/test theo thời gian và lọc K-core

- Script: `scripts/03_split_kcore.py` (code: `src/rec_sys_kg/stage3_split.py`)
- Đầu vào: `data/interim/stage2_pairs.parquet`
- Đầu ra (`data/interim/`): `stage3_split.json`, `stage3_eval_train|valid|test.parquet`, `stage3_eval_new_pairs.parquet`, `stage3_full_inter.parquet`; báo cáo `reports/stage3_split.json`
- Tùy chọn: `--min-user-tracks` (mặc định 20), `--min-track-users` (mặc định 10)
- Thời gian chạy: vài giây. Quyết định liên quan: D4, D11, B1, D12, D24.

## Mục đích

Tạo hai bộ dữ liệu: bản **eval** (để chọn mô hình và đo chất lượng) và bản **full** (để huấn luyện lại mô hình cuối, D24). **Không rò rỉ**: mọi thống kê dùng để lọc (K-core) chỉ lấy từ train.

## Các bước

1. **Mốc chia chung cho mọi người** (D4): `t1` = phân vị 80%, `t2` = phân vị 90% của `first_ts` trên **tất cả** cặp.
   Kết quả: `t1 = 2008-10-06`, `t2 = 2009-01-29`.
   - `first_ts < t1` → train; `t1 ≤ first_ts < t2` → valid; còn lại → test.
   - Mỗi cặp nằm trong đúng một tập (vì đã bỏ lượt nghe lại, D3).
   - Trước K-core: train 3.680.110 / valid 460.014 / test 460.014 cặp.
2. **Bản eval — K-core chỉ trên cặp train** (D11, B1), lặp đến khi ổn định (4 vòng): người dùng phải có **≥ 20 bài khác nhau**, bài phải có **≥ 10 người dùng**.
   - Catalog train `T`: 64.662 bài, 4.972 nghệ sĩ, 884 người dùng, mật độ 2,9%.
3. **Valid/test của bản eval**: chỉ giữ cặp của người dùng còn sống sau K-core **và** bài thuộc `T`. Người dùng không có valid/test vẫn ở lại train (D4). Còn lại: valid 140.650 cặp (669 người dùng), test 104.005 cặp (698 người dùng); 616 người dùng có cả train, valid và test.
4. **Cặp ngoài catalog** không bị mất lặng lẽ, ghi vào `stage3_eval_new_pairs.parquet` kèm cờ `artist_known`:
   - `artist_known = true` → **cold-item** (bài mới, nghệ sĩ đã biết): 206.349 cặp. Dùng cho giai đoạn 4 và phiên mô hình.
   - `artist_known = false` → nghệ sĩ lạ: 295.959 cặp, bị loại (D12). Cả hai nhóm chiếm 67,2% cặp valid/test của người dùng eval.
5. **Bản full** (D24): cùng K-core (≥ 20, ≥ 10) nhưng tính trên **toàn bộ cặp** (3 vòng). Kết quả: 2.165.206 cặp, 980 người dùng, 80.901 bài, 6.326 nghệ sĩ, mật độ 2,7%. Chỉ có một file (không chia tập).

## Việc cần người làm

Không có.
