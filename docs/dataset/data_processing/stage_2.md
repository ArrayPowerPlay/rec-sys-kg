# Giai đoạn 2 - Gộp lượt nghe thành cặp (người dùng, bài hát)

- Script: `scripts/02_build_pairs.py`
- Đầu vào: `data/interim/stage1_scrobbles.parquet`
- Thời gian chạy: vài giây. Quyết định liên quan: D2, D3.

## File đầu ra

| File | Nội dung | Dùng để làm gì |
|---|---|---|
| `data/interim/stage2_pairs.parquet` | Mỗi cặp (người dùng, bài) một dòng (cột giải thích ở mục "Các bước") | Đầu vào của giai đoạn 3, để chia train/valid/test và lọc K-core |
| `reports/stage2_pairs.json` | Số liệu tổng hợp: số cặp, người dùng, bài, tỉ lệ lượt nghe lại bị bỏ | Kiểm tra nhanh kết quả của bước này |

## Mục đích

Bài toán là **khám phá** (gợi ý bài người dùng chưa từng nghe), nên chỉ cần biết *người dùng đã nghe bài X lần đầu lúc nào*. Mọi lượt nghe lại bị bỏ qua có chủ đích (D3).

## Các bước

Với mỗi cặp (`user_id`, `track_id`) tạo đúng một dòng:

| Cột | Ý nghĩa |
|---|---|
| `user_id`, `track_id`, `artist_id` | Khóa và nghệ sĩ chính của bài |
| `first_ts` | Thời điểm nghe lần đầu (giây Unix). **Đây là thời gian duy nhất dùng để chia tập** |
| `last_ts` | Lần nghe cuối (chỉ để phân tích) |
| `plays` | Tổng số lần nghe (chỉ để phân tích) |

Không đặt ngưỡng `plays` (D2): **mọi cặp đã nghe ít nhất một lần đều là positive**. Lý do: ngưỡng `plays ≥ 2` bị lệch theo thời gian (cặp nghe lần đầu sát mốc cắt chưa kịp được nghe lại), và 47,6% cặp chỉ nghe một lần.

## Kết quả

| | |
|---|---|
| Cặp (người dùng, bài) | 4.600.138 |
| Người dùng / bài / nghệ sĩ | 992 / 1.478.281 / 173.200 |
| Lượt nghe nằm trong phần nghe lại (bị bỏ) | 75,9% |
| Cặp chỉ nghe một lần | 47,6% |
| Ngày đầu / cuối | 14/02/2005 / 19/06/2009 |
