# Nhật ký quyết định (DECISION LOG)

Nguồn sự thật cho việc xử lý dữ liệu và xây KG. Khi mâu thuẫn với kế hoạch ban đầu
(https://claude.ai/artifact/U9Hw5ZbNLDA7ZdYYk96v1d), **file này thắng**. Phiên sau: đọc file này trước khi viết code.
Số liệu lấy từ `reports/eda_report.json` và `reports/catalog_options.json` (sinh bởi `scripts/analyze_*.py`).

## A. Đã chốt (bởi chủ dự án, 2026-10-27)

| # | Quyết định | Lý do / hệ quả |
|---|---|---|
| D1 | **Dữ liệu kéo dài đến 19/06/2009**, không phải 05/05/2009. Bỏ 2 dòng bị gán nhầm năm 2010 và 2013. Mốc lọc: giữ `ts < 2009-06-20`. | Mốc cũ làm mất ~1,5 tháng cuối của tập test (~157 nghìn dòng). |
| D2 | **Mọi cặp (user, track) nghe lần đầu trong cửa sổ đều là positive, không có ngưỡng `play_count`** (cả train, valid, test). Không chạy so sánh ngưỡng 1 vs 2. | Ngưỡng ≥2 bị thiên lệch theo thời gian: tỉ lệ đạt ngưỡng tăng từ ~15% (nghe lần đầu <1 tuần trước mốc cắt) lên ~55% (>3 tháng trước). 47,7% cặp chỉ nghe 1 lần. Cột `rating` trong `.inter` chỉ để phân tích. |
| D3 | **Bỏ qua mọi lượt nghe lại** (bài toán là *khám phá*). Cặp chỉ thuộc đúng một tập theo `first_ts`. | 75,9% lượt nghe là nghe lại; bị bỏ có chủ đích. Phải nói rõ trong báo cáo. |
| D4 | **Chia theo mốc ngày chung**: t1 = phân vị 80%, t2 = phân vị 90% của `first_ts` (≈ 2008-10-06 và 2009-01-29). | Chỉ ~661/992 user có đủ train≥20, valid và test; chấp nhận. User không có valid/test vẫn nằm trong train. |
| D5 | **Đơn vị item = track.** | Thí nghiệm phụ cấp nghệ sĩ: không làm (trừ khi chủ dự án đổi ý). |
| D6 | **Crawl thêm cho track cold-item** (nghệ sĩ đã biết trong catalog) để chúng có cạnh KG. Phạm vi cụ thể: xem D12. | Cold-item chiếm ~25–28% cặp valid/test; nếu không crawl thì không có cạnh KG. |
| D7 | **Bỏ `co_listened`** (không có trong KG, xem D20). | Lớn nhất (~150–300 nghìn cạnh) và được rút từ chính tương tác. |
| D8 | **Bỏ `duration`** (không crawl, không dùng). | Chưa có quan hệ nào dùng. |
| D9 | ~~Có thí nghiệm dữ liệu thưa như bài báo LightKG (lấy mẫu 80/40/20/10% tương tác train).~~ **ĐÃ HỦY, xem D21.** | Mật độ tập này 2,9–4,8%, dày hơn bộ Last.FM của bài báo (~0,3%). |
| D10 | Tooling: `uv` + DuckDB cho xử lý dữ liệu; phiên bản dataset ghim bằng `data/raw/MANIFEST.json`. | `uv run python scripts/download_dataset.py --verify` để kiểm tra. |
| D11 | **K-core track: ≥ 10 user** (kết hợp user ≥ 20 track khác nhau trong train, ngưỡng nghe = 1). | Catalog ≈ 64,5 nghìn track, 4,9 nghìn nghệ sĩ, 1,65 triệu cặp train, ~616 user đánh giá; crawl catalog ≈ 4,1 giờ (tính lại theo 1 lời gọi mỗi track; số cũ 7,7 giờ tính dư 2 lời gọi mỗi track, xem THRESHOLD.md 7.1). Giữ nhiều phần đuôi dài hơn ngưỡng 20 (2,4 lần số track). K-core đơn điệu nên ngưỡng 15/20 là tập con để làm ablation kích thước catalog. Cần kiểm tra bộ nhớ lớp contrastive của LightKG với ~65 nghìn item ngay tuần đầu. |
| D12 | **Crawl cold-item** cho track của nghệ sĩ đã biết được **≥ 2 user eval** nghe lần đầu sau t1 (đổi từ 3 sang 2 ngày 2026-11-04, ≈ 36 nghìn track thay vì 14,6 nghìn; số "+1,6 giờ" cũ là ước tính dư, và từ D30 KG không dùng tag bài nên cold-item gần như không tốn thêm lời gọi API, xem THRESHOLD.md 7.4). Cặp thuộc nghệ sĩ không có trong catalog (~35–40%) bị loại và báo cáo con số. | Cách đánh giá cold-item với RecBole/LightKG chưa kiểm chứng: việc của phiên mô hình. |
| D13 | **`artist_type` bỏ hẳn.** | Chỉ 2 giá trị, không mang thông tin. |
| D14 | **Quy tắc chặn trên theo bậc áp dụng cho mọi nút thuộc tính** (tag, country, decade, scene...): nút có bậc quá cao thì bỏ. | Ngưỡng đã chốt ở D31: tag 10%, `similar_to` 2% (tham số riêng). |
| D15 | **Chuẩn hóa tên/ID: làm bản đầy đủ** (NFKC, bỏ ghi chú remaster, hợp nhất MBID...). Quy cách chi tiết: xem mục C1. | Bản trong script EDA chỉ gần đúng. |
| D16 | **Ngưỡng các quan hệ KG** (số tag/entity, count tối thiểu, `similar_to` match, `in_album`...) **chốt sau khi crawl**, dựa trên độ phủ và phân phối bậc. | Giá trị trong kế hoạch gốc (top-5 tag, count ≥ 10, match ≥ 0,2, album ≥ 2 track) chỉ là điểm khởi đầu, chưa thử. |
| D17 | Chủ dự án **tự đăng ký Last.fm API key**; MusicBrainz cần User-Agent riêng. | Key không đưa vào repo (dùng biến môi trường). |
| D18 | **Tag: tách quan hệ theo độ phổ biến** của nút tag (`track_tag_common` / `track_tag_specific`, `artist_tag_common` / `artist_tag_specific`), cộng quy tắc chặn trên D14 (tag quá phổ biến thì bỏ). Ranh giới đã chốt ở D31: ba lớp `artist_tag_specific` / `artist_tag_common` / `artist_tag_broad` (1% và 5%). | LightKG chỉ học một hệ số cho mỗi loại quan hệ nên cần tách để hạ trọng số tag phổ biến. |
| D19 | **Mục tiêu cuối là một hệ gợi ý KG phục vụ trang web, không phải bài nghiên cứu ablation.** Chốt **một** phiên bản KG để làm nhanh; ablation nhiều biến thể không còn là ưu tiên. Vẫn giữ so sánh tối thiểu LightKG vs LightGCN (cùng split) để biết KG có giúp thật không. | Nội dung phiên bản KG: xem B1. |
| D20 | **Phiên bản KG duy nhất**: `performed_by`, ~~`track_tag_common/specific`~~ (đã bỏ, xem D30), `artist_tag_specific/common/broad`, `similar_to` (5 loại quan hệ sau D30 và D31). **Bỏ**: `in_album`, `in_scene` (country × decade), `co_listened`, `artist_type`, `duration`. Không crawl MusicBrainz. | `similar_to`: top-k nhỏ, hai đầu trong catalog, chặn trên theo bậc. Crawl ≈ 89 nghìn lời gọi ≈ 5 giờ (4,9 nghìn nghệ sĩ × 2 + 64,5 nghìn track × 1 + 14,6 nghìn cold-item × 1). `in_album`/`in_scene` thêm sau được vì crawl có cache. |
| D21 | **Bỏ thí nghiệm dữ liệu thưa** (D9). | Mục tiêu là sản phẩm web (D19). |
| D22 | **Chuẩn hóa tên (C1)**: bỏ `feat. X`, `radio edit`, `single version` khỏi tên bài; bỏ "the " đầu tên nghệ sĩ; các mặc định khác của C1 giữ nguyên. | Gộp cùng một bài được ghi khác nhau. |
| D23 | **Web phục vụ cả hai nhóm**: (a) 992 user có sẵn, (b) người dùng mới hoàn toàn. | Nhóm (b) cần cơ chế "fold-in": người dùng chọn vài bài/nghệ sĩ yêu thích, hệ thống tạo vector đại diện từ item, không huấn luyện lại. Chưa thiết kế: việc của phiên mô hình/web (mục E). |
| D24 | **Mô hình cuối huấn luyện lại trên toàn bộ dữ liệu** (train + valid + test) sau khi chọn xong cấu hình. | Phải xuất thêm bộ file `full` (K-core tính lại trên toàn bộ cặp). Danh sách crawl phải phủ cả catalog của bản `full` (xem D25). |
| D25 | **Danh sách crawl = hợp của ba tập**: catalog train (K-core ≥10 trên train, 64.457 track) ∪ catalog full (K-core ≥10 trên toàn bộ cặp, 80.674 track, trong đó 16.217 track không thuộc catalog train) ∪ cold-item (14.636 track, nghệ sĩ đã biết, ≥3 user). Tổng **88.622 track, 6.273 nghệ sĩ ≈ 101 nghìn lời gọi ≈ 5,6 giờ**. | Sửa lại ước tính 89 nghìn lời gọi ở D20 (chưa tính catalog full). |
| D26 | **Web gợi ý được cả track cold-item** (track ngoài catalog huấn luyện nhưng nghệ sĩ đã biết, có cạnh KG nhờ crawl). | Phạm vi cold-item = D12 (≥3 user eval); với bản `full`, phạm vi cold-item tính lại theo cùng quy tắc. Cách tính điểm cold-item: mục E. |
| D27 | **Cấu trúc code**: mỗi bước một script đánh số trong `scripts/` (helper dùng chung ở `scripts/common/`; `src/rec_sys_kg/` dành cho logic train) (chuẩn hóa ID, chia tập, K-core, crawl, dựng KG, xuất file RecBole), cùng script chạy từng bước. | |
| D28 | **Hoãn quyết định**: danh sách baseline (chủ dự án chốt sau; mặc định tạm: LightGCN, Pop) và phần hiển thị web (tên, ảnh bìa, link nghe). | Giữ bảng tên hiển thị gồm tên chuẩn hóa + MBID trong catalog để sau dùng được. |
| D29 | **Chuẩn hóa tag** (mặc định, không bị phản đối): chữ thường, gộp biến thể ("hip hop"/"hip-hop"/"hiphop"), bỏ tag cá nhân ("seen live", "favorites", "my ...", "... stars"). Ngưỡng số lượng: D16. | |
| D30 | **Bỏ `track_tag_common` / `track_tag_specific` khỏi KG và không crawl lại tag bài** (chủ dự án, 2026-10-29). KG còn 4 quan hệ: `performed_by`, `artist_tag_common/specific`, `similar_to`. | Crawl lần đầu bị lỗi MBID (đã sửa trong `05_crawl_lastfm.py`) nên tag bài gần như rỗng (15/88.836 bài); thử lại bằng tên cho thấy Last.fm chỉ có tag cho ~1–2% bài, mà crawl lại mất ~11 giờ. Bài và cold-item nhận thông tin qua nghệ sĩ. Số liệu và các ngưỡng tag nghệ sĩ đề xuất: `stage_6.md`. |
| D31 | **Chốt ngưỡng KG** (2026-11-04; áp dụng cho D14/D16/D18/D20). Tag nghệ sĩ: `min-tag-count 10`, `max-degree-frac 0,10`, `top-tags 5` (tag bậc 1 luôn bị bỏ, hằng cố định); **ba lớp tag**: `artist_tag_specific` (tỉ lệ bậc < 1%), `artist_tag_common` (1% đến < 5%), `artist_tag_broad` (5% đến 10%, **quan hệ mới**, `--broad-degree-frac 0,05`). `similar_to`: `top-k 5` theo `match` (**mặc định tạm, chưa chốt bằng chứng cứ**, chờ thí nghiệm A5), không lọc điểm, không chặn bậc vào. KG có **5 quan hệ**. Giá trị mặc định nằm trong `scripts/common/config.py`. | Nguồn duy nhất cho số liệu và lý do: `docs/dataset/THRESHOLD.md` (đo hệ số tín hiệu trên train, thí nghiệm E3, chốt tuần tự từng tham số). Ba lớp tag có hệ số 3,61 / 2,18 / 1,75 và mỗi lớp ≥ 3,8 nghìn cạnh (4,5 / 6,6 / 3,8 nghìn); lớp `broad` là phán đoán, 0,005 / 0,03 ngang bộ chốt về số liệu. `similar_to` không có nút trung tâm (bậc vào lớn nhất 52 ≈ 1,05% số nghệ sĩ). Các núm để phiên mô hình thử, kèm luật quyết (ghi ở `docs/EXPERIMENTS.md`, A0–A7): số lớp tag 1/2/3 và ranh giới (mặc định vẫn 1%/5%); tag bậc cao giữ riêng/gộp/bỏ; `max-degree-frac` 0,10 vs 0,13 (giữ thêm `indie rock`); `similar-top-k` 3/5/10; `top-tags` 3/5/8. |
| D32 | **Rút gọn tham số KG** (2026-11-04, ngay sau D31). Bỏ lọc cạnh `similar_to` theo điểm `match` và chặn nút trung tâm của `similar_to`; quy tắc "bỏ tag chỉ gắn một nghệ sĩ" thành hằng cố định, không còn là tham số. Còn 6 tham số: `min-tag-count`, `max-degree-frac`, `top-tags`, `common-degree-frac`, `broad-degree-frac`, `similar-top-k`. | Hai bộ lọc `similar_to` không có tác dụng đo được: lọc điểm bỏ 3,9% cạnh mà hệ số tín hiệu không đổi, chặn nút trung tâm không chặn cạnh nào (bậc vào lớn nhất ~1%). Tag bậc 1 là ngõ cụt về cấu trúc nên không cần tinh chỉnh (`THRESHOLD.md` 4.5). Thêm tham số mà chọn bằng thước đo thay thế (hệ số tín hiệu) chỉ thêm chỗ để chọn nhầm theo nhiễu. `min-tag-count` còn đang xét bỏ (`docs/EXPERIMENTS.md` A7). |
| D33 | **Đánh giá cold-item bằng một bảng riêng** (chủ dự án, 2026-11-25; phương án B). Bảng 1/Bảng 2 giữ nguyên, chỉ bài warm như RecBole chấm. Bảng cold: mỗi user xếp hạng chỉ các bài cold (`cold_tracks.tsv`), positive từ `cold_eval_pairs.tsv`; LightKG so với ngẫu nhiên, độ phổ biến nghệ sĩ, "nghệ sĩ user hay nghe". LightGCN không áp dụng. | Không trộn bài cold vào danh sách chung vì sẽ đổi mọi con số, RecBole không làm sẵn, và LightGCN chỉ chấm ngẫu nhiên cho bài cold. Chi tiết: `EXPERIMENTS.md`, `EXPERIMENT_RESULTS.md` mục 5. |
| D34 | **Pop trong báo cáo = bản đếm đúng** của `experiments/pop_baselines.py` (chủ dự án, 2026-11-25); số RecBole `Pop` chỉ ghi chú. | RecBole 1.1.1 đếm thiếu khi một bài lặp trong cùng batch (`EXPERIMENT_RESULTS.md` mục 3). |
| D35 | **Số epoch của mô hình triển khai (D24)** = epoch tốt nhất của cấu hình chốt sau khi xác nhận 3 seed (chủ dự án, 2026-11-25); con số điền sau khi tune (base: ~3–4 epoch). | Train lại trên toàn bộ dữ liệu thì không còn valid để chọn checkpoint. |
| D36 | **Có thêm cold-item cho bản `full`** (chủ dự án, 2026-11-25). Quy tắc: bài **không thuộc `F`**, nghệ sĩ thuộc `F`, có **≥ 2 user của bản full nghe lần đầu sau `t1`**: 40.609 bài (cùng quy tắc và cùng cỡ với cold-item bản eval của D12, 36.222 bài). Chỉ thêm vào KG bản `full`; KG bản eval giữ nguyên từng byte. `--include-full-cold` giờ bật mặc định. KG bản full: 121.510 bài trong KG (80.901 trong `.link` + 40.609 cold), 171.742 bộ ba. | Mô hình triển khai (train trên `full`, D24) cần cạnh KG cho bài cold thì web mới chấm được bằng LightKG. Không tốn lời gọi API (nghệ sĩ đã crawl hết). Quy tắc cũ của script (≥ 2 user, mọi thời điểm) cho 214.496 bài, gấp 2,6 lần catalog `F`, nên bị loại vì làm KG phình và pha loãng nghệ sĩ bằng embedding chưa học. Đã xem thêm: ≥ 2 user sau `t2` 15.302 bài, ≥ 5 user mọi thời điểm 73.689 bài. |

## B. Chờ chủ dự án chốt (đã có đề xuất)

### B1. K-core user ≥ 20 và user đánh giá
Mặc định coi là đã đồng ý cùng D11 (gần như không ràng buộc: 886/992 user có ≥20 cặp train). User đánh giá = user có ≥1 positive trong catalog; không lọc thêm, báo cáo số user. User không có valid/test vẫn ở lại train.

## B2. Lựa chọn kỹ thuật tạm khi viết code (2026-10-28) — cần chủ dự án xác nhận
- ~~Ngưỡng KG (top-5 tag, count ≥ 10, bậc tối thiểu 2, bậc tối đa 10%, ranh giới common/specific 1%, similar top-5 match ≥ 0,2) chỉ là mặc định tạm.~~ **Đã chốt, xem D31.**
- Bản `full` chỉ xuất một file `.inter` (không chia tập). ~~Cold-item của bản `full` mặc định không crawl.~~ **Đã chốt có, xem D36.**
- Cặp valid/test trên bài cold-item tách ra `cold_eval_pairs.tsv`, không nằm trong `.valid/.test.inter`.
- Cột `rating` của `.inter` = tổng số lần nghe toàn thời gian (chỉ để phân tích, có chứa thông tin sau mốc chia).
- KG của cả hai bản gồm cả bài cold-item (có cạnh nhưng không có trong `.link`).
- Số liệu sau chuẩn hóa đầy đủ: catalog train 64.662 bài, full 80.901, cold 14.640; crawl 88.844 bài, 6.326 nghệ sĩ, 101.496 lời gọi (~5,6 giờ).

## C. Còn mở (bàn tiếp)

### C1. Quy cách chuẩn hóa tên/ID (D15, D22) — đã chốt, đây là bản đặc tả để code
- Chung: NFKC, casefold, gộp khoảng trắng, bỏ đuôi `.mp3/.wav/.flac...`.
- Track, **bỏ** ghi chú: `remaster(ed)`, `explicit`, `album version`, `mono/stereo`, `bonus track`, hậu tố `- remastered 2009`; `radio edit`, `single version`, `feat. X` (D22).
- Track, **giữ** vì là bản khác: `live`, `remix`, `acoustic`, `demo`, `instrumental`, `unplugged`.
- Số thứ tự đầu tên kiểu `01 - ` chỉ bỏ nếu đo thấy ảnh hưởng (tránh bỏ nhầm "1979", "99 problems").
- Artist: chuẩn hóa để gộp (bỏ dấu, `&`↔`and`) bỏ "the " ở đầu (D22); tên hiển thị lấy dạng phổ biến nhất.
- ID: ưu tiên MBID; dòng thiếu MBID gán theo tên chuẩn hóa vào MBID phổ biến nhất của tên đó (nếu chiếm ≥ 80%, ngược lại giữ riêng theo tên). Một bài có nhiều MBID (nhiều bản phát hành) gộp về MBID phổ biến nhất.
- Bỏ rác: unknown/various artists, `track 01`, `untitled`, tên chứa URL, tên rỗng.
- Xuất bảng ánh xạ `raw → id` để truy vết; báo cáo tỉ lệ gộp; duyệt tay 50 nhóm gộp lớn nhất và 200 nhóm ngẫu nhiên.

## E. Việc để dành cho phiên mô hình / web (chưa thiết kế, đừng tự quyết)
- Cách tính điểm gợi ý cho **cold-item** với LightKG: item có trong `.link` nhưng không có trong `.train.inter` được RecBole xử lý thế nào (có bị lọc không), và embedding gốc chưa được huấn luyện của nó đóng góp gì ngoài thông tin từ KG.
- **Fold-in cho người dùng mới**: tạo vector người dùng từ danh sách bài/nghệ sĩ yêu thích (vd. trung bình embedding item), cách chọn danh sách gợi ý ban đầu (bài phổ biến và đa dạng), kiểm tra chất lượng so với user có sẵn.
- Bộ nhớ và thời gian lớp contrastive của LightKG với ~65–80 nghìn item (bài báo chỉ thử ≤ 9 nghìn).
- Giấy phép: dataset chỉ cho **mục đích phi thương mại** (README của dataset); đọc điều khoản API Last.fm về lưu trữ/hiển thị dữ liệu trước khi công khai web.

## D. Số liệu tham chiếu từ EDA (dữ liệu thật)
- 19.150.868 dòng, 992 user, 02/2005 → 19/06/2009. MBID phủ 96,9% (nghệ sĩ) và 88,7% (bài hát) theo dòng.
- 4,61 triệu cặp (user, track); 47,7% có `play_count = 1`; scrobble trùng <30 giây: 14 nghìn (0,07%).
- Chia theo D4: train 3,69 triệu cặp / valid 461 nghìn / test 461 nghìn (trước K-core).
- Mật độ sau K-core: 2,9% (≥10 user) – 4,8% (≥20 user).
