# Hướng dẫn toàn bộ repo `rec-sys-kg`

Tài liệu này giải thích repo đang làm gì, vai trò các thư mục/file chính, luồng dữ liệu, luồng train/evaluate và cách tìm trạng thái hiện tại. Dùng từ thư mục gốc repo.

> **Quy tắc đọc trạng thái:** các README ở root và `src/rec_sys_kg/lightkg/README.md` có vài đoạn được viết trước khi các run GPU hoàn tất. Trạng thái thí nghiệm đã tổng hợp nằm ở [`EXPERIMENT_RESULTS.md`](results/EXPERIMENT_RESULTS.md), nhật ký chi tiết ở [`EXPERIMENT_LOG.md`](results/EXPERIMENT_LOG.md), và danh sách việc mới nhất ở [`TASKS.md`](planning/TASKS.md). Các quyết định dữ liệu/KG nằm ở [`DECISION_LOG.md`](planning/DECISION_LOG.md). Nếu một mô tả cũ mâu thuẫn với kết quả mới, ưu tiên các tài liệu này theo thứ tự vừa nêu.

## 1. Mục tiêu và phạm vi

Repo xây dựng bộ dữ liệu Last.fm-1K và thử nghiệm mô hình gợi ý nhạc có Knowledge Graph (KG), trọng tâm là LightKG. Các mục tiêu đánh giá là:

1. Dự đoán bài mà người dùng sẽ nghe lần đầu trong giai đoạn tiếp theo.
2. So sánh LightKG với LightGCN (mô hình collaborative filtering không dùng KG) và Pop (baseline phổ biến).
3. Đánh giá riêng bài cold-item: bài không có trong catalog train nhưng nghệ sĩ của bài đã biết.
4. Xuất mô hình triển khai bằng cách train lại trên dữ liệu full sau khi chọn cấu hình bằng tập validation.

Repo **chưa phải ứng dụng/backend hoàn chỉnh**. Nó gồm pipeline tạo dữ liệu, mã train/evaluate, cấu hình và tài liệu nghiên cứu. Không có API phục vụ gợi ý hoặc giao diện web trong các file ứng dụng hiện tại.

## 2. Bức tranh tổng thể

```text
Last.fm-1K raw TSV
       │
       ├─ scripts/download_dataset.py
       ▼
scripts/01 … 03  →  scrobbles sạch, cặp user-track, split theo thời gian + K-core
       │
       ├─ scripts/04 … 06  →  chọn đối tượng crawl, Last.fm API/cache, xây KG
       ▼
scripts/07_export_recbole.py
       ├─ data/processed/lastfm1k/       (train/valid/test; dùng chọn mô hình)
       └─ data/processed/lastfm1k_full/  (toàn bộ; dùng train mô hình cuối)
                  │
                  ├─ src/rec_sys_kg/lightkg/train.py
                  ├─ src/rec_sys_kg/lightkg/eval_cold.py
                  └─ runs/ + reports/ + experiments/results/
```

Các file `data/`, `runs/`, log train và cache crawl thường bị Git bỏ qua vì lớn, nhạy cảm hoặc có thể tái tạo. Vì thế, một clone sạch có thể có toàn bộ code nhưng **không có data/checkpoint để chạy train hoặc đánh giá checkpoint ngay**.

## 3. Cấu trúc repo và từng file

### 3.1 Root

| File | Vai trò |
|---|---|
| `README.md` | Hướng dẫn khởi đầu ngắn, cài môi trường data, chạy pipeline 0–7. Có một số mục “việc còn lại” cũ; xem lưu ý đầu tài liệu này và `docs/planning/TASKS.md`. |
| `CLAUDE.md` | Hướng dẫn cho công cụ lập trình Claude: quyết định cần đọc, lệnh phổ biến, quy ước dữ liệu/KG. Tài liệu có phần mô tả kiến trúc/kế hoạch cũ; các kết quả train sau này nằm ở docs thí nghiệm. |
| `.gitignore` | Bỏ qua môi trường ảo, dữ liệu raw/interim/processed/crawl, `runs/`, log và thư mục mã tham khảo LightKG. Do đó dữ liệu/checkpoint local không tự được commit. |
| `.gitmodules` | Khai báo nguồn mã gốc LightKG tại `docs/references/LightKG`. Thư mục tham khảo bị ignore; nếu cần lấy lại thì cần khởi tạo/cập nhật submodule theo cấu hình Git. |
| `.python-version` | Chọn Python 3.11 cho môi trường pipeline dữ liệu ở root. |
| `pyproject.toml`, `uv.lock` | Khai báo/khóa dependency của pipeline dữ liệu và package root, dùng `uv sync`. Đây **không** phải môi trường train LightKG. |

### 3.2 Cấu hình mô hình: `configs/`

| File | Vai trò |
|---|---|
| `configs/common/lastfm1k.yaml` | Cấu hình RecBole dùng chung: dataset/path, benchmark split đã tạo sẵn, batch, negative sampling, optimizer, early stopping, metric đánh giá. |
| `configs/lightkg/lastfm1k.yaml` | Tham số riêng của LightKG như số chiều embedding, số layer, hệ số các loss tương phản, dropout và `weight_decay`. |
| `configs/lightgcn/lastfm1k.yaml` | Tham số riêng cho baseline LightGCN. Lưu ý điều chuẩn khác LightKG vì cấu hình `weight_decay` dùng chung khiến LightGCN không học được trong lần thử ban đầu. |
| `configs/pop/lastfm1k.yaml` | Cấu hình Pop; tắt negative sampling vì Pop cần đếm các dòng tương tác thật, không đếm item âm được lấy mẫu. |

Khi đọc kết quả cần xem đồng thời common config và config của mô hình. Lệnh `--set KEY=VALUE` ghi đè cấu hình cho một run; tham số, seed, checkpoint và command thật được ghi trong `result.json` của run trên máy lưu artifacts.

### 3.3 Pipeline: `scripts/`

Các giai đoạn dùng DuckDB để xử lý theo từng bước, ghi Parquet vào `data/interim/` và thống kê JSON/CSV vào `reports/`.

| File | Chức năng và đầu ra chính |
|---|---|
| `scripts/download_dataset.py` | Tải archive Last.fm-1K, giải nén an toàn, lưu manifest gồm URL/hash/thông tin file và có chế độ xác minh dữ liệu đã tải. |
| `scripts/01_clean_ids.py` | Đọc scrobble thô; lọc timestamp ngoài khoảng hợp lệ và tên rác; chuẩn hóa tên; hợp nhất ID dựa MBID/tên; ghi scrobble, track, artist, map và báo cáo nhóm tên cần xem. |
| `scripts/02_build_pairs.py` | Gộp lượt nghe lặp thành một dòng `(user, track)`, dùng lần nghe đầu làm thời điểm phát hiện; giữ số lượt nghe để phân tích chứ không biến thành rating mục tiêu. |
| `scripts/03_split_kcore.py` | Chia toàn cục theo thời điểm first-listen (train/valid/test), áp K-core lặp. Tạo catalog eval chỉ dựa trên train và variant full dựa trên toàn kỳ. Cặp ngoài catalog được tách để xác định cold-item/cold-artist. |
| `scripts/04_crawl_list.py` | Tạo danh sách track/artist cần crawl: catalog eval, catalog full, cold-item eval và cold-item cho mô hình full. Ghi ưu tiên và ước lượng số API call. |
| `scripts/05_crawl_lastfm.py` | Gọi Last.fm cho tag nghệ sĩ và nghệ sĩ tương tự; có giới hạn tốc độ, retry/cache SQLite để chạy tiếp sau khi ngắt. API key lấy từ môi trường, không lưu trong repo. |
| `scripts/06_build_kg.py` | Đọc cache crawl và ngưỡng đã chốt; chuẩn hóa/chọn tag, dựng hai KG (eval/full), `.link`, `entities.tsv`, `cold_tracks.tsv` và báo cáo bậc tag/triple. |
| `scripts/07_export_recbole.py` | Xuất `.inter` chuẩn RecBole cho eval/full, ghi `cold_eval_pairs.tsv`, kiểm tra split thời gian, trùng cặp, K-core, liên kết item-entity, triple trùng và các ràng buộc dữ liệu. Kết thúc đúng phải báo mọi consistency checks đã qua. |
| `scripts/common/config.py` | Đường dẫn cố định và hằng số pipeline: thời gian, quantile split, K-core, cold threshold, tên variant, ngưỡng KG. Đây là nơi xem giá trị mặc định mà code đang áp dụng. |
| `scripts/common/text_norm.py` | Hàm chuẩn hóa nghệ sĩ/track/tag và loại tên rác; dùng trong bước 1 và dựng KG. |
| `scripts/common/utils.py` | Kết nối DuckDB có giới hạn RAM/temp, log tiến độ, lấy dòng kết quả và ghi report JSON. |
| `scripts/common/__init__.py` | Đánh dấu `common` là package Python để các script import helper dùng chung. |
| `scripts/analyze_dataset.py` | Phân tích khám phá bộ dữ liệu: phân bố thời gian, user/track/artist, cặp lặp, K-core và các thống kê hỗ trợ quyết định split. Ghi `reports/eda_report.json`/DB trung gian. |
| `scripts/analyze_catalog_options.py` | So sánh phương án K-core/catalog và chi phí crawl tương ứng; ghi `reports/catalog_options.json`. |

Chi tiết schema và quy tắc từng stage xem `docs/dataset/data_processing/stage_1.md` đến `stage_7.md`.

### 3.4 Mô hình và đánh giá: `src/rec_sys_kg/`

| File | Vai trò |
|---|---|
| `src/rec_sys_kg/__init__.py` | Entry point package root; chưa phải backend recommender (lệnh package hiện chỉ là khung). |
| `src/rec_sys_kg/lightkg/__init__.py` | Khai báo package LightKG. |
| `src/rec_sys_kg/lightkg/train.py` | Runner trung tâm: parse CLI, ghép YAML/override, nạp RecBole dataset, chọn LightKG/LightGCN/Pop và implementation, train/early-stop theo valid, lưu checkpoint/result JSON, test tùy chọn, benchmark/check-data/check-train-step, và `--full-data` cho train cuối cố định N epoch. |
| `src/rec_sys_kg/lightkg/on_demand.py` | Lớp LightKG chính dùng chung: tạo collaborative KG, degree normalization, truyền embedding, BPR + contrastive loss, tính các khối similarity từ sparse adjacency bằng SciPy theo nhu cầu. Đây là đường CPU/on-demand. |
| `src/rec_sys_kg/lightkg/full_matrix.py` | Biến thể dựng đầy đủ ma trận sparse similarity từ `A @ A` khi khởi tạo. Dùng làm bản đối chiếu hoặc dataset nhỏ; memory có thể bùng lớn trên dữ liệu thật. |
| `src/rec_sys_kg/lightkg/dense_block.py` | Hàm không phụ thuộc RecBole để chuyển adjacency 0/1 sang dense float16 trên GPU và tính từng similarity block bằng GEMM float32. |
| `src/rec_sys_kg/lightkg/on_demand_gpu.py` | Kế thừa LightKG on-demand nhưng thay tính block SciPy bằng dense adjacency trên GPU. Đây là implementation dùng cho run server A100. |
| `src/rec_sys_kg/lightkg/eval_cold.py` | Đánh giá cold riêng: chỉ xếp hạng cold candidates, so LightKG với random/artist popularity/user-artist affinity; có warm check đối chiếu metric RecBole. Cần checkpoint mới chấm LightKG; baseline thì không cần checkpoint. |
| `src/rec_sys_kg/lightkg/eval_cold_user.py` | User-disjoint cold-start baseline (protocol P1, lịch sử): giữ riêng 20% user khỏi fold train, đo Pop cho K=0 và artist affinity với K-shot profile; chỉ dùng numpy/pandas, không cần GPU/checkpoint. Kết quả và hạn chế ở `docs/cold_start/COLD_USER_BASELINE_LEGACY.md`; nguồn hiện hành là `eval_cold_user_lightkg.py` (protocol P2), xem `COLD_USER_GUIDE.md` mục 10. |
| `src/rec_sys_kg/lightkg/eval_cold_hybrid.py` | Hybrid **cold-only**: trộn affinity user-artist, mở rộng qua `similar_to`, độ phổ biến nghệ sĩ và LightKG; quét `alpha/beta/gamma` trên valid, rồi nhận một bộ tham số cho test. Khác `eval_joint.py`: file này chỉ xếp hạng trong danh sách cold, không đo cold boost so với bài warm. |
| `src/rec_sys_kg/lightkg/eval_joint.py` | Đánh giá hướng hybrid cold-item trong cùng danh sách ứng viên warm+cold. Quét trọng số LightKG, sở thích nghệ sĩ và cold boost trên valid; test mode yêu cầu truyền đúng một bộ ba trọng số đã chọn. Báo cáo chất lượng tổng thể, recall warm/cold và tỷ lệ cold xuất hiện trong top-K. Cần checkpoint LightKG eval. |
| `scripts/prepare_cold_item_fold.py` | Tạo fold item-fold (D37): bỏ cạnh `performed_by` của 36.222 bài cold khỏi `.kg` trước khi train, để đo đúng tình huống "bài hoàn toàn mới ra sau khi deploy". Xem `docs/cold_start/COLD_ITEM_GUIDE.md` mục 4. |
| `src/rec_sys_kg/lightkg/eval_cold_item_foldin.py` | Chấm checkpoint train trên item-fold: vá embedding thô theo token vào model dựng trên `lastfm1k` gốc rồi suy luận một lần (`--checkpoint`); hoặc đối chứng LightGCN bằng cách thêm hàng ngẫu nhiên (`--lightgcn-checkpoint`). Kết quả: `docs/results/EXPERIMENT_RESULTS.md` mục 3b. |
| `scripts/prepare_cold_user_fold.py` | Tạo fold cold-user: giữ hẳn một nhóm user khỏi train/valid/test để train checkpoint riêng, phục vụ `eval_cold_user_lightkg.py`. Xem `docs/cold_start/COLD_USER_GUIDE.md` mục 10. |
| `src/rec_sys_kg/lightkg/eval_cold_user_lightkg.py` | BPR fold-in cho user mới (protocol P2): tối ưu riêng vector user mới trên K track hồ sơ, giữ cố định embedding đã train (LightKG hoặc LightGCN, dùng `model_embeddings` dispatcher trong `eval_cold.py`). Kết quả: `docs/results/EXPERIMENT_RESULTS.md` mục 4. |
| `src/rec_sys_kg/lightkg/README.md` | Tài liệu ngắn riêng cho runner. Một số mô tả tiến độ/các phiên bản cần đọc cùng `docs/ops/TRAINING.md` và `docs/planning/TASKS.md`, vì có nội dung cũ. |

**Cách hiểu phép tính similarity:** adjacency `A` ở phần user/item được dùng để tính số đường đi dài hai `A²[i,j]` và cạnh trực tiếp `A[i,j]`. Loss cần block theo batch, do đó GPU/on-demand có thể tránh giữ ma trận đầy đủ `A²` toàn cục. Model vẫn dùng lan truyền trên collaborative KG để tạo embedding; phép similarity này phục vụ loss tương phản.

### 3.5 Thí nghiệm nghiên cứu: `experiments/`

Các script này phân tích chất lượng dữ liệu/KG hoặc tính baseline; không phải pipeline train chính.

| File | Vai trò |
|---|---|
| `experiments/EXPERIMENTS.md` | Kế hoạch/thuyết minh các thử nghiệm ngưỡng KG. Phân biệt với `docs/results/EXPERIMENTS.md`, tài liệu quy ước so sánh mô hình/ablation. |
| `experiments/threshold_sweep.py` | Quét ngưỡng tag (min count, top-N, degree cap, lớp tag) và `similar_top_k`; đo độ phủ/cấu trúc/độ nhiễu KG để hỗ trợ chọn threshold. |
| `experiments/top_tags_signal.py` | Đo tín hiệu các top tag theo tương tác/độ phổ biến để xem tag nào có khả năng hữu ích. |
| `experiments/top_tags_coverage_check.py` | Kiểm tra độ phủ top tags theo track/artist và tác động của chọn top-N. |
| `experiments/tag_count_signal.py` | Đo tương quan/phân biệt tag ở các mức count và nhóm tương tác để hỗ trợ ngưỡng tag. |
| `experiments/inspect_tag_classes.py` | Sinh dữ liệu kiểm tra tag nào rơi vào lớp specific/common/broad và xem ví dụ các lớp. |
| `experiments/pop_baselines.py` | Baseline popularity tự tính chính xác từ train: Pop toàn train và các định nghĩa “gần đây”; xếp full-ranking, loại history và tính Recall/NDCG/MRR. Đây là Pop chính thức trong bảng kết quả, RecBole Pop chỉ dùng đối chiếu do lỗi đếm batch đã ghi trong log. |
| `experiments/results/*.json` | Đầu ra đã lưu của script phân tích tương ứng: sweep thresholds, tag signal/coverage, phân loại tag và Pop. Các file này là kết quả nghiên cứu, không phải cấu hình đầu vào. |

Các JSON hiện có gồm `top_tags_signal.json`, `tag_count_signal.json`, `inspect_tag_classes.json`, `pop_baselines.json`, và `threshold_sweep_{top,simk,count,classes,cap}.json`; tên cho biết phép phân tích sinh ra chúng.

### 3.6 Tài liệu: `docs/`

#### Tài liệu điều phối và kết quả

| File | Đọc khi… |
|---|---|
| `docs/REPO_GUIDE.md` | Cần bản đồ repo và luồng công việc; tài liệu hiện tại. |
| `docs/planning/DECISION_LOG.md` | Cần biết quyết định đã chốt (D-numbers), lý do và các mục còn mở; không tự đổi quyết định đã thống nhất. |
| `docs/dataset/THRESHOLD.md` | Cần lý do/ngưỡng xử lý dữ liệu và KG, bằng chứng quét ngưỡng. |
| `docs/results/EXPERIMENTS.md` | Cần quy ước so sánh baseline, tuning, ablation, valid/test và cách báo cáo. |
| `docs/ops/TRAINING.md` | Cần hướng dẫn môi trường train, lệnh, cấu hình và vận hành GPU server. Một số phần trạng thái ở đầu file cũ hơn kết quả mới. |
| `docs/results/EXPERIMENT_RESULTS.md` | Cần bảng kết quả cô đọng để trích vào báo cáo: valid, test, cold và kết luận. Đây là nguồn số liệu tổng hợp. |
| `docs/results/EXPERIMENT_LOG.md` | Cần nhật ký dài: từng run, đường loss, lỗi, phép kiểm tra và giới hạn diễn giải. |
| `docs/cold_start/COLD_ITEM_GUIDE.md` | Cần toàn bộ chi tiết cold-item: hai tình huống (cạnh có lúc train D12/D26 vs. thêm sau deploy D37), script đánh giá, kết quả, phát hiện seed lỗi, khuyến nghị. |
| `docs/cold_start/COLD_USER_GUIDE.md` | Cần toàn bộ chi tiết cold-user: vì sao khó, ba tình huống người dùng mới, protocol baseline và LightKG fold-in, runbook GPU, kết quả, chính sách xử lý đề xuất. |
| `docs/cold_start/COLD_USER_BASELINE_LEGACY.md` | Chỉ cần tham khảo lịch sử: baseline-chỉ đầu tiên của cold-user (protocol P1), đã bị thay bằng LightKG fold-in (P2) ở `COLD_USER_GUIDE.md` mục 10. |
| `docs/planning/TASKS.md` | Cần biết việc nào xong/còn lại; mục “Đối chiếu trạng thái mới nhất” ở đầu file được thêm để khắc phục checklist cũ phía dưới. |
| `docs/ops/SERVER_SETUP.md` | Cần clone/pull trên Linux GPU server, setup SSH/deploy key, data, environment và W&B. Không đặt private key/API key trong Git hoặc chat. |

#### Tài liệu dữ liệu/KG

| File | Vai trò |
|---|---|
| `docs/dataset/DATASET.md` | Đặc điểm nguồn Last.fm-1K, trường dữ liệu, chất lượng và định nghĩa bài toán. |
| `docs/dataset/data_processing/stage_1.md` | Chuẩn hóa tên, lọc hàng và ánh xạ ID. |
| `docs/dataset/data_processing/stage_2.md` | Gộp scrobble thành cặp user-track và first-listen. |
| `docs/dataset/data_processing/stage_3.md` | Mốc thời gian, split, K-core và tách cặp ngoài catalog. |
| `docs/dataset/data_processing/stage_4.md` | Hợp catalog eval/full và chọn track/artist/cold-item cần crawl. |
| `docs/dataset/data_processing/stage_5.md` | Cache/API Last.fm, khả năng chạy tiếp và dữ liệu crawl. |
| `docs/dataset/data_processing/stage_6.md` | Quy tắc tạo KG, relation, tag classes, `.link` và cold tracks. |
| `docs/dataset/data_processing/stage_7.md` | Schema export RecBole và các kiểm tra consistency. |
| `docs/kg/KG.md` | Giải thích thực thể/quan hệ và cách đọc KG. |
| `docs/kg/KG.svg` | Sơ đồ minh họa KG. |

#### Mã tham khảo

`.gitmodules` trỏ tới mã bài báo gốc trong `docs/references/LightKG`; `docs/references/LightKG.pdf` là PDF tham khảo nếu có trong checkout local. Thư mục mã tham khảo bị ignore khỏi nội dung Git thông thường; nó không phải package mà pipeline dữ liệu import trực tiếp. Mã dự án đang chạy nằm trong `src/rec_sys_kg/lightkg/`.

### 3.7 Kết quả tổng hợp: `reports/`

Các file này là artifact được sinh bởi script, hữu ích để xác nhận trạng thái data pipeline; nếu chạy lại pipeline thì một số sẽ được ghi đè.

| File | Nội dung |
|---|---|
| `reports/eda_report.json` | Thống kê khám phá dữ liệu. |
| `reports/catalog_options.json` | So sánh phương án catalog/K-core và chi phí crawl. |
| `reports/stage1_clean.json` | Số dòng giữ/bỏ, track/artist sau chuẩn hóa, merge statistics. |
| `reports/stage1_merge_review.csv` | Các nhóm track có nhiều tên thô để kiểm tra thủ công. |
| `reports/stage2_pairs.json` | Số cặp sau gộp scrobble. |
| `reports/stage3_split.json` | Số liệu train/valid/test, mốc t1/t2, K-core và full variant. |
| `reports/stage4_crawl_list.json` | Cỡ danh sách crawl và ước lượng API calls. |
| `reports/stage6_kg.json` | Triple/entity/relation counts và options build KG. |
| `reports/stage6_tag_degrees_lastfm1k.csv`, `reports/stage6_tag_degrees_lastfm1k_full.csv` | Bậc tag và quyết định giữ/bỏ theo từng KG. |
| `reports/stage7_export.json` | Số dòng/file và kết quả kiểm tra consistency cuối. `problems: []` nghĩa là các kiểm tra đã qua. |

Các report trên là kết quả hiện có trong checkout này, không phải đầu vào cho train. Muốn tái tạo chúng thì chạy script phân tích hoặc stage tương ứng sau khi dữ liệu đầu vào có mặt.

### 3.8 Môi trường và vận hành server

| File | Vai trò |
|---|---|
| `envs/lightkg/pyproject.toml`, `envs/lightkg/uv.lock` | Environment riêng cho LightKG: Python 3.9–3.11, PyTorch 2.0/CUDA 11.8, RecBole 1.1.1 và torch sparse/scatter. Tách khỏi root vì dependency version khác nhau. |
| `scripts/server/launch_run.sh` | Wrapper Linux để xác nhận GPU còn đủ VRAM, đặt `CUDA_VISIBLE_DEVICES`, run-name, log, W&B và chạy một lệnh train. |
| `scripts/server/run_queue.py` | Bộ lập lịch batch cũ được viết cho ablation 12 run và full model; đó là một kế hoạch lịch sử, không khởi chạy tự động nếu không chạy script này. Kiểm tra cấu hình/job list trước khi dùng lại. |
| `scripts/server/summarize_runs.py` | Đọc các `result.json` trong thư mục runs và in tóm tắt. |
| `scripts/server/results_tables.py` | Tổng hợp run/checkpoint JSON thành các bảng valid/test/cold; dùng để tạo/cập nhật bảng trong `docs/results/EXPERIMENT_RESULTS.md`. |
| `scripts/server/git_ssh_setup.sh` | Kiểm tra/cấu hình lệnh SSH GitHub trên GPU server theo `docs/ops/SERVER_SETUP.md`. |

## 4. Hai bộ dữ liệu đầu ra

### Eval: `data/processed/lastfm1k/`

Dùng cho lựa chọn mô hình và báo cáo đánh giá. Có `lastfm1k.train.inter`, `.valid.inter`, `.test.inter`, `.kg`, `.link`, `entities.tsv`, `cold_tracks.tsv`, `cold_eval_pairs.tsv`. Chia theo thời gian; valid/test warm item nằm trong catalog train. Cặp cold-item đánh giá riêng, không trộn vào file `.valid/.test.inter` của RecBole.

Theo report hiện có: train 1.655.786 cặp, valid 140.650, test 104.005; catalog train 64.662 item; KG có 140.142 triples. Cold table dùng 36.222 bài ứng viên và 114.659 positive valid/test.

### Full: `data/processed/lastfm1k_full/`

Dùng cho mô hình cuối sau khi quyết cấu hình/epoch bằng eval. Có một file `lastfm1k_full.inter` chứa train+valid+test của variant full cùng `.kg`/`.link` và cold tracks full. Không được dùng full để báo cáo test vì mô hình đã nhìn các tương tác của test.

ID token dạng `t_...`/`a_...`; RecBole quản lý ID nội bộ theo thứ tự dataset. Do ID nội bộ eval và full có thể khác nhau, khi phục vụ mô hình full phải giữ đúng `id_mappings.json` đã lưu cạnh checkpoint.

## 5. Cách chạy và thứ tự dùng

### A. Tạo hoặc xác minh raw data

Từ root, dùng Python 3.11 và `uv`:

```bash
uv sync
uv run python scripts/download_dataset.py
```

File raw và manifest nằm trong `data/raw/`. Script hỗ trợ kiểm tra hash; xem `python scripts/download_dataset.py --help` để biết các tùy chọn như verify/repin.

### B. Chạy bảy stage tạo dataset

Chạy theo đúng thứ tự, không bỏ bước:

```bash
uv run python scripts/01_clean_ids.py
uv run python scripts/02_build_pairs.py
uv run python scripts/03_split_kcore.py
uv run python scripts/04_crawl_list.py
uv run python scripts/05_crawl_lastfm.py
uv run python scripts/06_build_kg.py
uv run python scripts/07_export_recbole.py
```

Stage 5 cần `LASTFM_API_KEY`; SQLite cache cho phép chạy tiếp nếu bị ngắt. Stage 6–7 dựa vào các threshold/decision đã ghi trong docs. Sau cùng kiểm tra `reports/stage7_export.json`, đặc biệt `problems` rỗng. Máy khác cần làm lại vì `data/` không được đẩy lên Git.

### C. Train/evaluate

Train cần environment riêng `envs/lightkg` và dữ liệu eval. Lệnh dưới đây dùng **Bash trên Linux/WSL/GPU server**, không phải cú pháp PowerShell. Hướng dẫn chi tiết theo server ở `docs/ops/TRAINING.md`; mẫu tổng quát:

```bash
cd envs/lightkg && uv sync --frozen
cd ../..
export PYTHONPATH="$PWD/src"
export CUDA_VISIBLE_DEVICES=0
python -m rec_sys_kg.lightkg.train --implementation gpu --seed 2020 --run-name my_run
```

Không bật `--evaluate-test` khi chọn siêu tham số. Chọn theo NDCG@10 validation; chỉ chấm test sau khi quyết cấu hình. `--max-epochs` đặt trần, early stopping chạy theo cấu hình YAML. `--set KEY=VALUE` dùng để override tham số.

Kiểm tra runner có đọc data được (`--check-data`), benchmark GPU (`--benchmark-batches N`) hoặc kiểm một bước (`--check-train-step`) theo hướng dẫn TRAINING trước khi chạy lâu. Với LightKG, không dùng implementation `full` trên dataset thật nếu không biết chắc có đủ RAM.

Cold baseline không cần checkpoint; cold LightKG cần checkpoint đã train trên eval cùng data. Có hai mục tiêu đánh giá khác nhau: `eval_cold_hybrid.py` so các cách xếp hạng **trong tập cold**, còn `eval_joint.py` đo việc trộn warm và cold, phù hợp để nghiên cứu boost cold khi inference. Cả hai dùng valid để chọn và test để báo cáo sau khi đã chốt:

```bash
python -m rec_sys_kg.lightkg.eval_cold --checkpoint PATH_TO_CHECKPOINT --splits valid
python -m rec_sys_kg.lightkg.eval_cold_hybrid --checkpoint PATH_TO_CHECKPOINT_2020 PATH_TO_CHECKPOINT_2021 PATH_TO_CHECKPOINT_2022
python -m rec_sys_kg.lightkg.eval_joint --checkpoint PATH_TO_CHECKPOINT --mode screen
```

`eval_joint --mode screen` mặc định chỉ chạy valid và quét grid của ba trọng số: LightKG, user-artist affinity và cold boost. Có cả mốc heuristic artist-only (`model_weight=0`) và LightKG-only (`model_weight=1`, hai trọng số kia bằng 0). Chọn một bộ trọng số theo valid, cân nhắc cả chất lượng ranking và tỷ lệ cold được đề xuất; sau đó chạy test một lần bằng `--mode test --model-weight M --artist-weight A --cold-boost B`. Cần checkpoint eval, không dùng checkpoint full vì ID mapping khác. Script là công cụ thí nghiệm, chưa phải chính sách serving đã được chốt.

### D. Train mô hình full

Chỉ làm sau khi đã chọn model/config/epoch bằng eval. `--full-data --max-epochs N` dùng đúng N epoch, không valid/test và không early stopping. Kết quả/checkpoint cùng `id_mappings.json` cần được lưu cùng nhau ngoài Git.

## 6. Cách đọc kết quả và những điều không nên làm

- `docs/results/EXPERIMENT_RESULTS.md` là bảng tóm tắt; `docs/results/EXPERIMENT_LOG.md` cho biết từng hàng được tạo thế nào và hạn chế ra sao.
- Valid là tập chọn checkpoint, nên có thiên lệch chọn checkpoint; test là đánh giá cuối, không dùng chọn config.
- Các kết quả hiện tại là full-ranking trên temporal split của Last.fm-1K, không thể so trực tiếp với con số bài báo dùng split/dataset khác.
- LightGCN và LightKG khác điều chuẩn/loss; chênh lệch không thể gán tuyệt đối cho riêng KG.
- Pop chính thức là script `experiments/pop_baselines.py`; RecBole Pop có sai khác đếm batch đã ghi trong log.
- Cold-item: hai tình huống. (A) bài cold có cạnh KG lúc train: LightKG hơn random nhưng kém heuristic user-artist affinity. (B) bài hoàn toàn mới sau khi deploy (item-fold, D37, 3 seed): dao động mạnh theo seed, 2/3 seed tốt hơn cả (A) nhưng 1/3 seed gần như vô dụng do một lần train hỏng trọng số `performed_by` — xem `docs/cold_start/COLD_ITEM_GUIDE.md`.
- Cold-user: có holdout user-disjoint (`scripts/prepare_cold_user_fold.py`) và kết quả LightKG BPR fold-in hơn Pop/artist affinity **nhất quán trên 3 seed** của một fold (`docs/results/EXPERIMENT_RESULTS.md` mục 4, `docs/cold_start/COLD_USER_GUIDE.md` mục 10). Chưa đủ fold để kết luận chắc; chưa có chính sách serving đã triển khai.
- Không đẩy dữ liệu raw/processed, checkpoint, W&B key, Last.fm key, SSH private key hoặc log chứa thông tin nhạy cảm lên Git.

## 7. Trạng thái dự án tại lần lập hướng dẫn

Theo `docs/results/EXPERIMENT_RESULTS.md` và phần trạng thái mới trong `docs/planning/TASKS.md`: đã có 3-seed LightKG base, LightGCN, Pop; cold-item evaluation của LightKG base; 12 run ablation KG/độ sâu; và run full `full_base_s2020` 3 epoch. Base hiện là cấu hình triển khai. Một số tham số tune chỉ mới thử một seed, nên không gọi đây là tối ưu siêu tham số toàn diện.

Các hướng công việc còn lại được ghi trong `docs/planning/TASKS.md`: thử hybrid cold-item trên valid rồi test một lần; cold-user đã có lượt chạy fold-specific LightKG inductive đầu tiên (một fold/một seed, hơn baseline — mục 4 `docs/results/EXPERIMENT_RESULTS.md`), cần thêm seed/fold nếu muốn kết luận chắc; và backend nếu nhóm muốn biến pipeline nghiên cứu thành dịch vụ. Backend không có trong repo hiện tại.

