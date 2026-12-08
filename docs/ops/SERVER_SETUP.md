# SERVER_SETUP.md - làm việc với repo private trên server GPU dùng chung

Mục tiêu: dùng khóa SSH để clone, `git pull`, `git push` repo private trên server, và sau mỗi lần server khởi động lại chỉ cần chạy lại vài lệnh. Khóa và file cấu hình SSH nằm ở `/home/jovyan/.ssh/` (phần được giữ lại sau khi khởi động lại; `/root` có thể bị đặt lại, nên mọi lệnh ssh dùng `-F /home/jovyan/.ssh/config`).

## Một lần duy nhất

**0. Kiểm tra xem server đã có khóa từ dự án trước chưa** (đừng ghi đè nếu có):

```bash
ls -la /home/jovyan/.ssh; cat /home/jovyan/.ssh/config 2>/dev/null
ssh -F /home/jovyan/.ssh/config -T git@github.com
```

- Thấy `Hi <tên-bạn>! You've successfully authenticated` (không kèm tên repo): đó là khóa của **tài khoản**, dùng được cho mọi repo của bạn. Bỏ qua bước 1–2, sang bước 3.
- Thấy `Hi <tên-bạn>/<repo-khác>!`: đó là deploy key của repo khác, GitHub không cho dùng lại cho repo này. Làm bước 1 nhưng **giữ file `config` cũ**: thêm một khối `Host` mới (tên khác, ví dụ `github-recsys`) với `IdentityFile` mới, rồi clone bằng `git@github-recsys:ArrayPowerPlay/rec-sys-kg.git`.
- Không có gì: làm từ bước 1.

**1. Tạo khóa và file cấu hình SSH trên server** (không đặt passphrase; khóa chỉ có quyền trên một repo, xem bước 2):

```bash
mkdir -p /home/jovyan/.ssh && chmod 700 /home/jovyan/.ssh
ssh-keygen -t ed25519 -N "" -C "gpu-server-rec-sys-kg" -f /home/jovyan/.ssh/id_ed25519_rec_sys_kg
cat > /home/jovyan/.ssh/config <<'CFG'
Host github.com
  HostName ssh.github.com
  Port 443
  User git
  IdentityFile /home/jovyan/.ssh/id_ed25519_rec_sys_kg
  IdentitiesOnly yes
  UserKnownHostsFile /home/jovyan/.ssh/known_hosts
CFG
chmod 600 /home/jovyan/.ssh/config /home/jovyan/.ssh/id_ed25519_rec_sys_kg
cat /home/jovyan/.ssh/id_ed25519_rec_sys_kg.pub      # khóa CÔNG KHAI: sao chép dòng này
```

Cổng 443 (`ssh.github.com`) dùng được cả khi cổng 22 bị chặn.

**2. Đưa khóa công khai lên GitHub** (chỉ dán khóa `.pub`, tuyệt đối không dán khóa riêng):
GitHub → repo `rec-sys-kg` → Settings → Deploy keys → Add deploy key. Đặt tên (ví dụ `gpu-server`), dán nội dung, **tick "Allow write access"** để `git push` được. Deploy key chỉ có quyền trên đúng repo này, an toàn hơn thêm khóa vào tài khoản (server dùng chung với người khác).

**3. Kiểm tra khóa và clone:**

```bash
ssh -F /home/jovyan/.ssh/config -T git@github.com        # gõ yes nếu hỏi; phải thấy "successfully authenticated"
cd /home/jovyan/dinh
GIT_SSH_COMMAND="ssh -F /home/jovyan/.ssh/config" git clone git@github.com:ArrayPowerPlay/rec-sys-kg.git
cd rec-sys-kg
git config core.sshCommand "ssh -F /home/jovyan/.ssh/config"
git config user.name "<tên>" && git config user.email "<email>"
git config --get core.sshCommand
```

Hai lệnh `git config core.sshCommand`/`user.*` ghi vào `.git/config` của repo nên còn mãi cùng thư mục repo.

**4. Dữ liệu train** không có trên Git (`data/processed/` bị bỏ qua): upload `lastfm1k.{train,valid,test}.inter`, `lastfm1k.kg`, `lastfm1k.link` vào `rec-sys-kg/data/processed/lastfm1k/` một lần. Đánh giá cold (`TRAINING.md` mục 3.4) cần thêm `cold_eval_pairs.tsv` và `cold_tracks.tsv` vào cùng thư mục.

**5. Môi trường Python** (phiên bản đã khóa): `cd envs/lightkg && pip install uv && uv sync --frozen`.

**6. Khóa wandb:** lưu một lần vào file chỉ mình đọc được: `umask 077; echo 'export WANDB_API_KEY=...' > /home/jovyan/dinh/.wandb_env`.

## Sau mỗi lần server khởi động lại

```bash
cd /home/jovyan/dinh/rec-sys-kg
ssh -F /home/jovyan/.ssh/config -T git@github.com      # gõ yes nếu hỏi
git config core.sshCommand "ssh -F /home/jovyan/.ssh/config"
git config --get core.sshCommand
```

hoặc gọn hơn: `bash scripts/server/git_ssh_setup.sh` (làm đúng ba lệnh trên và báo lỗi nếu GitHub từ chối khóa). Rồi:

```bash
source /home/jovyan/dinh/.wandb_env
source envs/lightkg/.venv/bin/activate      # nếu .venv mất: (cd envs/lightkg && uv sync --frozen)
export PYTHONPATH="$PWD/src"
git pull                                    # lấy code mới
```

## Lưu ý an toàn

- Khóa riêng `id_ed25519_rec_sys_kg` không bao giờ rời khỏi server và không được commit hay dán vào chat. Nếu nghi bị lộ, vào Settings → Deploy keys xóa khóa đó và làm lại bước 1–3.
- Quyền `600` chặn user khác nhưng không chặn người dùng chung tài khoản `root`; vì vậy dùng deploy key một repo thay vì khóa tài khoản.
