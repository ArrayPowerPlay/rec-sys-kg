# SERVER_SETUP.md - làm việc với repo private trên server GPU dùng chung

Mục tiêu: clone repo private một lần, và sau mỗi lần server khởi động lại chỉ cần chạy lại vài lệnh để có repo, `git pull`, `git push` hoạt động như bình thường. Mọi thứ cần giữ lại nằm trong `/home/jovyan/dinh/` (phần ổ đĩa còn lại sau khi khởi động lại; kiểm tra bằng cách xem thư mục này có còn sau lần khởi động đầu tiên). `/root` (cấu hình git toàn cục) có thể mất, nên `bootstrap.sh` tạo lại mỗi lần.

## Một lần duy nhất

1. **Token GitHub** (không dán vào chat/log): GitHub → Settings → Developer settings → Fine-grained tokens → Generate. Chọn **chỉ** repo `rec-sys-kg`, quyền *Contents: Read and write*, hạn ngắn (ví dụ 30 ngày). Server dùng chung với người khác nên token chỉ được phép làm đúng chừng đó việc.
2. **Tạo file bí mật** (tự nhập, không để lại trong lịch sử lệnh):

   ```bash
   cd /home/jovyan/dinh
   umask 077
   read -p "GitHub username: " GH_USER
   read -s -p "GitHub token: " GH_TOKEN; echo
   read -p "Git name: " GIT_NAME
   read -p "Git email: " GIT_EMAIL
   read -s -p "WANDB_API_KEY (Enter để bỏ qua): " WANDB_API_KEY; echo
   cat > .server_env <<ENV
   GH_USER=$GH_USER
   GH_TOKEN=$GH_TOKEN
   GIT_NAME="$GIT_NAME"
   GIT_EMAIL=$GIT_EMAIL
   export WANDB_API_KEY=$WANDB_API_KEY
   ENV
   chmod 600 .server_env
   ```

3. **Lấy `bootstrap.sh`** (chưa có repo nên lấy tạm bản này; nó cũng nằm trong repo ở `scripts/server/bootstrap.sh`). Nếu không dán được, upload file qua Jupyter vào `/home/jovyan/dinh/`.
4. **Chạy**: `bash /home/jovyan/dinh/bootstrap.sh`. Script clone repo vào `/home/jovyan/dinh/rec-sys-kg`, đặt tên/email git và cho phép `git push`/`git pull` không hỏi mật khẩu.
5. **Dữ liệu train** không có trên Git (`data/processed/` bị bỏ qua). Upload `lastfm1k.{train,valid,test}.inter`, `lastfm1k.kg`, `lastfm1k.link` vào `/home/jovyan/dinh/lastfm1k_data/` một lần; `bootstrap.sh` tự chép vào `rec-sys-kg/data/processed/lastfm1k/` khi repo chưa có.
6. **Môi trường Python** (có sẵn khóa phiên bản): `cd /home/jovyan/dinh/rec-sys-kg/envs/lightkg && pip install uv && uv sync --frozen`.

## Sau mỗi lần server khởi động lại

```bash
bash /home/jovyan/dinh/bootstrap.sh          # khôi phục cấu hình git, kéo code mới
source /home/jovyan/dinh/.server_env         # nạp WANDB_API_KEY vào shell này
cd /home/jovyan/dinh/rec-sys-kg/envs/lightkg && uv sync --frozen && cd ../..   # chỉ khi .venv mất
source envs/lightkg/.venv/bin/activate
export PYTHONPATH="$PWD/src"
```

Rồi làm việc bình thường: `git pull`, `git add`, `git commit`, `git push`.

## Lưu ý an toàn

- `.server_env` và `.git-credentials` chứa token dạng chữ thường; quyền `600` chỉ ngăn user khác, **không** ngăn người dùng chung tài khoản `root`. Vì vậy dùng token hạn ngắn, chỉ một repo, và thu hồi (Settings → Tokens → Delete) khi không dùng nữa.
- Đừng commit hai file này; chúng nằm ngoài thư mục repo.
- Nếu toàn bộ `/home/jovyan/dinh` mất, hãy tạo lại token mới, làm lại bước 2–6.
