
file_path = "data/raw/lastfm-dataset-1K/userid-timestamp-artid-artname-traid-traname.tsv"  # Thay bằng đường dẫn file của bạn

import pandas as pd

# Đọc file TSV (delimiter='\t') và chỉ lấy 20 dòng đầu bằng nrows=20
df = pd.read_csv(file_path, sep="\t", nrows=20)

print(df)