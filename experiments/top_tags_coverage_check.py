"""Check: why artist coverage falls when top_tags grows (hypothesis: popular tags exceed the max-degree cap and are dropped for everyone).
Compares top_tags=1 vs 8 (min_tag_count 10): tags over the cap, and artists that lose all tag edges. Run: uv run python experiments/top_tags_coverage_check.py"""
import sys
from collections import Counter
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "scripts"))
from tag_count_signal import load_inputs, select_tags
from common.config import KG_MAX_TAG_DEGREE_FRAC, KG_MIN_TAG_DEGREE
inp = load_inputs(); arts = inp["artists"]; cap = KG_MAX_TAG_DEGREE_FRAC * len(arts)
def run(n):
    pa = {a: select_tags(inp["tags"].get(a, []), 10, n) for a in arts}
    deg = Counter(k for t in pa.values() for k, _ in t)
    over = {k: d for k, d in deg.items() if d > cap}
    single = {k for k, d in deg.items() if d < KG_MIN_TAG_DEGREE}
    covered = {a for a, t in pa.items() if any(k not in over and k not in single for k, _ in t)}
    has = {a for a, t in pa.items() if t}
    return pa, over, single, covered, has
for n in (3, 4, 5, 8):
    pa, over, single, cov, has = run(n)
    print(f"N={n}: artists with >=1 tag {len(has)}, covered {len(cov)}, lost to cap/min-degree {len(has)-len(cov)}; over-cap tags {sorted(over, key=over.get, reverse=True)}; deg<2 tags {len(single)}")
