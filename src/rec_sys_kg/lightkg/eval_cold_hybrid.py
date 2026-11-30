"""Cold-item hybrid: user-artist affinity (+ similar-artist expansion) mixed with LightKG scores.

Put this file next to eval_cold.py (src/rec_sys_kg/lightkg/). It reuses its data loading,
ranking metric and checkpoint loader, so candidates / exclusions / metrics are identical
to the existing cold table.

Score of cold track c for user u (all terms z-scored over the candidate list of that user):
    feat   = log1p(count(u, artist(c))) + beta * sum_a log1p(count(u, a)) * S[a, artist(c)] / deg(a)
    score  = (1 - alpha) * (z(feat) + gamma * z(log1p(artist_popularity))) + alpha * z(lightkg)
alpha = 0 -> no model (CPU only); alpha = 1 -> pure LightKG. S = symmetric similar_to graph.

Protocol (features/scores use train only; candidate-set limitation applies):
  1) SWEEP on valid only:      python -m rec_sys_kg.lightkg.eval_cold_hybrid [--checkpoint CK1 CK2 CK3]
  2) FINAL on test, once:      ... --final-test --alpha A --beta B --gamma G --checkpoint CK1 CK2 CK3
Without --checkpoint only alpha = 0 is swept (no GPU, no RecBole needed).

Candidate-set caveat: ``cold_tracks.tsv`` follows D12 and includes tracks selected
using the post-t1 evaluation period (at least two evaluation users heard them).
No validation/test labels enter the affinity features or score calculation, but
the candidate list is evaluation-informed; absolute metrics are therefore
optimistic. State this limitation when reporting results.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .eval_cold import (DEFAULT_DATA_DIR, PROJECT_ROOT, cold_targets, lightkg_embeddings, load_files,
                        mean_over_seeds, rank_metrics)

ALPHAS = [0.0, 0.1, 0.2, 0.4, 0.7, 1.0]
BETAS = [0.0, 0.1, 0.3]
GAMMAS = [0.0, 0.1]


def zscore(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / (x.std() + 1e-9)


class AffinityScorer:
    """Per-user artist affinity features for the cold candidates, built from TRAIN only."""

    def __init__(self, files: dict, data_dir: Path):
        train, artist_of, cold_tracks = files["train"], files["artist_of"], files["cold_tracks"]
        kg = pd.read_csv(data_dir / "lastfm1k.kg", sep="\t", dtype=str)
        kg.columns = ["head", "relation", "tail"]
        sim = kg[kg["relation"] == "similar_to"]
        cand_artist = artist_of.reindex(cold_tracks).to_numpy()
        train_artist = train["item"].map(artist_of)
        if train_artist.isna().any():
            raise SystemExit("Some train items have no performed_by edge; cannot build artist affinity")
        if pd.isna(cand_artist).any():
            raise SystemExit("Some cold candidates have no performed_by edge")
        names = np.concatenate([train_artist.dropna().to_numpy(), cand_artist,
                                sim["head"].to_numpy(), sim["tail"].to_numpy()])
        artists = pd.Index(pd.unique(names))
        aidx = pd.Series(np.arange(len(artists)), index=artists)
        users = pd.Index(sorted(train["user"].unique()))
        self.user_row = {u: i for i, u in enumerate(users)}

        counts = (train.assign(a=train_artist).dropna(subset=["a"])
                  .groupby(["user", "a"]).size().reset_index(name="n"))
        rows = users.get_indexer(counts["user"])
        cols = aidx.loc[counts["a"]].to_numpy()
        self.A = sp.csr_matrix((np.log1p(counts["n"].to_numpy(float)), (rows, cols)),
                               shape=(len(users), len(artists)))
        h, t = aidx.loc[sim["head"]].to_numpy(), aidx.loc[sim["tail"]].to_numpy()
        S = sp.coo_matrix((np.ones(len(h)), (h, t)), shape=(len(artists),) * 2)
        S = (S + S.T).tocsr()
        S.data[:] = 1.0
        deg = np.asarray(S.sum(axis=1)).ravel()
        self.P = (self.A @ (sp.diags(1.0 / np.maximum(deg, 1.0)) @ S)).tocsr()

        self.cand_idx = aidx.loc[cand_artist].to_numpy()
        pop = np.bincount(aidx.loc[train_artist.dropna()].to_numpy(), minlength=len(artists))
        self.pop_z = zscore(np.log1p(pop[self.cand_idx].astype(float)))
        self.cold_index = pd.Series(np.arange(len(cold_tracks)), index=cold_tracks)
        self._cache: dict = {}
        self._zeros = np.zeros(len(cold_tracks))

    def reset(self) -> None:
        self._cache.clear()

    def feat(self, user: str, beta: float, gamma: float) -> np.ndarray:
        key = (user, beta)
        if key not in self._cache:
            i = self.user_row.get(user)
            if i is None:
                self._cache[key] = self._zeros.astype(np.float32)
            else:
                a = self.A[i].toarray().ravel()[self.cand_idx]
                p = self.P[i].toarray().ravel()[self.cand_idx] if beta else 0.0
                self._cache[key] = zscore(a + beta * p).astype(np.float32)
        return self._cache[key] + gamma * self.pop_z


def build_lightkg(files: dict, checkpoint: Path, data_dir: Path, device: str):
    """Return fn(user) -> z-scored LightKG scores over the cold candidates."""
    dataset, user_emb, entity_emb, _ = lightkg_embeddings(checkpoint, data_dir, device)
    cold_ids = np.asarray(dataset.token2id(dataset.entity_field, files["cold_tracks"]), dtype=np.int64)
    if np.any(cold_ids < dataset.item_num):
        raise SystemExit("A cold track was mapped as a warm item; check this checkpoint/data pair")
    cold_emb, cache = entity_emb[cold_ids], {}

    def lk(user: str) -> np.ndarray:
        if user not in cache:
            uid = int(dataset.token2id(dataset.uid_field, user))
            if uid == 0:
                raise SystemExit(f"Evaluation user {user!r} is not present in the checkpoint's train data")
            vec = user_emb[uid]
            cache[user] = zscore(cold_emb @ vec).astype(np.float32)
        return cache[user]

    return lk


def run_grid(files, scorer: AffinityScorer, lk, split: str, grid: list, tie_seeds: int) -> dict:
    users, positives, excluded = cold_targets(files, scorer.cold_index, split)
    n = len(files["cold_tracks"])
    out = {}
    for beta in sorted({b for _, b, _ in grid}):
        scorer.reset()
        for alpha, b, gamma in (g for g in grid if g[1] == beta):
            runs = []
            for seed in range(tie_seeds):
                noise = 1e-10 * np.random.default_rng(seed).random(n)  # break exact ties without shifting near-scores

                def score(u, a=alpha, g=gamma, bb=beta, nz=noise):
                    s = (1 - a) * scorer.feat(u, bb, g)
                    return s + a * lk(u) + nz if a > 0 else s + nz

                runs.append(rank_metrics(score, users, positives, excluded, n))
            out[(alpha, beta, gamma)] = mean_over_seeds(runs)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, nargs="*", default=[], help="LightKG checkpoints (e.g. 3 seeds)")
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--device", default="cpu")
    p.add_argument("--tie-seeds", type=int, default=5)
    p.add_argument("--final-test", action="store_true", help="evaluate TEST with the given alpha/beta/gamma")
    p.add_argument("--alpha", type=float)
    p.add_argument("--beta", type=float)
    p.add_argument("--gamma", type=float)
    p.add_argument("--out", type=Path)
    args = p.parse_args()

    data_dir = args.data_dir.expanduser().resolve()
    files = load_files(data_dir)
    scorer = AffinityScorer(files, data_dir)
    ckpts = [c.expanduser().resolve() for c in args.checkpoint]
    missing_ckpts = [str(c) for c in ckpts if not c.is_file()]
    if missing_ckpts:
        raise SystemExit("Checkpoint file(s) not found:\n  " + "\n  ".join(missing_ckpts))
    split = "test" if args.final_test else "valid"

    if args.final_test:
        if None in (args.alpha, args.beta, args.gamma):
            raise SystemExit("--final-test needs --alpha, --beta and --gamma chosen on valid")
        if not ckpts:
            raise SystemExit("--final-test includes a pure-LightKG reference row; pass its eval checkpoint(s)")
        grid = [(args.alpha, args.beta, args.gamma), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0)]
    else:
        grid = [(a, b, g) for a in (ALPHAS if ckpts else [0.0]) for b in BETAS for g in GAMMAS]
    if any(a > 0 for a, _, _ in grid) and not ckpts:
        raise SystemExit("alpha > 0 needs at least one --checkpoint")
    if any(not 0.0 <= a <= 1.0 or b < 0.0 or g < 0.0 for a, b, g in grid):
        raise SystemExit("alpha must be in [0, 1]; beta and gamma must be non-negative")
    if args.tie_seeds < 1:
        raise SystemExit("--tie-seeds must be at least 1")

    per_ckpt = []
    for ck in (ckpts or [None]):
        lk = build_lightkg(files, ck, data_dir, args.device) if ck else None
        per_ckpt.append(run_grid(files, scorer, lk, split, grid, args.tie_seeds))
        print(f"done {ck or 'no checkpoint'}", flush=True)

    rows = []
    for cfg in grid:
        nd = [r[cfg]["ndcg@10"] for r in per_ckpt]
        rec = [r[cfg]["recall@10"] for r in per_ckpt]
        rows.append({"alpha": cfg[0], "beta": cfg[1], "gamma": cfg[2], "ndcg@10": float(np.mean(nd)),
                     "ndcg@10_per_ckpt": nd, "recall@10": float(np.mean(rec))})
    if not args.final_test:
        rows.sort(key=lambda r: -r["ndcg@10"])
    heading = "selected setting + fixed references" if args.final_test else "top 12 validation settings"
    print(f"\nCOLD {split}, mean over {len(per_ckpt)} checkpoint(s) ({heading})")
    print(f"  {'alpha':>5s} {'beta':>5s} {'gamma':>5s} {'NDCG@10':>8s} {'Recall@10':>9s}")
    for r in rows[:12]:
        print(f"  {r['alpha']:5.2f} {r['beta']:5.2f} {r['gamma']:5.2f} {r['ndcg@10']:8.4f} {r['recall@10']:9.4f}")

    out = args.out or PROJECT_ROOT / "runs" / "cold_hybrid" / f"cold_hybrid_{split}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"split": split, "command": sys.argv, "rows": rows}, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
