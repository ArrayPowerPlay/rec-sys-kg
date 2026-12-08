"""Recommendation logic on top of exported vectors.

Follows the cold-user policy of docs/cold_start/COLD_USER_GUIDE.md section 8, adapted in docs/cold_start/WEB_DEMO.md section 4:

* No likes: popular tracks.
* A few likes (fewer than ``FOLD_IN_MIN_LIKES``): **artist rule**. Tracks of the liked artists (and of the
  artists of liked tracks and the top artists of liked tags) first, then their ``similar_to`` neighbours,
  then artists sharing tags, and popular tracks fill what is left. No model involved.
* Enough likes: **fold-in**, ``score = user vector . track vector`` where the user vector is the mean of the
  LightKG vectors of the liked items. Not evaluated yet (open item E of docs/DECISION_LOG.md).
* A Last.fm user uses the trained vector, blended with the fold-in vector once they like things.
* Cold tracks (no vector): rule "other tracks of artists you listen to", in their own list.
* Explanations come from paths in the knowledge graph. They describe a relation between the recommended
  artist and the user's artists or tags; they are not the model's internal reasoning.

The thresholds and weights below are hand-picked and not evaluated.
"""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import catalog
from .db import marks

MAX_PER_ARTIST = 2
TRACKS_PER_LIKED_ARTIST = 5  # tracks that stand for a liked artist in the fold-in mean
ARTISTS_PER_LIKED_TAG = 3  # artists that stand for a liked tag in the fold-in mean and the rule
FOLD_IN_MIN_LIKES = 5  # below this, the artist rule is used instead of the fold-in vector
TAG_EXPANSION_ARTISTS = 30  # artists sharing tags considered by the rule
LIKES_FOR_HALF_WEIGHT = 10  # likes needed to weigh as much as the trained vector
PROFILE_ARTISTS = 30

POPULAR_REASON = {"type": "popular", "text": "Được nhiều người nghe"}


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    return vector / norm if norm > 0 else vector


def _unique(values) -> list:
    return list(dict.fromkeys(values))


class Model:
    """Vectors of stage 9, held in memory."""

    def __init__(self, path: Path):
        with np.load(path) as data:
            self.meta = json.loads(str(data["meta"]))
            self.item_tokens = [str(t) for t in data["item_tokens"]]
            self.item_vectors = data["item_vectors"]
            self.user_vectors = data["user_vectors"]
            self.user_index = {str(u): i for i, u in enumerate(data["user_tokens"])}
        self.item_index = {t: i for i, t in enumerate(self.item_tokens)}
        norms = np.linalg.norm(self.item_vectors, axis=1, keepdims=True)
        self.item_units = self.item_vectors / np.maximum(norms, 1e-12)

    def similar(self, track_id: str, limit: int) -> list[str]:
        """Tracks with the highest cosine similarity; empty for a track without a vector."""
        index = self.item_index.get(track_id)
        if index is None:
            return []
        scores = self.item_units @ self.item_units[index]
        scores[index] = -np.inf
        return [self.item_tokens[i] for i in _top(scores, limit)]


def _top(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices of the ``k`` largest finite scores, best first."""
    k = min(k, len(scores))
    index = np.argpartition(-scores, k - 1)[:k]
    index = index[np.argsort(-scores[index], kind="stable")]
    return index[np.isfinite(scores[index])]


@dataclass
class Profile:
    """What is known about one web user (likes are most recent first)."""

    lastfm_user: str | None
    liked_tracks: list[str]
    liked_artists: list[str]
    liked_tags: list[str] = field(default_factory=list)

    @property
    def like_count(self) -> int:
        return len(self.liked_tracks) + len(self.liked_artists) + len(self.liked_tags)


class Recommender:
    """Combines the model, the catalog and a user's profile."""

    def __init__(self, model: Model):
        self.model = model

    # --- user vector ---------------------------------------------------------------------------

    def _mean_vector(self, track_ids: list[str]) -> np.ndarray | None:
        rows = [self.model.item_index[t] for t in track_ids if t in self.model.item_index]
        return self.model.item_vectors[rows].mean(axis=0) if rows else None

    def _fold_in(self, db: sqlite3.Connection, profile: Profile) -> tuple[np.ndarray | None, int]:
        """Mean over the liked items that have a vector; each like counts once."""
        parts = [self._mean_vector([t]) for t in profile.liked_tracks]
        for artist_id in profile.liked_artists:
            parts.append(self._mean_vector(catalog.artist_warm_tracks(db, artist_id, TRACKS_PER_LIKED_ARTIST)))
        for tag_id in profile.liked_tags:
            tracks = [t for a in catalog.tag_artist_ids(db, tag_id, ARTISTS_PER_LIKED_TAG)
                      for t in catalog.artist_warm_tracks(db, a, TRACKS_PER_LIKED_ARTIST)]
            parts.append(self._mean_vector(tracks))
        parts = [p for p in parts if p is not None]
        return (np.mean(parts, axis=0) if parts else None), len(parts)

    def user_vector(self, db: sqlite3.Connection, profile: Profile) -> tuple[np.ndarray | None, str]:
        """Return the vector used for scoring (None for the rules) and the strategy name."""
        folded, likes = self._fold_in(db, profile)
        index = self.model.user_index.get(profile.lastfm_user) if profile.lastfm_user else None
        trained = self.model.user_vectors[index] if index is not None else None
        if trained is not None and folded is not None:
            weight = likes / (likes + LIKES_FOR_HALF_WEIGHT)
            return (1 - weight) * _unit(trained) + weight * _unit(folded), "blend"
        if trained is not None:
            return trained, "trained"
        if folded is not None and profile.like_count >= FOLD_IN_MIN_LIKES:
            return folded, "fold_in"
        if profile.like_count:
            return None, "artist_rule"
        return None, "popular"

    # --- profile -------------------------------------------------------------------------------

    def _seen(self, db: sqlite3.Connection, profile: Profile) -> set[str]:
        """Tracks that must not be recommended again (the task is discovery, D3)."""
        seen = set(profile.liked_tracks)
        if profile.lastfm_user:
            seen.update(r["track_id"] for r in db.execute(
                "SELECT track_id FROM history WHERE user_id = ?", (profile.lastfm_user,)))
        return seen

    def _profile_artists(self, db: sqlite3.Connection, profile: Profile) -> dict[str, str]:
        """The user's own artists, strongest first, mapped to how the user knows them."""
        artists = {a: "liked" for a in profile.liked_artists}
        for track in catalog.tracks_by_id(db, profile.liked_tracks):
            artists.setdefault(track["artist_id"], "liked")
        if profile.lastfm_user:
            counts: Counter = Counter()
            for row in db.execute("""SELECT t.artist_id, h.plays FROM history h JOIN tracks t ON t.id = h.track_id
                                     WHERE h.user_id = ?""", (profile.lastfm_user,)):
                counts[row["artist_id"]] += row["plays"]
            for artist_id, _ in counts.most_common(PROFILE_ARTISTS):
                artists.setdefault(artist_id, "heard")
        return artists

    def _seed_artists(self, db: sqlite3.Connection, profile: Profile) -> list[str]:
        """The user's artists, then the most listened artists of the liked tags."""
        tag_artists = [a for t in profile.liked_tags for a in catalog.tag_artist_ids(db, t, ARTISTS_PER_LIKED_TAG)]
        return _unique([*self._profile_artists(db, profile), *tag_artists])

    # --- explanations --------------------------------------------------------------------------

    def explain(self, db: sqlite3.Connection, artist_id: str, mine: dict[str, str],
                liked_tags: list[str] = ()) -> dict:
        """The most direct knowledge-graph link between ``artist_id`` and the user's artists or tags."""
        def name(other: str) -> str:
            return db.execute("SELECT name FROM artists WHERE id = ?", (other,)).fetchone()["name"]

        if artist_id in mine:
            verb = "thích" if mine[artist_id] == "liked" else "hay nghe"
            return {"type": "same_artist", "text": f"Cùng nghệ sĩ bạn {verb}: {name(artist_id)}"}
        if liked_tags:
            row = db.execute(f"""SELECT g.name FROM artist_tags at JOIN tags g ON g.id = at.tag_id
                                 WHERE at.artist_id = ? AND at.tag_id IN ({marks(liked_tags)})""",
                             [artist_id, *liked_tags]).fetchone()
            if row:
                return {"type": "liked_tag", "text": f"Thuộc thể loại bạn chọn: {row['name']}"}
        neighbours = set(catalog.similar_artist_ids(db, artist_id))
        for other in mine:
            if other in neighbours:
                return {"type": "similar_artist", "text": f"{name(artist_id)} giống {name(other)}"}
        if mine:
            ids = list(mine)
            row = db.execute(f"""
                SELECT b.artist_id AS other, g.name AS tag
                FROM artist_tags a JOIN artist_tags b ON b.tag_id = a.tag_id JOIN tags g ON g.id = a.tag_id
                WHERE a.artist_id = ? AND b.artist_id IN ({marks(ids)})
                ORDER BY CASE a.relation WHEN 'artist_tag_specific' THEN 0 WHEN 'artist_tag_common' THEN 1 ELSE 2 END
                """, [artist_id, *ids]).fetchone()
            if row:
                return {"type": "shared_tag", "text": f"Chung tag “{row['tag']}” với {name(row['other'])}"}
        return {"type": "none", "text": "Không có liên kết trực tiếp trong đồ thị tri thức"}

    # --- candidates ----------------------------------------------------------------------------

    def _popular(self, db: sqlite3.Connection, seen: set[str], count: int) -> list[str]:
        rows = db.execute("SELECT id FROM tracks WHERE is_cold = 0 ORDER BY listeners DESC, id LIMIT ?",
                          (count + len(seen),))
        return [r["id"] for r in rows if r["id"] not in seen][:count]

    def _artist_rule(self, db: sqlite3.Connection, profile: Profile, seen: set[str]) -> list[str]:
        """Liked artists -> their similar_to neighbours -> artists sharing tags; popular tracks per artist."""
        seeds = self._seed_artists(db, profile)
        neighbours = _unique(n for a in seeds for n in catalog.similar_artist_ids(db, a) if n not in seeds)
        tagged = catalog.artists_sharing_tags(db, seeds, set(seeds) | set(neighbours), TAG_EXPANSION_ARTISTS)
        candidates = []
        for artist_id in [*seeds, *neighbours, *tagged]:
            tracks = catalog.artist_warm_tracks(db, artist_id, MAX_PER_ARTIST + len(seen))
            candidates.extend([t for t in tracks if t not in seen][:MAX_PER_ARTIST])
        return candidates

    def _diverse(self, db: sqlite3.Connection, candidates: list[str], limit: int) -> list[dict]:
        """Keep the order but allow at most MAX_PER_ARTIST tracks per artist."""
        picked, per_artist = [], Counter()
        for track in catalog.tracks_by_id(db, _unique(candidates)):
            if per_artist[track["artist_id"]] < MAX_PER_ARTIST:
                per_artist[track["artist_id"]] += 1
                picked.append(track)
                if len(picked) == limit:
                    break
        return picked

    def recommend(self, db: sqlite3.Connection, profile: Profile, limit: int) -> dict:
        """Top tracks for a user, each with an explanation."""
        vector, strategy = self.user_vector(db, profile)
        seen = self._seen(db, profile)
        pool = limit * 20  # room for the per-artist limit
        popular_only: set[str] = set()
        if vector is not None:
            scores = self.model.item_vectors @ vector
            hidden = [self.model.item_index[t] for t in seen if t in self.model.item_index]
            scores[hidden] = -np.inf
            candidates = [self.model.item_tokens[i] for i in _top(scores, pool)]
        else:
            ruled = self._artist_rule(db, profile, seen) if strategy == "artist_rule" else []
            popular = self._popular(db, seen | set(ruled), pool)
            candidates, popular_only = ruled + popular, set(popular)
        mine = self._profile_artists(db, profile)
        items = self._diverse(db, candidates, limit)
        for item in items:
            item["reason"] = (POPULAR_REASON if item["id"] in popular_only
                              else self.explain(db, item["artist_id"], mine, profile.liked_tags))
        return {"strategy": strategy, "items": items}

    def cold(self, db: sqlite3.Connection, profile: Profile, limit: int) -> list[dict]:
        """Cold tracks of the user's strongest artists, taken in turns so that artists vary."""
        mine = self._profile_artists(db, profile)
        seen = self._seen(db, profile)
        queues = []
        for artist_id in self._seed_artists(db, profile):
            rows = db.execute("SELECT id FROM tracks WHERE artist_id = ? AND is_cold = 1 ORDER BY id LIMIT ?",
                              (artist_id, MAX_PER_ARTIST))
            queues.append([r["id"] for r in rows if r["id"] not in seen])
        picked = [q[i] for i in range(MAX_PER_ARTIST) for q in queues if i < len(q)]
        items = catalog.tracks_by_id(db, picked[:limit])
        for item in items:
            item["reason"] = self.explain(db, item["artist_id"], mine, profile.liked_tags)
        return items
