"""Recommendation logic on top of exported vectors.

* Warm tracks: ``score = user vector . track vector``.
* User vector: a Last.fm user uses the trained one; a new user gets the mean of the vectors of the
  liked tracks (**fold-in, provisional**: open item E of docs/DECISION_LOG.md, not evaluated yet).
  Both exist: they are blended, giving the likes more weight as their number grows.
* Cold tracks (no vector): rule "other tracks of artists you listen to".
* Explanations come from paths in the knowledge graph. They describe a relation between the
  recommended artist and the user's artists; they are not the model's internal reasoning.
"""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import catalog
from .db import marks

MAX_PER_ARTIST = 2
TRACKS_PER_LIKED_ARTIST = 5
LIKES_FOR_HALF_WEIGHT = 10  # likes needed to weigh as much as the trained vector
PROFILE_ARTISTS = 30


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    return vector / norm if norm > 0 else vector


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
    """What is known about one web user."""

    lastfm_user: str | None
    liked_tracks: list[str]
    liked_artists: list[str]


class Recommender:
    """Combines the model, the catalog and a user's profile."""

    def __init__(self, model: Model):
        self.model = model

    def user_vector(self, db: sqlite3.Connection, profile: Profile) -> tuple[np.ndarray | None, str]:
        """Return the vector used for scoring and the name of the strategy."""
        # Each like counts once: a liked artist is spread over its popular tracks.
        total, likes = 0.0, 0
        for track_id in profile.liked_tracks:
            index = self.model.item_index.get(track_id)
            if index is not None:
                total = total + self.model.item_vectors[index]
                likes += 1
        for artist_id in profile.liked_artists:
            rows = [self.model.item_index[t["id"]]
                    for t in catalog.artist_top_tracks(db, artist_id, TRACKS_PER_LIKED_ARTIST)
                    if t["id"] in self.model.item_index]
            if rows:
                total = total + self.model.item_vectors[rows].mean(axis=0)
                likes += 1
        folded = total / likes if likes else None
        index = self.model.user_index.get(profile.lastfm_user) if profile.lastfm_user else None
        trained = self.model.user_vectors[index] if index is not None else None
        if trained is not None and folded is not None:
            weight = likes / (likes + LIKES_FOR_HALF_WEIGHT)
            return (1 - weight) * _unit(trained) + weight * _unit(folded), "blend"
        if trained is not None:
            return trained, "trained"
        if folded is not None:
            return folded, "fold_in"
        return None, "popular"

    def _seen(self, db: sqlite3.Connection, profile: Profile) -> set[str]:
        """Tracks that must not be recommended again (the task is discovery, D3)."""
        seen = set(profile.liked_tracks)
        if profile.lastfm_user:
            seen.update(r["track_id"] for r in db.execute(
                "SELECT track_id FROM history WHERE user_id = ?", (profile.lastfm_user,)))
        return seen

    def _profile_artists(self, db: sqlite3.Connection, profile: Profile) -> dict[str, str]:
        """The user's main artists, strongest first, mapped to how the user knows them."""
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

    def explain(self, db: sqlite3.Connection, artist_id: str, mine: dict[str, str]) -> dict:
        """The most direct knowledge-graph link between ``artist_id`` and the user's artists."""
        def name(other: str) -> str:
            return db.execute("SELECT name FROM artists WHERE id = ?", (other,)).fetchone()["name"]

        if artist_id in mine:
            verb = "thích" if mine[artist_id] == "liked" else "hay nghe"
            return {"type": "same_artist", "text": f"Cùng nghệ sĩ bạn {verb}: {name(artist_id)}"}
        neighbours = set(catalog.similar_artist_ids(db, artist_id))
        for other in mine:
            if other in neighbours:
                return {"type": "similar_artist", "text": f"{name(artist_id)} giống {name(other)}"}
        if mine:
            ids = list(mine)
            shared = db.execute(f"""
                SELECT b.artist_id AS other, g.name AS tag
                FROM artist_tags a JOIN artist_tags b ON b.tag_id = a.tag_id JOIN tags g ON g.id = a.tag_id
                WHERE a.artist_id = ? AND b.artist_id IN ({marks(ids)})
                ORDER BY CASE a.relation WHEN 'artist_tag_specific' THEN 0 WHEN 'artist_tag_common' THEN 1 ELSE 2 END
                """, [artist_id, *ids]).fetchall()
            if shared:
                # Same specificity: prefer the artist that ranks higher in the user's profile.
                row = shared[0]
                return {"type": "shared_tag", "text": f"Chung tag “{row['tag']}” với {name(row['other'])}"}
        return {"type": "none", "text": "Không có liên kết trực tiếp trong đồ thị tri thức"}

    def _diverse(self, db: sqlite3.Connection, candidates: list[str], limit: int) -> list[dict]:
        """Keep the order but allow at most MAX_PER_ARTIST tracks per artist."""
        picked, per_artist = [], Counter()
        for track in catalog.tracks_by_id(db, candidates):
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
        if vector is None:
            rows = db.execute("SELECT id FROM tracks WHERE is_cold = 0 ORDER BY listeners DESC, id LIMIT ?",
                              (pool + len(seen),))
            candidates = [r["id"] for r in rows if r["id"] not in seen]
        else:
            scores = self.model.item_vectors @ vector
            hidden = [self.model.item_index[t] for t in seen if t in self.model.item_index]
            scores[hidden] = -np.inf
            candidates = [self.model.item_tokens[i] for i in _top(scores, pool)]
        mine = self._profile_artists(db, profile)
        items = self._diverse(db, candidates, limit)
        for item in items:
            item["reason"] = ({"type": "popular", "text": "Được nhiều người nghe"} if strategy == "popular"
                              else self.explain(db, item["artist_id"], mine))
        return {"strategy": strategy, "items": items}

    def cold(self, db: sqlite3.Connection, profile: Profile, limit: int) -> list[dict]:
        """Cold tracks of the user's strongest artists, taken in turns so that artists vary."""
        mine = self._profile_artists(db, profile)
        seen = self._seen(db, profile)
        queues = []
        for artist_id in mine:
            rows = db.execute("SELECT id FROM tracks WHERE artist_id = ? AND is_cold = 1 ORDER BY id LIMIT ?",
                              (artist_id, MAX_PER_ARTIST))
            queues.append([r["id"] for r in rows if r["id"] not in seen])
        picked = [q[i] for i in range(MAX_PER_ARTIST) for q in queues if i < len(q)]
        items = catalog.tracks_by_id(db, picked[:limit])
        for item in items:
            item["reason"] = self.explain(db, item["artist_id"], mine)
        return items
