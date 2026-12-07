"""API tests on a tiny synthetic catalog; they need no dataset or checkpoint."""

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import create_app

SCRIPTS = Path(__file__).resolve().parents[3] / "scripts"
sys.path.insert(0, str(SCRIPTS))


def write(path: Path, rows: list[tuple]) -> None:
    path.write_text("".join("\t".join(map(str, r)) + "\n" for r in rows), encoding="utf-8")


@pytest.fixture
def client(tmp_path):
    """Two taste groups: rock (a_1, a_2 similar) and jazz (a_3). t_4 and t_9 are cold."""
    from importlib import import_module

    data = tmp_path / "lastfm1k_full"
    data.mkdir()
    tracks = {1: 1, 2: 1, 3: 2, 4: 1, 5: 3, 6: 3, 7: 2, 8: 3, 9: 3}
    artists = {1: "Alpha", 2: "Beta", 3: "Gamma"}
    write(data / "entities.tsv", [("entity_id", "type", "name", "artist_name", "mbid")]
          + [(f"t_{t}", "track", f"Song {t}", artists[a], "") for t, a in tracks.items()]
          + [(f"a_{a}", "artist", n, "", "") for a, n in artists.items()]
          + [("g_1", "tag", "rock", "", ""), ("g_2", "tag", "jazz", "", "")])
    write(data / "lastfm1k_full.kg", [("head_id:token", "relation_id:token", "tail_id:token")]
          + [(f"t_{t}", "performed_by", f"a_{a}") for t, a in tracks.items()]
          + [("a_1", "similar_to", "a_2"), ("a_1", "artist_tag_common", "g_1"), ("a_2", "artist_tag_common", "g_1"),
             ("a_3", "artist_tag_specific", "g_2")])
    listens = {"user_000001": [1, 2], "user_000002": [5, 6, 8], "user_000003": [3, 7]}
    write(data / "lastfm1k_full.inter",
          [("user_id:token", "item_id:token", "rating:float", "timestamp:float")]
          + [(u, f"t_{t}", 3, 100) for u, items in listens.items() for t in items])

    serving = tmp_path / "serving"
    import_module("08_build_catalog").build(data, serving / "catalog.db")
    warm = [t for t in tracks if t not in (4, 9)]
    vector = {1: [1.0, 0.0], 2: [0.0, 1.0], 3: [1.0, 0.1]}
    np.savez(serving / "vectors.npz",
             user_tokens=np.array(list(listens)), user_vectors=np.array([vector[1], vector[2], vector[1]], np.float32),
             item_tokens=np.array([f"t_{t}" for t in warm]),
             item_vectors=np.array([vector[tracks[t]] for t in warm], np.float32),
             meta=json.dumps({"source": "test"}))
    return TestClient(create_app(serving, tmp_path / "app.db"))


def sign_up(client, name="alice", lastfm_user=None):
    response = client.post("/api/auth/register",
                           json={"username": name, "password": "secret123", "lastfm_user": lastfm_user})
    assert response.status_code == 201, response.text
    return {"Authorization": f"Bearer {response.json()['token']}"}


def test_register_login_logout(client):
    headers = sign_up(client)
    assert client.get("/api/me", headers=headers).json() == {"username": "alice", "lastfm_user": None}
    again = client.post("/api/auth/register", json={"username": "ALICE", "password": "secret123"})
    assert again.status_code == 409
    assert client.post("/api/auth/login", json={"username": "alice", "password": "wrong-pass"}).status_code == 401
    assert client.post("/api/auth/login", json={"username": "alice", "password": "secret123"}).status_code == 200
    assert client.post("/api/auth/logout", headers=headers).status_code == 204
    assert client.get("/api/me", headers=headers).status_code == 401


def test_requires_login_and_valid_input(client):
    assert client.get("/api/recommendations").status_code == 401
    assert client.post("/api/auth/register", json={"username": "bo", "password": "secret123"}).status_code == 422
    unknown = client.post("/api/auth/register",
                          json={"username": "carol", "password": "secret123", "lastfm_user": "nobody"})
    assert unknown.status_code == 400


def test_new_user_popular_then_artist_rule_then_fold_in(client):
    headers = sign_up(client)
    assert client.get("/api/recommendations", headers=headers).json()["strategy"] == "popular"
    assert client.put("/api/me/likes/artist/a_1", headers=headers).status_code == 204
    assert client.put("/api/me/likes/track/t_404", headers=headers).status_code == 404

    # Few likes: liked artist first, then its similar_to neighbour, popular tracks fill the rest.
    result = client.get("/api/recommendations", headers=headers).json()
    assert result["strategy"] == "artist_rule"
    assert [(i["id"], i["reason"]["type"]) for i in result["items"]][:4] == [
        ("t_1", "same_artist"), ("t_2", "same_artist"), ("t_3", "similar_artist"), ("t_7", "similar_artist")]
    assert {i["reason"]["type"] for i in result["items"][4:]} == {"popular"}
    assert max(sum(i["artist_id"] == a for i in result["items"]) for a in ("a_1", "a_2", "a_3")) <= 2
    assert [c["id"] for c in result["cold"]] == ["t_4"]

    # Five likes: the fold-in vector takes over and liked tracks are not recommended.
    for kind, item in [("track", "t_1"), ("track", "t_2"), ("track", "t_3"), ("artist", "a_2")]:
        client.put(f"/api/me/likes/{kind}/{item}", headers=headers)
    result = client.get("/api/recommendations", headers=headers).json()
    assert result["strategy"] == "fold_in"
    assert not {"t_1", "t_2", "t_3"} & {i["id"] for i in result["items"]}
    # mean of the liked vectors = (0.6, 0.4): Gamma (1, 0.1) scores 0.64, Beta (0, 1) 0.4
    assert result["items"][0]["artist_id"] == "a_3"

    for kind, item in [("artist", "a_1"), ("track", "t_1"), ("track", "t_2"), ("track", "t_3"), ("artist", "a_2")]:
        assert client.delete(f"/api/me/likes/{kind}/{item}", headers=headers).status_code == 204
    assert client.get("/api/recommendations", headers=headers).json()["strategy"] == "popular"


def test_liked_tag_drives_the_rule(client):
    headers = sign_up(client)
    tags = client.get("/api/onboarding/tags", headers=headers).json()
    assert {t["name"] for t in tags} == {"rock", "jazz"}
    assert client.put("/api/me/likes/tag/g_2", headers=headers).status_code == 204
    assert client.put("/api/me/likes/tag/g_404", headers=headers).status_code == 404
    assert client.get("/api/me/likes", headers=headers).json()["tags"] == [{"id": "g_2", "name": "jazz"}]
    result = client.get("/api/recommendations", headers=headers).json()
    assert result["strategy"] == "artist_rule"
    assert result["items"][0]["artist_id"] == "a_3"
    assert result["items"][0]["reason"] == {"type": "liked_tag", "text": "Thuộc thể loại bạn chọn: jazz"}
    assert [c["id"] for c in result["cold"]] == ["t_9"]


def test_old_account_database_is_upgraded(tmp_path, client):
    serving = Path(client.app.state.catalog_path).parent
    old = tmp_path / "old.db"
    with sqlite3.connect(old) as db:
        db.executescript("""
            CREATE TABLE users (id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                                password_hash TEXT NOT NULL, lastfm_user TEXT, created_at INTEGER NOT NULL DEFAULT 0);
            CREATE TABLE likes (user_id INTEGER NOT NULL, kind TEXT NOT NULL CHECK (kind IN ('track', 'artist')),
                                entity_id TEXT NOT NULL, created_at INTEGER NOT NULL DEFAULT 0,
                                PRIMARY KEY (user_id, kind, entity_id));
            INSERT INTO users (username, password_hash) VALUES ('x', 'y');
            INSERT INTO likes (user_id, kind, entity_id) VALUES (1, 'artist', 'a_1');""")
    create_app(serving, old)
    with sqlite3.connect(old) as db:
        assert db.execute("SELECT kind, entity_id FROM likes").fetchall() == [("artist", "a_1")]
        db.execute("INSERT INTO likes (user_id, kind, entity_id) VALUES (1, 'tag', 'g_1')")


def test_lastfm_user_never_gets_heard_tracks(client):
    headers = sign_up(client, "demo", "user_000001")
    result = client.get("/api/recommendations", headers=headers).json()
    assert result["strategy"] == "trained"
    assert not {"t_1", "t_2"} & {i["id"] for i in result["items"]}
    assert len(client.get("/api/me/history", headers=headers).json()) == 2
    client.put("/api/me/likes/track/t_5", headers=headers)
    blended = client.get("/api/recommendations", headers=headers).json()
    assert blended["strategy"] == "blend"
    assert "t_5" not in {i["id"] for i in blended["items"]}


def test_catalog_pages(client):
    headers = sign_up(client)
    found = client.get("/api/search", params={"q": "gamma"}, headers=headers).json()
    assert [a["id"] for a in found["artists"]] == ["a_3"] and len(found["tracks"]) == 4
    assert client.get("/api/search", params={"q": "%%"}, headers=headers).json()["tracks"] == []
    detail = client.get("/api/tracks/t_1", headers=headers).json()
    assert detail["tags"] == ["rock"] and detail["similar_tracks"]
    assert client.get("/api/tracks/t_4", headers=headers).json()["similar_tracks"] == []
    assert client.get("/api/artists/a_1", headers=headers).json()["similar_artists"][0]["id"] == "a_2"
    assert client.get("/api/onboarding/artists", headers=headers).json()
    assert client.get("/api/tracks/nope", headers=headers).status_code == 404
