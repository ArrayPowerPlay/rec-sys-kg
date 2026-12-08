"""FastAPI application.

Run from ``web/backend``::

    uv run uvicorn app.main:create_app --factory --reload

Paths can be changed with the environment variables ``SERVING_DIR`` and ``APP_DB``.
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import auth, catalog
from .db import connect, init_app_db
from .recommender import Model, Profile, Recommender

ROOT = Path(__file__).resolve().parents[3]
bearer = HTTPBearer(auto_error=False)
api = APIRouter(prefix="/api")


class Register(BaseModel):
    username: str = Field(pattern=r"^[A-Za-z0-9_.-]{3,30}$")
    password: str = Field(min_length=6, max_length=128)
    lastfm_user: str | None = None


class Login(BaseModel):
    username: str = Field(max_length=30)
    password: str = Field(max_length=128)


# --- dependencies ------------------------------------------------------------------------------

def catalog_db(request: Request):
    with connect(request.app.state.catalog_path, readonly=True) as db:
        yield db


def app_db(request: Request):
    with connect(request.app.state.app_db_path) as db:
        yield db


def token_of(credentials: HTTPAuthorizationCredentials | None = Depends(bearer)) -> str:
    if credentials is None:
        raise HTTPException(401, "Bạn chưa đăng nhập")
    return credentials.credentials


def current_user(token: str = Depends(token_of), db: sqlite3.Connection = Depends(app_db)) -> dict:
    user = auth.session_user(db, token)
    if user is None:
        raise HTTPException(401, "Phiên đăng nhập đã hết hạn")
    return dict(user)


def liked_ids(db: sqlite3.Connection, user_id: int, kind: str) -> list[str]:
    rows = db.execute("""SELECT entity_id FROM likes WHERE user_id = ? AND kind = ?
                         ORDER BY created_at DESC, rowid DESC""", (user_id, kind))
    return [r["entity_id"] for r in rows]


def profile_of(user: dict = Depends(current_user), db: sqlite3.Connection = Depends(app_db)) -> Profile:
    return Profile(user["lastfm_user"], liked_ids(db, user["id"], "track"), liked_ids(db, user["id"], "artist"),
                   liked_ids(db, user["id"], "tag"))


def public_user(user) -> dict:
    return {"username": user["username"], "lastfm_user": user["lastfm_user"]}


# --- accounts ----------------------------------------------------------------------------------

@api.post("/auth/register", status_code=201)
def register(body: Register, request: Request, db: sqlite3.Connection = Depends(app_db)):
    lastfm_user = (body.lastfm_user or "").strip() or None
    if lastfm_user and lastfm_user not in request.app.state.recommender.model.user_index:
        raise HTTPException(400, "Mô hình không có người dùng Last.fm này")
    try:
        user_id = db.execute("INSERT INTO users (username, password_hash, lastfm_user) VALUES (?, ?, ?)",
                             (body.username, auth.hash_password(body.password), lastfm_user)).lastrowid
    except sqlite3.IntegrityError:
        raise HTTPException(409, "Tên đăng nhập đã được dùng") from None
    return {"token": auth.create_session(db, user_id),
            "user": {"username": body.username, "lastfm_user": lastfm_user}}


@api.post("/auth/login")
def login(body: Login, db: sqlite3.Connection = Depends(app_db)):
    user = db.execute("SELECT * FROM users WHERE username = ?", (body.username,)).fetchone()
    if user is None or not auth.verify_password(body.password, user["password_hash"]):
        raise HTTPException(401, "Sai tên đăng nhập hoặc mật khẩu")
    return {"token": auth.create_session(db, user["id"]), "user": public_user(user)}


@api.post("/auth/logout", status_code=204)
def logout(token: str = Depends(token_of), db: sqlite3.Connection = Depends(app_db)):
    auth.delete_session(db, token)
    return Response(status_code=204)


@api.get("/me")
def me(user: dict = Depends(current_user)):
    return public_user(user)


# --- catalog -----------------------------------------------------------------------------------

@api.get("/info")
def info(request: Request):
    return request.app.state.recommender.model.meta


@api.get("/demo-users")
def demo_users(request: Request, db: sqlite3.Connection = Depends(catalog_db)):
    # Only users the model was trained on have a vector of their own.
    trained = request.app.state.recommender.model.user_index
    return [u for u in catalog.demo_users(db, 1000) if u["id"] in trained][:30]


@api.get("/onboarding/artists")
def onboarding(limit: int = Query(48, ge=1, le=100), db: sqlite3.Connection = Depends(catalog_db),
               _: dict = Depends(current_user)):
    return catalog.onboarding_artists(db, limit)


@api.get("/onboarding/tags")
def onboarding_tags(limit: int = Query(30, ge=1, le=100), db: sqlite3.Connection = Depends(catalog_db),
                    _: dict = Depends(current_user)):
    return catalog.onboarding_tags(db, limit)


@api.get("/search")
def search(q: str = Query(min_length=2, max_length=100), db: sqlite3.Connection = Depends(catalog_db),
           _: dict = Depends(current_user)):
    return catalog.search(db, q, 30)


@api.get("/tracks/{track_id}")
def track(track_id: str, request: Request, db: sqlite3.Connection = Depends(catalog_db),
          profile: Profile = Depends(profile_of)):
    found = catalog.tracks_by_id(db, [track_id])
    if not found:
        raise HTTPException(404, "Không tìm thấy bài hát")
    recommender: Recommender = request.app.state.recommender
    artist_id = found[0]["artist_id"]
    neighbours = catalog.similar_artist_ids(db, artist_id)
    return {
        "track": found[0],
        "tags": catalog.artist_tags(db, artist_id),
        "similar_artists": catalog.artists_by_id(db, neighbours)[:10],
        "similar_tracks": catalog.tracks_by_id(db, recommender.model.similar(track_id, 10)),
        "reason": recommender.explain(db, artist_id, recommender._profile_artists(db, profile), profile.liked_tags),
    }


@api.get("/artists/{artist_id}")
def artist(artist_id: str, db: sqlite3.Connection = Depends(catalog_db), _: dict = Depends(current_user)):
    found = catalog.artists_by_id(db, [artist_id])
    if not found:
        raise HTTPException(404, "Không tìm thấy nghệ sĩ")
    return {
        "artist": found[0] | {"tags": catalog.artist_tags(db, artist_id)},
        "tracks": catalog.artist_top_tracks(db, artist_id, 30),
        "similar_artists": catalog.artists_by_id(db, catalog.similar_artist_ids(db, artist_id))[:10],
    }


# --- the signed-in user ------------------------------------------------------------------------

@api.get("/me/likes")
def likes(profile: Profile = Depends(profile_of), db: sqlite3.Connection = Depends(catalog_db)):
    return {"tracks": catalog.tracks_by_id(db, profile.liked_tracks),
            "artists": catalog.artists_by_id(db, profile.liked_artists),
            "tags": catalog.tags_by_id(db, profile.liked_tags)}


LIKE_TABLES = {"track": "tracks", "artist": "artists", "tag": "tags"}


@api.put("/me/likes/{kind}/{entity_id}", status_code=204)
def like(kind: Literal["track", "artist", "tag"], entity_id: str, user: dict = Depends(current_user),
         db: sqlite3.Connection = Depends(app_db), cat: sqlite3.Connection = Depends(catalog_db)):
    table = LIKE_TABLES[kind]
    if not cat.execute(f"SELECT 1 FROM {table} WHERE id = ?", (entity_id,)).fetchone():
        raise HTTPException(404, "Không tìm thấy mục này")
    db.execute("INSERT OR IGNORE INTO likes (user_id, kind, entity_id) VALUES (?, ?, ?)", (user["id"], kind, entity_id))
    return Response(status_code=204)


@api.delete("/me/likes/{kind}/{entity_id}", status_code=204)
def unlike(kind: Literal["track", "artist", "tag"], entity_id: str, user: dict = Depends(current_user),
           db: sqlite3.Connection = Depends(app_db)):
    db.execute("DELETE FROM likes WHERE user_id = ? AND kind = ? AND entity_id = ?", (user["id"], kind, entity_id))
    return Response(status_code=204)


@api.get("/me/history")
def my_history(limit: int = Query(50, ge=1, le=200), user: dict = Depends(current_user),
               db: sqlite3.Connection = Depends(catalog_db)):
    return catalog.history(db, user["lastfm_user"], limit) if user["lastfm_user"] else []


@api.get("/recommendations")
def recommendations(request: Request, limit: int = Query(20, ge=1, le=50),
                    profile: Profile = Depends(profile_of), db: sqlite3.Connection = Depends(catalog_db)):
    recommender: Recommender = request.app.state.recommender
    return recommender.recommend(db, profile, limit) | {"cold": recommender.cold(db, profile, 10)}


def create_app(serving_dir: Path | None = None, app_db_path: Path | None = None) -> FastAPI:
    """Load the exported data and build the application."""
    serving = Path(serving_dir or os.environ.get("SERVING_DIR") or ROOT / "data" / "serving")
    accounts = Path(app_db_path or os.environ.get("APP_DB") or ROOT / "data" / "web" / "app.db")
    catalog_path, vectors = serving / "catalog.db", serving / "vectors.npz"
    if missing := [str(p) for p in (catalog_path, vectors) if not p.exists()]:
        raise RuntimeError(f"Missing {missing}. Run scripts/08_build_catalog.py and scripts/09_export_vectors.py "
                           "(see web/README.md).")
    init_app_db(accounts)
    app = FastAPI(title="Last.fm KG recommender demo")
    app.state.catalog_path = catalog_path
    app.state.app_db_path = accounts
    app.state.recommender = Recommender(Model(vectors))
    app.include_router(api)
    # After `npm run build` the backend also serves the frontend, so one process is enough.
    dist = ROOT / "web" / "frontend" / "dist"
    if dist.exists():
        app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
    return app
