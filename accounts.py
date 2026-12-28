"""PostgreSQL accounts, administrator approval and revocable browser sessions."""

import hashlib
import logging
import os
import re
import secrets
import sys
import threading
import time
from collections import deque
from typing import Literal

import psycopg
from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError
from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from psycopg.rows import dict_row
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator
from starlette.concurrency import run_in_threadpool

router = APIRouter()
COOKIE = "__Host-bv_session"
SESSION_SECONDS = 12 * 3600
hasher = PasswordHasher()
auth_lock = threading.Lock()
attempts = deque()


def connect():
    return psycopg.connect(
        os.environ["DATABASE_URL"],
        connect_timeout=3,
        options=os.getenv("PGOPTIONS", "") + " -c statement_timeout=5000",
        row_factory=dict_row,
    )


def migrate():
    with connect() as db:
        db.execute("SELECT pg_advisory_xact_lock(48299301)")
        db.execute("""
            CREATE TABLE IF NOT EXISTS bv_users (
                id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                username text UNIQUE NOT NULL,
                password_hash text NOT NULL,
                is_admin boolean NOT NULL DEFAULT false,
                status text NOT NULL DEFAULT 'pending'
                    CHECK (status IN ('pending', 'approved', 'disabled')),
                created_at timestamptz NOT NULL DEFAULT now()
            )
        """)
        db.execute("""
            CREATE TABLE IF NOT EXISTS bv_sessions (
                digest text PRIMARY KEY,
                user_id bigint NOT NULL REFERENCES bv_users(id),
                expires_at timestamptz NOT NULL
            )
        """)
        db.execute("CREATE INDEX IF NOT EXISTS bv_session_expiry ON bv_sessions(expires_at)")
        db.execute("ALTER TABLE bv_sessions ADD COLUMN IF NOT EXISTS last_seen_at timestamptz")
        db.execute("""
            CREATE TABLE IF NOT EXISTS bv_error_log (
                id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                logged_at timestamptz NOT NULL DEFAULT now(),
                user_id bigint REFERENCES bv_users(id),
                job_id text,
                csv_name text,
                current_filename text,
                stage text NOT NULL,
                detail text NOT NULL
            )
        """)
        db.execute("""
            CREATE TABLE IF NOT EXISTS bv_batch_results (
                job_id text PRIMARY KEY CHECK (job_id ~ '^[0-9a-f]{32}$'),
                user_id bigint NOT NULL REFERENCES bv_users(id),
                csv_name text NOT NULL,
                total integer NOT NULL CHECK (total > 0),
                size_bytes bigint NOT NULL CHECK (size_bytes > 0),
                finished_at timestamptz NOT NULL DEFAULT now()
            )
        """)
        db.execute("""CREATE INDEX IF NOT EXISTS bv_results_by_owner
                      ON bv_batch_results(user_id, finished_at DESC, job_id DESC)""")


class Credentials(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    username: str = Field(max_length=64)
    password: SecretStr = Field(min_length=12, max_length=128)

    @field_validator("username")
    @classmethod
    def normalize(cls, value):
        value = value.strip().lower()
        if not re.fullmatch(r"[a-z0-9][a-z0-9_.@-]{2,63}", value):
            raise ValueError("Invalid username")
        return value


def initialize():
    migrate()
    with connect() as db:
        db.execute("SELECT pg_advisory_xact_lock(48299301)")
        if db.execute("SELECT id FROM bv_users WHERE is_admin AND status='approved'").fetchone():
            return
        try:
            user = Credentials(
                username=os.getenv("ADMIN_USERNAME", ""), password=os.getenv("ADMIN_PASSWORD", "")
            )
        except ValueError:
            raise RuntimeError("Set valid ADMIN_USERNAME and ADMIN_PASSWORD for initial setup") from None
        # Never promote an existing applicant or reset a password on restart.
        db.execute(
            """INSERT INTO bv_users (username, password_hash, is_admin, status)
                      VALUES (%s, %s, true, 'approved')""",
            (user.username, hasher.hash(user.password.get_secret_value())),
        )


def digest(token):
    return hashlib.sha256(token.encode()).hexdigest()


def record_error(user_id, stage, detail, *, job_id=None, csv_name=None, current_filename=None):
    """Only pass application-authored messages, never request bodies or raw exceptions."""
    try:
        with connect() as db:
            if (
                stage == "網頁選檔"
                and db.execute(
                    """SELECT 1 FROM bv_error_log WHERE user_id=%s AND stage=%s AND detail=%s
                   AND logged_at>now()-interval '1 minute' LIMIT 1""",
                    (user_id, stage, detail),
                ).fetchone()
            ):
                return
            db.execute(
                """INSERT INTO bv_error_log(user_id, stage, detail, job_id, csv_name, current_filename)
                   VALUES (%s, %s, %s, %s, %s, %s)""",
                (user_id, stage, detail[:500], job_id, csv_name, (current_filename or "")[:200]),
            )
            db.execute("""DELETE FROM bv_error_log WHERE id <= (
                SELECT id FROM bv_error_log ORDER BY id DESC OFFSET 500 LIMIT 1
            )""")
    except psycopg.Error:
        logging.getLogger(__name__).error("Could not persist error at %s (job %s)", stage, job_id)


def monitor_data():
    with connect() as db:
        online = db.execute("""
            SELECT u.username, max(s.last_seen_at) AS last_seen FROM bv_sessions s
            JOIN bv_users u ON u.id=s.user_id
            WHERE s.expires_at>now() AND u.status='approved'
              AND s.last_seen_at>now()-interval '90 seconds'
            GROUP BY u.username ORDER BY u.username
        """).fetchall()
        errors = db.execute("""
            SELECT e.logged_at, u.username, e.job_id, e.csv_name, e.current_filename, e.stage, e.detail
            FROM bv_error_log e LEFT JOIN bv_users u ON u.id=e.user_id
            ORDER BY e.id DESC LIMIT 50
        """).fetchall()
        recent = db.execute("""
            SELECT u.username, r.csv_name, r.total, r.finished_at
            FROM bv_batch_results r JOIN bv_users u ON u.id=r.user_id
            ORDER BY r.finished_at DESC LIMIT 10
        """).fetchall()
    return {"online": online, "errors": errors, "recent": recent}


def session_user(token):
    if not token:
        return None
    with connect() as db:
        user = db.execute(
            """
            SELECT u.id, u.username, u.is_admin,
                   (s.last_seen_at IS NULL OR s.last_seen_at < now()-interval '15 seconds') AS refresh
            FROM bv_sessions s
            JOIN bv_users u ON s.user_id=u.id
            WHERE s.digest=%s AND s.expires_at>now() AND u.status='approved'
        """,
            (digest(token),),
        ).fetchone()
        if user and user.pop("refresh"):
            db.execute("UPDATE bv_sessions SET last_seen_at=now() WHERE digest=%s", (digest(token),))
        return user


async def access_control(request: Request, call_next):
    path = request.url.path
    if request.method not in ("GET", "HEAD"):
        # Same-origin JS or an explicit API client. Do not enable cross-origin CORS.
        if request.headers.get("x-bv-request") != "1":
            return JSONResponse({"detail": "請從本站送出請求。"}, 403)
        length = request.headers.get("content-length", "0" if request.method == "DELETE" else "")
        limit = 32 * 1024**2 if path.startswith("/v1/batch/") else 16384
        if (
            not length.isdecimal()
            or len(length) > 10
            or int(length) > limit
            or "transfer-encoding" in request.headers
        ):
            return JSONResponse({"detail": "請確認檔案大小與 Content-Length。"}, 413)

    if path not in ("/healthz", "/auth/login", "/auth/register"):
        try:
            request.state.user = await run_in_threadpool(session_user, request.cookies.get(COOKIE))
        except psycopg.Error:
            return JSONResponse({"detail": "資料庫暫時無法使用。"}, 503)
        if not request.state.user and path != "/":
            return JSONResponse({"detail": "請先登入。"}, 401)
        if path.startswith("/admin/") and not request.state.user["is_admin"]:
            return JSONResponse({"detail": "需要管理員權限。"}, 403)
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


def throttle(username):
    # Single worker. Bound both the total cost and attempts per account.
    now = time.monotonic()
    while attempts and attempts[0][0] <= now - 60:
        attempts.popleft()
    if len(attempts) >= 60 or sum(name == username for _, name in attempts) >= 8:
        raise HTTPException(429, "嘗試次數過多，請一分鐘後再試。")
    attempts.append((now, username))


@router.post("/auth/register", status_code=201)
def register(data: Credentials):
    with auth_lock, connect() as db:
        throttle(data.username)
        row = db.execute(
            """INSERT INTO bv_users (username, password_hash)
                            VALUES (%s, %s) ON CONFLICT DO NOTHING RETURNING id""",
            (data.username, hasher.hash(data.password.get_secret_value())),
        ).fetchone()
        if not row:
            raise HTTPException(409, "這個帳號已有人使用。")
    return {"status": "pending"}


@router.post("/auth/login")
def login(data: Credentials, response: Response):
    with auth_lock, connect() as db:
        throttle(data.username)
        user = db.execute(
            "SELECT * FROM bv_users WHERE username=%s FOR UPDATE", (data.username,)
        ).fetchone()
        try:
            if not user or not hasher.verify(user["password_hash"], data.password.get_secret_value()):
                raise HTTPException(401, "帳號或密碼錯誤。")
        except VerifyMismatchError:
            raise HTTPException(401, "帳號或密碼錯誤。") from None
        if user["status"] != "approved":
            raise HTTPException(403, "帳號尚待審核。" if user["status"] == "pending" else "帳號已停用。")
        token = secrets.token_urlsafe(32)
        db.execute("DELETE FROM bv_sessions WHERE expires_at<=now()")
        db.execute(
            """INSERT INTO bv_sessions(digest, user_id, expires_at, last_seen_at)
               VALUES (%s, %s, now()+make_interval(secs => %s), now())""",
            (digest(token), user["id"], SESSION_SECONDS),
        )
    response.set_cookie(
        COOKIE, token, max_age=SESSION_SECONDS, secure=True, httponly=True, samesite="lax", path="/"
    )
    return {"username": user["username"]}


@router.post("/auth/logout")
def logout(request: Request, response: Response):
    with connect() as db:
        db.execute("DELETE FROM bv_sessions WHERE digest=%s", (digest(request.cookies[COOKIE]),))
    response.delete_cookie(COOKIE, secure=True, httponly=True)
    return {"ok": True}


@router.get("/auth/me")
def me(request: Request):
    return request.state.user


@router.get("/admin/users")
def users(request: Request):
    if not request.state.user["is_admin"]:
        raise HTTPException(403)
    with connect() as db:
        return db.execute("""SELECT id, username, status, created_at FROM bv_users
                            WHERE NOT is_admin ORDER BY (status='pending') DESC, id DESC""").fetchall()


class Decision(BaseModel):
    status: Literal["approved", "disabled"]


@router.post("/admin/users/{user_id}")
def review(request: Request, user_id: int, decision: Decision):
    if not request.state.user["is_admin"]:
        raise HTTPException(403)
    with connect() as db:
        row = db.execute(
            """UPDATE bv_users SET status=%s WHERE id=%s AND NOT is_admin
                            RETURNING id, status""",
            (decision.status, user_id),
        ).fetchone()
        if not row:
            raise HTTPException(404, "找不到可審核的帳號。")
        if decision.status == "disabled":
            db.execute("DELETE FROM bv_sessions WHERE user_id=%s", (user_id,))
    return row


@router.get("/healthz")
def health():
    with connect() as db:
        db.execute("SELECT 1 FROM bv_users LIMIT 1")
    return {"ok": True}


if __name__ == "__main__":
    if sys.argv[1:] != ["migrate"]:
        raise SystemExit("Usage: python -m accounts migrate")
    migrate()
