"""Integration tests use a fresh schema in an explicitly selected disposable DB."""

import os
import secrets
import tempfile
import time
import unittest
import zipfile
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import psycopg
from fastapi.testclient import TestClient

import accounts
import api


class BoundaryTests(unittest.TestCase):
    def test_public_surface(self):
        client = TestClient(api.app, base_url="https://testserver")
        self.assertIn("申請註冊", client.get("/").text)
        for path in [
            "/v1/models",
            "/v1/runtime/status",
            "/admin/users",
            "/auth/me",
            "/v1/batch/jobs/test",
            "/v1/batch/jobs/test/download",
            "/docs",
            "/openapi.json",
        ]:
            self.assertEqual(client.get(path, headers={"Authorization": "Bearer old"}).status_code, 401)
        for path in ["/v1/audio/speech", "/v1/batch/speech", "/v1/batch/jobs", "/admin/users/1"]:
            self.assertEqual(client.post(path, headers={"X-BV-Request": "1"}).status_code, 401)
        self.assertEqual(client.post("/auth/login").status_code, 403)

    def test_batch_limits(self):
        for csv in ["text\n" + "x\n" * 101, "text\n" + "z" * 501]:
            with self.assertRaises(api.HTTPException):
                api.parse_batch_rows(csv.encode())


@unittest.skipUnless(os.getenv("BV_TEST_DATABASE_URL"), "requires disposable PostgreSQL")
class AccountTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        schema = "test_bv_" + secrets.token_hex(8)
        url = os.environ["BV_TEST_DATABASE_URL"]
        with psycopg.connect(url) as db:
            db.execute(psycopg.sql.SQL("CREATE SCHEMA {}").format(psycopg.sql.Identifier(schema)))
        cls.admin = {"username": "operator", "password": secrets.token_urlsafe(24)}
        env = patch.dict(
            os.environ,
            DATABASE_URL=url,
            PGOPTIONS="-c search_path=" + schema,
            ADMIN_USERNAME=cls.admin["username"],
            ADMIN_PASSWORD=cls.admin["password"],
            PRELOAD_MODEL="false",
            STATS_FILE_PATH=str(Path(directory.name) / "stats.json"),
        )
        env.start()
        cls.addClassCleanup(env.stop)
        root = patch.object(api, "JOB_ROOT", Path(directory.name) / "jobs")
        root.start()
        cls.addClassCleanup(root.stop)
        with accounts.connect() as db:
            assert db.execute("SELECT current_schema() AS name").fetchone()["name"] == schema
        accounts.migrate()
        accounts.migrate()
        with patch.dict(os.environ, ADMIN_PASSWORD=""), unittest.TestCase().assertRaises(RuntimeError):
            accounts.initialize()
        cls.client = TestClient(api.app, base_url="https://testserver", headers={"X-BV-Request": "1"})
        cls.client.__enter__()
        cls.addClassCleanup(cls.client.__exit__, None, None, None)

    def setUp(self):
        self.client.cookies.clear()
        accounts.attempts.clear()

    def test_registration_and_revocation(self):
        c = self.client
        self.assertEqual(c.get("/healthz").json(), {"ok": True})
        user = {"username": "Applicant", "password": secrets.token_urlsafe(20)}
        bad = c.post("/auth/register", json={**user, "is_admin": True})
        self.assertEqual(bad.status_code, 422)
        self.assertNotIn(user["password"], bad.text)
        self.assertEqual(c.post("/auth/register", json=user).status_code, 201)
        self.assertEqual(
            c.post("/auth/register", json={**user, "username": "applicant"}).status_code, 409
        )
        self.assertEqual(c.post("/auth/login", json=user).status_code, 403)
        with patch.dict(os.environ, ADMIN_PASSWORD=secrets.token_urlsafe(20)):
            accounts.initialize()
        login = c.post("/auth/login", json=self.admin)
        self.assertEqual(login.status_code, 200)
        for attr in ("Secure", "HttpOnly", "SameSite=lax"):
            self.assertIn(attr, login.headers["set-cookie"])
        admin_cookie = c.cookies[accounts.COOKIE]
        uid = next(row["id"] for row in c.get("/admin/users").json() if row["username"] == "applicant")
        path = f"/admin/users/{uid}"
        self.assertEqual(c.post(path, json={"status": "approved"}).status_code, 200)
        c.cookies.clear()
        self.assertEqual(c.post("/auth/login", json=user).status_code, 200)
        cookie = c.cookies[accounts.COOKIE]
        self.assertIn("batch-form", c.get("/").text)
        self.assertEqual(c.get("/admin/users").status_code, 403)
        self.assertEqual(c.post(path, json={"status": "approved"}).status_code, 403)
        self.assertEqual(c.get("/v1/models").status_code, 200)
        c.cookies.clear()
        c.cookies.set(accounts.COOKIE, admin_cookie)
        self.assertEqual(c.post(path, json={"status": "disabled"}).status_code, 200)
        self.assertIsNone(accounts.session_user(cookie))
        self.assertEqual(c.post("/auth/logout").status_code, 200)
        self.assertIsNone(accounts.session_user(admin_cookie))
        self.assertEqual(c.post("/auth/login", json=user).status_code, 403)

    def test_job_isolation_and_failure_recovery(self):
        c = self.client
        c.post("/auth/login", json=self.admin)
        owner = c.get("/auth/me").json()["id"]
        with (
            patch.object(api, "ensure_runtime", side_effect=RuntimeError("test")),
            self.assertRaises(RuntimeError),
        ):
            c.post("/v1/audio/speech", json={"input": "test"})
        self.assertEqual(api.app.state.active_users, 0)
        api.begin_usage(api.app)
        try:
            self.assertEqual(c.post("/v1/audio/speech", json={"input": "test"}).status_code, 429)
        finally:
            api.end_usage(api.app)
        with (
            patch.object(api, "ensure_runtime"),
            patch.object(api, "load_wav"),
            patch.object(api, "to_bopomofo"),
            patch.object(api, "synthesize_wav_bytes", return_value=b"mock"),
        ):
            api.app.state.cosyvoice = api.app.state.bopomofo_converter = None
            job = c.post(
                "/v1/batch/jobs",
                data={"speaker_prompt_text_transcription": "hello"},
                files={
                    "batch_csv": ("test.csv", b"text\nhello"),
                    "speaker_prompt_audio": ("test.wav", b"test"),
                },
            )
            self.assertEqual(job.status_code, 200)
            key = job.json()["job_id"]
            path = "/v1/batch/jobs/" + key
            for _ in range(100):
                if "expires" in api.get_job(key, owner):
                    break
                time.sleep(0.02)
            self.assertEqual(c.get(path).json()["status"], "completed")
            archive = c.get(path + "/download")
            self.assertIn("manifest.csv", zipfile.ZipFile(BytesIO(archive.content)).namelist())
            api.set_job_state(key, owner=owner + 1)
            self.assertEqual(c.get(path).status_code, 404)
            self.assertEqual(c.get(path + "/download").status_code, 404)
            api.set_job_state(key, expires=0)
            api.expire_jobs()
            self.assertFalse((api.JOB_ROOT / key).exists())

    def test_password_and_request_limits(self):
        c = self.client
        wrong = {**self.admin, "password": secrets.token_urlsafe(24)}
        self.assertEqual(c.post("/auth/login", json=wrong).status_code, 401)
        self.assertEqual(c.post("/auth/register", content=b"x" * 17000).status_code, 413)
        self.assertEqual(c.get("/v1/runtime/status").status_code, 401)

    def test_session_expiry_and_rate_limit(self):
        c = self.client
        c.post("/auth/login", json=self.admin)
        with accounts.connect() as db:
            db.execute(
                "UPDATE bv_sessions SET expires_at=now() WHERE digest=%s",
                (accounts.digest(c.cookies[accounts.COOKIE]),),
            )
        self.assertEqual(c.get("/auth/me").status_code, 401)
        for _ in range(9):
            result = c.post("/auth/login", json={**self.admin, "username": "unknown"})
        self.assertEqual(result.status_code, 429)
