"""Integration tests use a fresh schema in an explicitly selected disposable DB."""

import codecs
import csv
import os
import secrets
import tempfile
import time
import unittest
import wave
import zipfile
from io import BytesIO, StringIO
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
            "/v1/voices",
            "/v1/voices/male-1/audio",
            "/v1/runtime/status",
            "/admin/users",
            "/auth/me",
            "/v1/batch/csv-sample.csv",
            "/v1/batch/jobs",
            "/v1/batch/jobs/test",
            "/v1/batch/jobs/test/download",
            "/docs",
            "/openapi.json",
        ]:
            self.assertEqual(client.get(path, headers={"Authorization": "Bearer old"}).status_code, 401)
        for path in ["/v1/audio/speech", "/v1/batch/speech", "/v1/batch/jobs", "/admin/users/1"]:
            self.assertEqual(client.post(path, headers={"X-BV-Request": "1"}).status_code, 401)
        self.assertEqual(client.post("/auth/login").status_code, 403)
        self.assertEqual(
            client.delete("/v1/batch/jobs/test", headers={"X-BV-Request": "1"}).status_code, 401
        )
        self.assertEqual(client.delete("/v1/batch/jobs/test").status_code, 403)

    def test_builtin_voice_files(self):
        expected = {f"{gender}-{n}" for gender in ("male", "female") for n in range(1, 4)}
        self.assertEqual(set(api.VOICES), expected)
        for key, voice in api.VOICES.items():
            self.assertTrue(voice["transcript"].strip())
            with wave.open(str(api.VOICE_DIR / f"{key}.wav")) as audio:
                self.assertEqual(
                    (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()), (16000, 1, 2)
                )
                self.assertTrue(5 < audio.getnframes() / 16000 < 30)

    def test_manifest_escapes_text_and_preserves_newlines(self):
        rows = api.parse_batch_rows('text\r\n"氣溫, ""偏低""\r\n請保暖"\r\n'.encode())
        output = BytesIO()
        with zipfile.ZipFile(output, "w") as archive:
            api.write_manifest(archive, rows)
        with zipfile.ZipFile(output) as archive:
            raw = archive.read("manifest.csv")
        self.assertTrue(raw.startswith(codecs.BOM_UTF8 + b"filename,text\r\n"))
        parsed = list(csv.DictReader(StringIO(raw.decode("utf-8-sig"), newline="")))
        self.assertEqual(parsed, [{"filename": "row-001.wav", "text": '氣溫, "偏低"\r\n請保暖'}])

    def test_batch_limits(self):
        for payload in ["text\n" + "x\n" * 101, "text\n" + "z" * 501]:
            with self.assertRaises(api.HTTPException):
                api.parse_batch_rows(payload.encode())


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

    def test_download_sample_and_export_sync_manifest(self):
        c = self.client
        c.post("/auth/login", json=self.admin)
        sample = c.get("/v1/batch/csv-sample.csv")
        self.assertEqual(sample.status_code, 200)
        self.assertIn('attachment; filename="csv-sample.csv"', sample.headers["content-disposition"])
        self.assertEqual(sample.content, (api.WEB_DIR / "csv-sample.csv").read_bytes())
        rows = api.parse_batch_rows(sample.content)
        self.assertEqual(len(rows), 3)
        with (
            patch.object(api, "ensure_runtime"),
            patch.object(api, "load_wav"),
            patch.object(api, "to_bopomofo"),
            patch.object(api, "synthesize_wav_bytes", return_value=b"mock"),
        ):
            api.app.state.cosyvoice = api.app.state.bopomofo_converter = None
            response = c.post(
                "/v1/batch/speech",
                data={"speaker_prompt_text_transcription": "hello"},
                files={
                    "batch_csv": ("csv-sample.csv", sample.content),
                    "speaker_prompt_audio": ("test.wav", b"test"),
                },
            )
        self.assertEqual(response.status_code, 200)
        with zipfile.ZipFile(BytesIO(response.content)) as archive:
            raw = archive.read("manifest.csv")
        self.assertTrue(raw.startswith(codecs.BOM_UTF8))
        self.assertEqual(
            [r["text"] for r in csv.DictReader(StringIO(raw.decode("utf-8-sig")))],
            [r["text"] for r in rows],
        )

    def test_builtin_voices_and_prompt_selection(self):
        c = self.client
        c.post("/auth/login", json=self.admin)
        voices = c.get("/v1/voices").json()
        self.assertEqual(len(voices), 6)
        for item in voices:
            self.assertEqual(set(item), {"id", "label", "transcript"})
            wav = c.get(f"/v1/voices/{item['id']}/audio")
            self.assertEqual(wav.headers["content-type"], "audio/wav")
            self.assertEqual(wav.content, (api.VOICE_DIR / (item["id"] + ".wav")).read_bytes())
        key = "female-2"
        expected = (api.VOICE_DIR / (key + ".wav")).read_bytes()
        text = api.VOICES[key]["transcript"]
        files = {"batch_csv": ("test.csv", "text\n臺灣天氣".encode())}
        with (
            patch.object(api, "ensure_runtime"),
            patch.object(api, "load_wav", side_effect=lambda path, rate: Path(path).read_bytes()),
            patch.object(api, "to_bopomofo", side_effect=lambda model, converter, value: value),
            patch.object(api, "synthesize_wav_bytes", return_value=b"mock") as synth,
        ):
            api.app.state.cosyvoice = api.app.state.bopomofo_converter = None
            self.assertEqual(
                c.post("/v1/audio/speech", json={"input": "臺灣天氣", "voice_id": key}).status_code, 200
            )
            self.assertEqual(
                c.post("/v1/batch/speech", files=files, data={"voice_id": key}).status_code, 200
            )
            job = c.post("/v1/batch/jobs", files=files, data={"voice_id": key})
            self.assertEqual(job.status_code, 200)
            for _ in range(200):
                if not api.app.state.active_users:
                    break
                time.sleep(0.02)
            self.assertFalse(api.app.state.active_users)
            self.assertEqual(synth.call_count, 3)
            for call in synth.call_args_list:
                self.assertEqual(call.args[1:3], (expected, text))
            self.assertEqual(c.delete("/v1/batch/jobs/" + job.json()["job_id"]).status_code, 200)
            self.assertEqual(c.get(f"/v1/voices/{key}/audio").content, expected)

    def test_builtin_voice_validation(self):
        c = self.client
        c.post("/auth/login", json=self.admin)
        files = {"batch_csv": ("test.csv", b"text\ntest")}
        for url in ["/v1/batch/jobs", "/v1/batch/speech"]:
            self.assertEqual(c.post(url, files=files).status_code, 400)
            self.assertEqual(
                c.post(url, files=files, data={"voice_id": "../../data/example"}).status_code, 404
            )
            data = {"voice_id": "male-1", "speaker_prompt_text_transcription": "override"}
            self.assertEqual(c.post(url, files=files, data=data).status_code, 400)
            mixed = {**files, "speaker_prompt_audio": ("override.wav", b"bad")}
            self.assertEqual(c.post(url, files=mixed, data={"voice_id": "male-1"}).status_code, 400)
        with patch.object(api.app.state.settings, "enable_builtin_voices", False):
            self.assertEqual(c.get("/v1/voices").json(), [])
            self.assertEqual(c.get("/v1/voices/male-1/audio").status_code, 404)
            self.assertEqual(
                c.post("/v1/batch/jobs", files=files, data={"voice_id": "male-1"}).status_code, 404
            )
            self.assertEqual(
                c.post("/v1/audio/speech", json={"input": "test", "voice_id": "male-1"}).status_code, 404
            )

    def test_busy_and_failure_recovery(self):
        c = self.client
        c.post("/auth/login", json=self.admin)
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

    def submit_batch(self, fail=False):
        c = self.client
        with (
            patch.object(api, "ensure_runtime"),
            patch.object(api, "load_wav"),
            patch.object(api, "to_bopomofo"),
            patch.object(
                api,
                "synthesize_wav_bytes",
                return_value=b"mock",
                side_effect=RuntimeError("test") if fail else None,
            ),
        ):
            api.app.state.cosyvoice = api.app.state.bopomofo_converter = None
            job = c.post(
                "/v1/batch/jobs",
                data={"speaker_prompt_text_transcription": "hello"},
                files={
                    "batch_csv": ("合成.csv", "text\n臺灣天氣".encode()),
                    "speaker_prompt_audio": ("test.wav", b"test"),
                },
            )
            self.assertEqual(job.status_code, 200)
            key = job.json()["job_id"]
            for _ in range(200):
                if not api.app.state.active_users:
                    break
                time.sleep(0.02)
            self.assertFalse(api.app.state.active_users)
            self.assertFalse((api.JOB_ROOT / key).exists())
            return key

    def test_preserve_list_download_delete(self):
        c = self.client
        c.post("/auth/login", json=self.admin)
        key = self.submit_batch()
        path = "/v1/batch/jobs/" + key
        archive = api.result_path(api.app, key)
        self.assertTrue(archive.exists())
        with api.JOB_STORE_LOCK:
            self.assertNotIn(key, api.JOB_STORE)
        with accounts.connect() as db:
            db.execute(
                "UPDATE bv_batch_results SET finished_at=now()-interval '7 days' WHERE job_id=%s", (key,)
            )
        api.forget_failed_jobs()
        accounts.migrate()
        c.post("/auth/logout")
        c.post("/auth/login", json=self.admin)
        result = c.get("/v1/batch/jobs").json()["items"][0]
        self.assertEqual(result["job_id"], key)
        self.assertEqual(result["csv_name"], "合成.csv")
        self.assertEqual(result["size_bytes"], archive.stat().st_size)
        self.assertEqual(c.get(path).json()["status"], "completed")
        download = c.get(path + "/download")
        self.assertEqual(archive.read_bytes(), download.content)
        with zipfile.ZipFile(BytesIO(download.content)) as downloaded_zip:
            raw = downloaded_zip.read("manifest.csv")
        self.assertTrue(raw.startswith(codecs.BOM_UTF8))
        self.assertEqual(raw.decode("utf-8-sig"), "filename,text\r\nrow-001.wav,臺灣天氣\r\n")

        other = {"username": "other", "password": secrets.token_urlsafe(18)}
        c.post("/auth/register", json=other)
        uid = next(row["id"] for row in c.get("/admin/users").json() if row["username"] == "other")
        c.post(f"/admin/users/{uid}", json={"status": "approved"})
        c.cookies.clear()
        self.assertEqual(c.post("/auth/login", json=other).status_code, 200)
        self.assertEqual(c.get("/v1/batch/jobs").json()["items"], [])
        self.assertEqual(c.get(path).status_code, 404)
        self.assertEqual(c.get(path + "/download").status_code, 404)
        self.assertEqual(c.delete(path).status_code, 404)
        self.assertTrue(archive.exists())
        c.cookies.clear()
        c.post("/auth/login", json=self.admin)
        with patch.object(Path, "unlink", side_effect=PermissionError):
            self.assertEqual(c.delete(path).status_code, 500)
        self.assertEqual(c.get(path + "/download").status_code, 200)
        self.assertEqual(c.delete(path).status_code, 200)
        self.assertFalse(archive.exists())
        self.assertEqual(c.get(path + "/download").status_code, 404)
        self.assertEqual(c.get(path).status_code, 404)
        self.assertEqual(c.delete(path).status_code, 404)
        self.assertEqual(c.get("/v1/batch/jobs").json()["items"], [])

    def test_incomplete_results_are_not_published(self):
        c = self.client
        c.post("/auth/login", json=self.admin)
        with self.assertLogs("api", level="ERROR"):
            key = self.submit_batch(fail=True)
        path = "/v1/batch/jobs/" + key
        self.assertEqual(c.get(path).json()["status"], "failed")
        self.assertEqual(c.delete(path).status_code, 409)
        self.assertEqual(c.get(path + "/download").status_code, 409)
        self.assertEqual(c.get("/v1/batch/jobs").json()["items"], [])
        self.assertFalse(api.result_path(api.app, key).exists())
        self.assertFalse(api.result_path(api.app, key).with_suffix(".partial").exists())
        api.set_job_state(key, failed_at=0)
        api.forget_failed_jobs()
        self.assertEqual(c.get(path).status_code, 404)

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
