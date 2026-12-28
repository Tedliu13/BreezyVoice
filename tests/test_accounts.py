"""Integration tests use a fresh schema in an explicitly selected disposable DB."""

import codecs
import csv
import os
import secrets
import tempfile
import threading
import time
import unittest
import wave
import zipfile
from importlib.util import find_spec
from io import BytesIO, StringIO
from pathlib import Path
from unittest.mock import patch

import psycopg
from fastapi.testclient import TestClient

import accounts
import api


def silent_wav(frames, rate=16000, channels=1):
    output = BytesIO()
    with wave.open(output, "wb") as audio:
        audio.setnchannels(channels)
        audio.setsampwidth(2)
        audio.setframerate(rate)
        audio.writeframes(bytes(frames * 2 * channels))
    return output.getvalue()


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
            "/admin/monitor",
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
        text = "臺" * 499 + "𠮷"
        records = "\ufeffname,content\r\n" + '2,"雨, ""風""\r\n晴"\r\n' * 99 + "3,  \r\n4," + text
        rows = api.parse_batch_rows(records.encode())
        self.assertEqual(len(rows), 100)
        self.assertEqual(rows[-1]["text"], text)
        for payload, message in [
            (records + "\r\n5,再見", "100 筆"),
            ("text\n略\n" + text + "。", "第 2 筆資料有 501 字"),
            ("text\n" + "字" * 140000, "500 字"),
            ('text\n"未結束', "無法解析"),
        ]:
            with self.assertRaises(api.HTTPException) as err:
                api.parse_batch_rows(payload.encode())
            self.assertEqual(err.exception.status_code, 400)
            self.assertIn(message, err.exception.detail)

    @unittest.skipUnless(find_spec("torchaudio"), "requires audio dependencies")
    def test_reference_duration_uses_source_frames(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.wav"
            for rate, channels in [(16000, 1), (44100, 2)]:
                path.write_bytes(silent_wav(30 * rate, rate, channels))
                self.assertEqual(tuple(api.load_wav(str(path), 16000).shape), (1, 480000))
                path.write_bytes(silent_wav(30 * rate + 1, rate, channels))
                with self.assertRaises(api.HTTPException) as err:
                    api.load_wav(str(path), 16000)
                self.assertIn("30 秒", err.exception.detail)
                self.assertIn("5～10 秒", err.exception.detail)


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

    def test_batch_csv_rejected_before_model_and_job(self):
        c = self.client
        c.post("/auth/login", json=self.admin)
        before = api.app.state.usage_count
        with (
            patch.object(api, "ensure_runtime") as runtime,
            patch.object(api, "read_prompt_audio") as decode,
            patch.object(api, "create_batch_job") as create,
        ):
            for url in ["/v1/batch/jobs", "/v1/batch/speech"]:
                for csv_text, detail in [
                    ("text\n" + "天\n" * 101, "100 筆"),
                    ("text\n晴\n" + "雨" * 501, "第 2 筆資料有 501 字"),
                ]:
                    response = c.post(
                        url,
                        data={"voice_id": "male-1"},
                        files={"batch_csv": ("batch.csv", csv_text.encode())},
                    )
                    self.assertEqual(response.status_code, 400)
                    self.assertIn(detail, response.json()["detail"])
            runtime.assert_not_called()
            decode.assert_not_called()
            create.assert_not_called()
        self.assertEqual(api.app.state.active_users, 0)
        self.assertEqual(api.app.state.usage_count, before)

    @unittest.skipUnless(find_spec("torchaudio"), "requires audio dependencies")
    def test_batch_upload_rejected_before_model_and_job(self):
        c = self.client
        c.post("/auth/login", json=self.admin)
        before = api.app.state.usage_count
        with (
            patch.object(api, "ensure_runtime") as runtime,
            patch.object(api, "create_batch_job") as create,
        ):
            for url in ["/v1/batch/jobs", "/v1/batch/speech"]:
                for audio, detail in [(silent_wav(480001), "30 秒"), (b"invalid", "無法讀取")]:
                    response = c.post(
                        url,
                        data={"speaker_prompt_text_transcription": "test"},
                        files={
                            "batch_csv": ("batch.csv", b"text\ntest"),
                            "speaker_prompt_audio": ("prompt.wav", audio),
                        },
                    )
                    self.assertEqual(response.status_code, 400)
                    self.assertIn(detail, response.json()["detail"])
                    self.assertIn("5～10 秒", response.json()["detail"])
            runtime.assert_not_called()
            create.assert_not_called()
        self.assertEqual(api.app.state.active_users, 0)
        self.assertEqual(api.app.state.usage_count, before)

    @unittest.skipUnless(find_spec("torchaudio"), "requires audio dependencies")
    def test_single_default_prompt_is_checked_before_inference(self):
        c = self.client
        c.post("/auth/login", json=self.admin)
        with tempfile.TemporaryDirectory() as directory, patch.object(api, "ensure_runtime") as runtime:
            path = Path(directory) / "long.wav"
            path.write_bytes(silent_wav(480001))
            with patch.object(api.app.state.settings, "speaker_prompt_audio_path", str(path)):
                response = c.post("/v1/audio/speech", json={"input": "早安"})
            self.assertEqual(response.status_code, 400)
            self.assertIn("5～10 秒", response.json()["detail"])
            runtime.assert_not_called()

    def test_queue_isolation_monitor_and_logout(self):
        admin = self.client
        admin.post("/auth/login", json=self.admin)
        other = TestClient(api.app, base_url="https://testserver", headers={"X-BV-Request": "1"})
        self.addCleanup(other.close)
        credentials = {"username": "queue-user", "password": secrets.token_urlsafe(18)}
        other.post("/auth/register", json=credentials)
        uid = next(u["id"] for u in admin.get("/admin/users").json() if u["username"] == "queue-user")
        admin.post(f"/admin/users/{uid}", json={"status": "approved"})
        other.post("/auth/login", json=credentials)
        self.assertEqual(other.get("/admin/monitor").status_code, 403)
        self.assertEqual(other.post("/v1/batch/file-issue", json={"code": "rows"}).status_code, 200)
        self.assertEqual(
            other.post("/v1/batch/file-issue", json={"code": "private-data"}).status_code, 422
        )
        started, release = threading.Event(), threading.Event()
        calls = []

        def synth(model, audio, prompt, text, converter):
            calls.append(text)
            if len(calls) == 1:
                started.set()
                if not release.wait(12):
                    raise TimeoutError
            return b"wav"

        def submit(client, name, content):
            return client.post(
                "/v1/batch/jobs",
                data={"voice_id": "female-2"},
                files={"batch_csv": (name, ("filename,text\nclip," + content).encode())},
            )

        with (
            patch.object(api, "ensure_runtime"),
            patch.object(api, "load_wav"),
            patch.object(api, "to_bopomofo"),
            patch.object(api, "synthesize_wav_bytes", side_effect=synth),
            patch.object(api.app.state.settings, "batch_queue_limit", 2),
        ):
            api.app.state.cosyvoice = api.app.state.bopomofo_converter = None
            try:
                first = submit(admin, "first.csv", "private-text-one").json()
                self.assertTrue(started.wait(3))
                second = submit(other, "second.csv", "private-text-two").json()
                third = submit(admin, "third.csv", "private-text-three").json()
                self.assertEqual((second["queue_position"], third["queue_position"]), (1, 2))
                self.assertEqual(submit(other, "overflow.csv", "more").status_code, 429)
                self.assertEqual(other.post("/v1/audio/speech", json={"input": "sync"}).status_code, 429)
                self.assertEqual(calls, ["private-text-one"])
                mine = other.get("/v1/runtime/status").json()
                self.assertEqual((mine["active_users"], mine["waiting"]), (1, 2))
                self.assertEqual([j["csv_name"] for j in mine["my_jobs"]], ["second.csv"])
                self.assertEqual(other.get("/v1/batch/jobs/" + first["job_id"]).status_code, 404)
                report = admin.get("/admin/monitor").json()
                self.assertIn("queue-user", [u["username"] for u in report["online"]])
                self.assertEqual(
                    [j["csv_name"] for j in report["jobs"]], ["first.csv", "second.csv", "third.csv"]
                )
                self.assertEqual(report["jobs"][0]["current_filename"], "clip.wav")
                self.assertEqual(report["jobs"][1]["username"], "queue-user")
                self.assertNotIn("private-text", str(report))
                self.assertNotIn(credentials["password"], str(report))
                self.assertTrue(any(e["stage"] == "網頁選檔" for e in report["errors"]))
                self.assertEqual(other.post("/auth/logout").status_code, 200)
                self.assertNotIn(
                    "queue-user", [u["username"] for u in admin.get("/admin/monitor").json()["online"]]
                )
            finally:
                release.set()
                self.wait_until_idle()
        self.assertEqual(calls, ["private-text-one", "private-text-two", "private-text-three"])
        other.post("/auth/login", json=credentials)
        path = "/v1/batch/jobs/" + second["job_id"]
        self.assertEqual(other.get(path).json()["status"], "completed")
        self.assertEqual(admin.get(path + "/download").status_code, 404)
        self.assertEqual(other.get(path + "/download").status_code, 200)
        self.assertEqual(other.delete(path).status_code, 200)
        for job in (first, third):
            self.assertEqual(admin.delete("/v1/batch/jobs/" + job["job_id"]).status_code, 200)

    def wait_until_idle(self):
        for _ in range(300):
            if not api.app.state.active_users:
                break
            time.sleep(0.02)
        self.assertFalse(api.app.state.active_users)
        self.assertFalse(api.app.state.pending)

    def test_failed_job_releases_queue_and_logs_safe_details(self):
        c = self.client
        c.post("/auth/login", json=self.admin)
        with (
            patch.object(api, "ensure_runtime"),
            patch.object(api, "load_wav"),
            patch.object(api, "to_bopomofo"),
            patch.object(
                api, "synthesize_wav_bytes", side_effect=[RuntimeError("sensitive-content"), b"ok"]
            ),
            self.assertLogs("api", level="ERROR"),
        ):
            api.app.state.cosyvoice = api.app.state.bopomofo_converter = None
            api.begin_usage(api.app)
            try:
                jobs = [
                    c.post(
                        "/v1/batch/jobs",
                        data={"voice_id": "male-1"},
                        files={"batch_csv": (name, b"filename,text\npart,sensitive-content")},
                    ).json()
                    for name in ["bad.csv", "after.csv"]
                ]
                self.assertEqual([j["queue_position"] for j in jobs], [1, 2])
            finally:
                api.end_usage(api.app)
            self.wait_until_idle()
        failed = "/v1/batch/jobs/" + jobs[0]["job_id"]
        result = "/v1/batch/jobs/" + jobs[1]["job_id"]
        self.assertEqual(c.get(failed).json()["status"], "failed")
        self.assertEqual(c.get(result).json()["status"], "completed")
        accounts.migrate()
        report = c.get("/admin/monitor").json()
        self.assertNotIn("sensitive-content", str(report))
        log = next(e for e in report["errors"] if e["job_id"] == jobs[0]["job_id"])
        self.assertEqual(
            (log["csv_name"], log["current_filename"], log["stage"]), ("bad.csv", "part.wav", "合成音檔")
        )
        self.assertIn("RuntimeError", log["detail"])
        self.assertEqual(report["recent"][0]["csv_name"], "after.csv")
        c.delete(result)
        api.set_job_state(jobs[0]["job_id"], failed_at=0)
        api.forget_failed_jobs()

    def test_busy_and_failure_recovery(self):
        c = self.client
        c.post("/auth/login", json=self.admin)
        with (
            patch.object(api, "load_wav"),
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
            self.assertFalse(any("prompt" in field for field in api.JOB_STORE.get(key, {})))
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
