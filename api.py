from __future__ import annotations

# OpenAI API Spec. Reference: https://platform.openai.com/docs/api-reference/audio/createSpeech
import csv
import json
import logging
import os
import re
import shutil
import tempfile
import threading
import time
import uuid
import zipfile
from collections import deque
from contextlib import asynccontextmanager
from io import BytesIO, StringIO
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from fastapi import (
    APIRouter,
    Depends,
    FastAPI,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
    status,
)
from fastapi.exception_handlers import http_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException

import accounts

if TYPE_CHECKING:
    from g2pw import G2PWConverter

    from single_inference import CustomCosyVoice


MAX_PROMPT_SECONDS = 30
MAX_BATCH_ROWS = 100
MAX_TEXT_LENGTH = 500
PROMPT_ADVICE = "建議使用 5～10 秒的清晰單人錄音。"


def load_wav(path: str, rate: int):
    from cosyvoice.utils.file_utils import AudioTooLong
    from cosyvoice.utils.file_utils import load_wav as load

    try:
        return load(path, rate, max_seconds=MAX_PROMPT_SECONDS)
    except AudioTooLong:
        raise HTTPException(400, f"參考音檔超過 {MAX_PROMPT_SECONDS} 秒，請縮短後重新上傳。{PROMPT_ADVICE}") from None
    except (RuntimeError, ValueError, OSError, AssertionError):
        raise HTTPException(400, f"無法讀取參考音檔，請確認檔案完整，取樣率至少為 16 kHz。{PROMPT_ADVICE}") from None


class Settings(BaseSettings):
    batch_queue_limit: int = Field(default=10, ge=1, le=50)
    enable_builtin_voices: bool = True
    model_path: str = Field(
        default="MediaTek-Research/BreezyVoice",
        description="Specifies the model used for speech synthesis.",
    )
    speaker_prompt_audio_path: str = Field(
        default="./data/example.wav",
        description="Specifies the path to the prompt speech audio file of the speaker.",
    )
    speaker_prompt_text_transcription: str = Field(
        default="在密碼學中，加密是將明文資訊改變為難以讀取的密文內容，使之不可讀的方法。只有擁有解密方法的對象，經由解密過程，才能將密文還原為正常可讀的內容。",
        description="Specifies the transcription of the speaker prompt audio.",
    )
    preload_model: bool = Field(
        default=False,
        description="Whether to preload the TTS model during application startup.",
    )
    idle_unload_seconds: int = Field(
        default=600,
        description="Unload the TTS runtime after this many idle seconds. Set 0 to disable.",
    )
    stats_file_path: str = Field(
        default="./state/breezyvoice-stats.json",
        description="Path to the persistent stats file. Put this on a mounted volume if you want counters to survive restarts.",
    )


class SpeechRequest(BaseModel):
    model: str = ""
    voice_id: str = Field(default="", max_length=32)
    input: str = Field(min_length=1, max_length=MAX_TEXT_LENGTH,
        description="The content that will be synthesized into speech. You can include phonetic symbols if needed, though they should be used sparingly.",
        examples=["今天天氣真好"],
    )
    response_format: str = ""
    speed: float = 1.0


class BatchJobResponse(BaseModel):
    job_id: str
    status: str
    completed: int
    total: int
    queue_position: int = 0
    csv_name: str = ""
    current: int = 0
    current_filename: str | None = None
    download_url: str | None = None
    error: str | None = None


class RuntimeStatusResponse(BaseModel):
    model_status: str
    active_users: int
    waiting: int
    my_jobs: list[BatchJobResponse]
    usage_count: int
    converted_files_count: int


def normalize_text(cosyvoice: CustomCosyVoice, text: str) -> str:
    return cosyvoice.frontend.text_normalize_new(text.strip(), split=False)


def to_bopomofo(cosyvoice: CustomCosyVoice, bopomofo_converter: G2PWConverter, text: str) -> str:
    from utils.utterance import get_bopomofo_rare
    normalized_text = normalize_text(cosyvoice, text)
    return get_bopomofo_rare(normalized_text, bopomofo_converter)


def sanitize_filename(filename: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", filename.strip())
    cleaned = cleaned.strip("._")
    return cleaned or "output"


def read_prompt_audio(upload: UploadFile | Path) -> object:
    if isinstance(upload, Path):
        return load_wav(str(upload), 16000)
    try:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prompt"
            with path.open("wb") as temp_file:
                shutil.copyfileobj(upload.file, temp_file)
            return load_wav(str(path), 16000)
    except OSError:
        raise HTTPException(507, "無法暫存參考音檔，請稍後再試。") from None


def synthesize_wav_bytes(
    cosyvoice: CustomCosyVoice,
    prompt_speech_16k,
    prompt_text_bopomo: str,
    content_to_synthesize: str,
    bopomofo_converter: G2PWConverter,
) -> bytes:
    content_to_synthesize_bopomo = to_bopomofo(
        cosyvoice, bopomofo_converter, content_to_synthesize
    )
    output = cosyvoice.inference_zero_shot_no_normalize(
        content_to_synthesize_bopomo,
        prompt_text_bopomo,
        prompt_speech_16k,
    )
    import torchaudio

    from utils.utterance import SAMPLE_RATE

    audio_buffer = BytesIO()
    torchaudio.save(audio_buffer, output["tts_speech"], SAMPLE_RATE, format="wav")
    return audio_buffer.getvalue()


def write_manifest(archive: zipfile.ZipFile, rows: list[dict[str, str]]) -> None:
    # Excel uses the BOM to detect UTF-8 when opening a CSV directly.
    manifest = StringIO(newline="")
    writer = csv.writer(manifest)
    writer.writerow(("filename", "text"))
    writer.writerows((f"{row['filename']}.wav", row["text"]) for row in rows)
    archive.writestr("manifest.csv", manifest.getvalue().encode("utf-8-sig"))


def parse_batch_rows(csv_bytes: bytes) -> list[dict[str, str]]:
    try:
        decoded = csv_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="請將 CSV 另存為 UTF-8 格式。",
        ) from exc

    try:
        return _parse_batch_records(csv.DictReader(StringIO(decoded, newline=""), strict=True))
    except csv.Error:
        raise HTTPException(400, f"無法解析 CSV，請檢查引號與欄位長度。每段最多 {MAX_TEXT_LENGTH} 字。") from None


def _parse_batch_records(reader: csv.DictReader) -> list[dict[str, str]]:
    if not reader.fieldnames:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="CSV 缺少標題列。",
        )

    field_lookup = {field.strip().lower(): field for field in reader.fieldnames if field}
    text_field = None
    for candidate in ("text", "content_to_synthesize", "content", "input"):
        if candidate in field_lookup:
            text_field = field_lookup[candidate]
            break
    if text_field is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="找不到合成文字欄位，請使用 CSV 範例中的 text 欄。",
        )

    filename_field = None
    for candidate in ("filename", "output_audio_filename", "output_filename", "id", "name"):
        if candidate in field_lookup:
            filename_field = field_lookup[candidate]
            break

    rows: list[dict[str, str]] = []
    for index, row in enumerate(reader, start=1):
        text = (row.get(text_field) or "").strip()
        if not text:
            continue
        if len(rows) >= MAX_BATCH_ROWS:
            raise HTTPException(400, f"批次超過 {MAX_BATCH_ROWS} 筆，請分成多個 CSV 再送出。")
        if len(text) > MAX_TEXT_LENGTH:
            raise HTTPException(
                400, f"CSV 第 {index} 筆資料有 {len(text)} 字，每段最多 {MAX_TEXT_LENGTH} 字。請縮短或分段後再送出。"
            )
        if filename_field:
            filename = sanitize_filename(row.get(filename_field) or f"row-{index:03d}")
        else:
            filename = f"row-{index:03d}"
        rows.append({"filename": filename, "text": text})

    if not rows:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="CSV 沒有可合成的文字。",
        )
    return rows


def create_bopomofo_converter() -> G2PWConverter:
    import onnxruntime
    from g2pw import G2PWConverter
    original_inference_session = onnxruntime.InferenceSession
    available_providers = onnxruntime.get_available_providers()
    default_providers = ["CPUExecutionProvider"]
    if "CPUExecutionProvider" not in available_providers and available_providers:
        default_providers = [available_providers[0]]

    def patched_inference_session(*args: Any, **kwargs: Any):
        kwargs.setdefault("providers", default_providers)
        return original_inference_session(*args, **kwargs)

    onnxruntime.InferenceSession = patched_inference_session
    try:
        return G2PWConverter(model_dir=os.getenv("G2PW_DIR", "G2PWModel"))
    finally:
        onnxruntime.InferenceSession = original_inference_session


def set_runtime_status(app: FastAPI, status_text: str) -> None:
    app.state.runtime_status = status_text


def load_persistent_stats(app: FastAPI) -> None:
    stats_path = Path(app.state.settings.stats_file_path)
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    if not stats_path.exists():
        app.state.stats_file_path = stats_path
        app.state.usage_count = 0
        app.state.converted_files_count = 0
        return

    try:
        payload = json.loads(stats_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeError("Cannot load statistics. Restore the stats file before restarting.") from exc

    app.state.stats_file_path = stats_path
    app.state.usage_count = int(payload.get("usage_count", 0) or 0)
    app.state.converted_files_count = int(payload.get("converted_files_count", 0) or 0)


def save_persistent_stats(app: FastAPI) -> None:
    stats_path = app.state.stats_file_path
    payload = {
        "usage_count": app.state.usage_count,
        "converted_files_count": app.state.converted_files_count,
    }
    temp_path = stats_path.with_suffix(".tmp")
    temp_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temp_path.replace(stats_path)


def ensure_runtime(app: FastAPI) -> None:
    with app.state.runtime_lock:
        if getattr(app.state, "runtime_ready", False):
            app.state.runtime_last_used = time.time()
            return
        set_runtime_status(app, "載入中")
        app.state.runtime_loading = True
        try:
            from single_inference import CustomCosyVoice
            model_path = app.state.settings.model_path
            if model_path == "MediaTek-Research/BreezyVoice":
                from huggingface_hub import snapshot_download
                model_path = snapshot_download(model_path, revision="e33b502e0ac21c16b0ee0d00df66ac3fa737393d")
            cosyvoice = CustomCosyVoice(model_path)
            converter = create_bopomofo_converter()
            app.state.cosyvoice = cosyvoice
            app.state.bopomofo_converter = converter
            app.state.runtime_ready = True
            app.state.runtime_last_used = time.time()
            if app.state.active_users > 0:
                set_runtime_status(app, "使用中")
            else:
                set_runtime_status(app, "已載入")
        except Exception:
            app.state.runtime_ready = False
            app.state.runtime_last_used = 0.0
            set_runtime_status(app, "未載入")
            raise
        finally:
            app.state.runtime_loading = False


def touch_runtime(app: FastAPI) -> None:
    app.state.runtime_last_used = time.time()


def unload_runtime(app: FastAPI) -> None:
    with app.state.runtime_lock:
        if not getattr(app.state, "runtime_ready", False):
            return
        if getattr(app.state, "active_users", 0) > 0:
            return
        del app.state.cosyvoice
        del app.state.bopomofo_converter
        app.state.runtime_ready = False
        app.state.runtime_last_used = 0.0
        app.state.runtime_loading = False
        set_runtime_status(app, "已閒置卸載")


def begin_usage(app: FastAPI, sync_job: dict | None = None) -> None:
    with app.state.metrics_lock:
        if app.state.active_users:
            raise HTTPException(429, "目前有合成工作進行中，請稍後再試。")
        app.state.sync_job = sync_job
        app.state.active_users = 1
    app.state.runtime_last_used = time.time()
    if getattr(app.state, "runtime_ready", False):
        set_runtime_status(app, "使用中")


def dispatch_next(app: FastAPI) -> None:
    # Called with the scheduler lock held. Reserve the slot before waking the
    # worker so a synchronous request can never jump ahead of queued batches.
    state = app.state
    if state.active_users or not state.pending or state.shutdown_requested:
        return
    state.active_users = 1
    if state.runtime_ready:
        set_runtime_status(app, "使用中")
    state.ready_job = state.pending.popleft()
    JOB_STORE[state.ready_job[0]]["status"] = "processing"
    state.work_ready.notify()


def end_usage(app: FastAPI) -> None:
    with app.state.metrics_lock:
        app.state.sync_job = None
        app.state.active_users = 0
        app.state.runtime_last_used = time.time()
        dispatch_next(app)
        if app.state.runtime_ready:
            set_runtime_status(app, "使用中" if app.state.active_users else "已載入")


def batch_worker(app: FastAPI) -> None:
    state = app.state
    while True:
        with state.work_ready:
            state.work_ready.wait_for(lambda: state.ready_job is not None or state.shutdown_requested)
            if state.shutdown_requested:
                return
            item, state.ready_job = state.ready_job, None
        try:
            run_batch_job(app, *item)
        except Exception as exc:  # noqa: BLE001 - keep the queue running after cleanup errors
            # Even a cleanup failure must not strand the next user.
            logging.getLogger(__name__).error("Worker error (%s)", type(exc).__name__)
            accounts.record_error(item[1], "背景工作", type(exc).__name__, job_id=item[0])
        finally:
            del item
            end_usage(app)


def record_usage(app: FastAPI, converted_files: int = 0) -> None:
    with app.state.metrics_lock:
        app.state.usage_count += 1
        app.state.converted_files_count += converted_files
        save_persistent_stats(app)


def record_converted_files(app: FastAPI, converted_files: int) -> None:
    with app.state.metrics_lock:
        app.state.converted_files_count += converted_files
        save_persistent_stats(app)


def get_runtime_status_payload(app: FastAPI, owner: int) -> RuntimeStatusResponse:
    with app.state.metrics_lock:
        active_users = app.state.active_users
        waiting = len(app.state.pending)
        my_jobs = [
            serialize_job(key, job) for key, job in JOB_STORE.items() if job["owner"] == owner
        ]
        usage_count = app.state.usage_count
        converted_files_count = app.state.converted_files_count
    return RuntimeStatusResponse(
        model_status=app.state.runtime_status,
        active_users=active_users,
        waiting=waiting,
        my_jobs=my_jobs,
        usage_count=usage_count,
        converted_files_count=converted_files_count,
    )


def runtime_idle_monitor(app: FastAPI) -> None:
    while not getattr(app.state, "shutdown_requested", False):
        forget_failed_jobs()
        idle_unload_seconds = app.state.settings.idle_unload_seconds
        if idle_unload_seconds > 0 and getattr(app.state, "runtime_ready", False):
            if getattr(app.state, "active_users", 0) > 0:
                time.sleep(5)
                continue
            last_used = getattr(app.state, "runtime_last_used", 0.0)
            if last_used and (time.time() - last_used) >= idle_unload_seconds:
                unload_runtime(app)
        time.sleep(5)


JOB_STORE: dict[str, dict[str, Any]] = {}
# One process serves the model. The same lock protects the queue, progress
# snapshots and the shared synthesis slot used by the synchronous endpoints.
JOB_STORE_LOCK = threading.RLock()


def forget_failed_jobs():
    # Failed jobs have no ZIP. Keep only their error response briefly for polling.
    with JOB_STORE_LOCK:
        for key, job in list(JOB_STORE.items()):
            if job["status"] == "failed" and job["failed_at"] < time.time() - 3600:
                del JOB_STORE[key]


def get_job(job_id: str, owner: int) -> dict[str, Any]:
    with JOB_STORE_LOCK:
        job = JOB_STORE.get(job_id)
        if job and job["owner"] == owner:
            return dict(job)
    with accounts.connect() as db:
        saved = db.execute(
            "SELECT total FROM bv_batch_results WHERE job_id=%s AND user_id=%s",
            (job_id, owner),
        ).fetchone()
    if not saved:
        raise HTTPException(404, "找不到這筆合成結果。")
    return {"status": "completed", "completed": saved["total"],
            "total": saved["total"], "current": saved["total"]}


def result_path(app: FastAPI, job_id: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{32}", job_id):
        raise HTTPException(404, "找不到這筆合成結果。")
    return app.state.results_dir / f"{job_id}.zip"


def publish_result(app: FastAPI, job_id: str, job: dict[str, Any], partial: Path) -> None:
    # Publish only a closed ZIP, on the same filesystem as its staging file.
    with accounts.connect() as db:
        db.execute(
            """INSERT INTO bv_batch_results (job_id, user_id, csv_name, total, size_bytes)
               VALUES (%s, %s, %s, %s, %s)""",
            (job_id, job["owner"], job["csv_name"], job["total"], partial.stat().st_size),
        )
        partial.rename(result_path(app, job_id))
    with JOB_STORE_LOCK:
        JOB_STORE.pop(job_id, None)


def queue_position(job_id: str) -> int:
    with JOB_STORE_LOCK:
        queued = (key for key, job in JOB_STORE.items() if job["status"] == "queued")
        return next((i for i, key in enumerate(queued, 1) if key == job_id), 0)


def serialize_job(job_id: str, job: dict[str, Any]) -> BatchJobResponse:
    download_url = None
    if job["status"] == "completed":
        download_url = f"/v1/batch/jobs/{job_id}/download"
    return BatchJobResponse(
        job_id=job_id,
        queue_position=queue_position(job_id),
        csv_name=job.get("csv_name", ""),
        status=job["status"],
        completed=job["completed"],
        total=job["total"],
        current=job.get("current", 0),
        current_filename=job.get("current_filename"),
        download_url=download_url,
        error=job.get("error"),
    )


def set_job_state(job_id: str, **updates: Any) -> dict[str, Any]:
    with JOB_STORE_LOCK:
        job = JOB_STORE[job_id]
        job.update(updates)
        return dict(job)


def create_batch_job(owner: int, username: str, rows: list[dict[str, str]], csv_name: str) -> str:
    job_id = uuid.uuid4().hex
    with JOB_STORE_LOCK:
        JOB_STORE[job_id] = {
            "owner": owner,
            "username": username,
            "status": "queued",
            "completed": 0,
            "total": len(rows),
            "current": 0,
            "current_filename": None,
            "rows": rows,
            "csv_name": csv_name,
            "error": None,
        }
    return job_id


def run_batch_job(
    app: FastAPI, job_id: str, owner: int, prompt_speech_16k: object, prompt_text: str
) -> None:
    job = get_job(job_id, owner)
    partial = result_path(app, job_id).with_suffix(".partial")
    stage = "確認帳號"
    try:
        with accounts.connect() as db:
            if not db.execute("SELECT 1 FROM bv_users WHERE id=%s AND status='approved'", (owner,)).fetchone():
                raise PermissionError
        stage = "載入模型"
        ensure_runtime(app)
        stage = "處理逐字稿"
        prompt_text_bopomo = to_bopomofo(
            app.state.cosyvoice,
            app.state.bopomofo_converter,
            prompt_text,
        )

        stage = "建立 ZIP"
        with zipfile.ZipFile(partial, "x", compression=zipfile.ZIP_DEFLATED) as zip_file:
            for index, row in enumerate(job["rows"], start=1):
                set_job_state(
                    job_id,
                    current=index,
                    current_filename=f"{row['filename']}.wav",
                )
                stage = "合成音檔"
                wav_bytes = synthesize_wav_bytes(
                    app.state.cosyvoice,
                    prompt_speech_16k,
                    prompt_text_bopomo,
                    row["text"],
                    app.state.bopomofo_converter,
                )
                stage = "寫入音檔"
                zip_file.writestr(f"{row['filename']}.wav", wav_bytes)
                set_job_state(job_id, completed=index)
                touch_runtime(app)
                record_converted_files(app, 1)
            stage = "建立清單"
            write_manifest(zip_file, job["rows"])

        stage = "儲存結果"
        publish_result(app, job_id, job, partial)
    except Exception as exc:  # noqa: BLE001 - terminate the job without logging private input
        logging.getLogger(__name__).error("Batch synthesis failed (%s)", type(exc).__name__)
        message = f"{stage}失敗，請檢查輸入或聯絡管理員。"
        failed = set_job_state(job_id, status="failed", failed_at=time.time(), rows=[], error=message)
        accounts.record_error(
            owner, stage, f"{stage}失敗（{type(exc).__name__}），已完成 {failed['completed']}/{failed['total']} 筆。",
            job_id=job_id, csv_name=job["csv_name"], current_filename=failed.get("current_filename"),
        )
    finally:
        partial.unlink(missing_ok=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.settings = Settings()
    accounts.initialize()
    app.state.runtime_lock = threading.Lock()
    app.state.metrics_lock = JOB_STORE_LOCK
    app.state.work_ready = threading.Condition(JOB_STORE_LOCK)
    app.state.pending = deque()
    app.state.ready_job = None
    app.state.sync_job = None
    app.state.submission_lock = threading.Lock()
    app.state.runtime_ready = False
    app.state.runtime_loading = False
    app.state.runtime_last_used = 0.0
    app.state.runtime_status = "未載入"
    app.state.active_users = 0
    load_persistent_stats(app)
    app.state.results_dir = app.state.stats_file_path.parent / "batch-results"
    app.state.results_dir.mkdir(mode=0o700, exist_ok=True)
    app.state.shutdown_requested = False
    app.state.runtime_monitor = threading.Thread(
        target=runtime_idle_monitor,
        args=(app,),
        daemon=True,
    )
    if app.state.settings.preload_model:
        ensure_runtime(app)
    app.state.runtime_monitor.start()
    worker = threading.Thread(target=batch_worker, args=(app,), name="bv-batch", daemon=True)
    worker.start()
    try:
        yield
    finally:
        with app.state.work_ready:
            app.state.shutdown_requested = True
            app.state.work_ready.notify_all()
            for key, *_ in app.state.pending:
                JOB_STORE.pop(key, None)
            app.state.pending.clear()
            if app.state.ready_job:
                JOB_STORE.pop(app.state.ready_job[0], None)
                app.state.ready_job = None
        await run_in_threadpool(worker.join, 5)
        unload_runtime(app)


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
app.middleware("http")(accounts.access_control)
app.include_router(accounts.router)


async def log_request_error(request: Request, detail: str):
    user = getattr(request.state, "user", None)
    if user and request.url.path.startswith("/v1/"):
        await run_in_threadpool(
            accounts.record_error, user["id"], "服務請求", detail,
            csv_name=getattr(request.state, "csv_name", None),
            current_filename=getattr(request.state, "current_filename", None),
        )


@app.exception_handler(StarletteHTTPException)
async def http_error(request: Request, exc: StarletteHTTPException):
    if isinstance(exc, HTTPException) and isinstance(exc.detail, str):
        await log_request_error(request, f"HTTP {exc.status_code} · {exc.detail}")
    return await http_exception_handler(request, exc)


@app.exception_handler(Exception)
async def unexpected_error(request: Request, exc: Exception):
    await log_request_error(request, f"處理失敗（{type(exc).__name__}）")
    return JSONResponse({"detail": "伺服器處理失敗，請聯絡管理員。"}, 500)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    await log_request_error(request, "HTTP 422 · 欄位格式或長度錯誤。")
    return JSONResponse({"detail": "請確認欄位格式與長度。"}, 422)


@app.exception_handler(accounts.psycopg.Error)
async def database_error(request: Request, exc: Exception):
    await log_request_error(request, f"資料庫錯誤（{type(exc).__name__}）")
    return JSONResponse({"detail": "資料庫暫時無法使用。"}, 503)



router = APIRouter(prefix="/v1")
WEB_DIR = Path(__file__).resolve().parent / "web"
VOICE_DIR = WEB_DIR / "voices"
VOICES = json.loads((VOICE_DIR / "voices.json").read_text(encoding="utf-8"))


def builtin_prompt(request: Request, voice_id: str) -> tuple[Path, str]:
    if not request.app.state.settings.enable_builtin_voices or voice_id not in VOICES:
        raise HTTPException(404, "找不到此內建聲音。")
    return VOICE_DIR / f"{voice_id}.wav", VOICES[voice_id]["transcript"]


@router.get("/voices")
def list_voices(request: Request):
    if not request.app.state.settings.enable_builtin_voices:
        return []
    return [
        {"id": key, "label": voice["label"], "transcript": voice["transcript"]}
        for key, voice in VOICES.items()
    ]


@router.get("/voices/{voice_id}/audio")
def preview_voice(request: Request, voice_id: str):
    path, _ = builtin_prompt(request, voice_id)
    return FileResponse(path, media_type="audio/wav")


def batch_filename(upload: UploadFile) -> str:
    return Path((upload.filename or "batch.csv").replace("\\", "/")).name[:200] or "batch.csv"


def batch_prompt(
    request: Request,
    voice_id: str = Form("", max_length=32),
    speaker_prompt_audio: UploadFile | None = None,
    speaker_prompt_text_transcription: str = Form("", max_length=1000),
) -> tuple[Path | UploadFile, str]:
    text = speaker_prompt_text_transcription.strip()
    if voice_id:
        if speaker_prompt_audio is not None or text:
            raise HTTPException(400, "內建聲音和自行上傳請擇一使用。")
        return builtin_prompt(request, voice_id)
    if not text or speaker_prompt_audio is None or speaker_prompt_audio.size == 0:
        raise HTTPException(400, "請選擇內建聲音，或提供參考音檔與逐字稿。")
    return speaker_prompt_audio, text


@app.get("/", include_in_schema=False)
async def index(request: Request):
    return FileResponse(WEB_DIR / ("index.html" if request.state.user else "login.html"))


@router.get("/batch/csv-sample.csv")
def download_csv_sample():
    return FileResponse(WEB_DIR / "csv-sample.csv", media_type="text/csv", filename="csv-sample.csv")


@router.get("/runtime/status", response_model=RuntimeStatusResponse)
async def runtime_status_endpoint(request: Request):
    return get_runtime_status_payload(request.app, request.state.user["id"])


class FileIssue(BaseModel):
    code: Literal["duration", "rows", "length"]


@router.post("/batch/file-issue")
def file_issue(request: Request, issue: FileIssue):
    # Clients can only report a known check, never arbitrary log text or filenames.
    messages = {
        "duration": "參考音檔超過 30 秒。",
        "rows": "批次超過 100 筆。",
        "length": "單段超過 500 字。",
    }
    accounts.record_error(request.state.user["id"], "網頁選檔", messages[issue.code])
    return {"ok": True}


@app.get("/admin/monitor")
def monitor(request: Request):
    if not request.state.user["is_admin"]:
        raise HTTPException(403)
    data = accounts.monitor_data()
    state = request.app.state
    with JOB_STORE_LOCK:
        # Never serialize the internal job record (it includes the input rows).
        jobs = [dict(state.sync_job)] if state.sync_job else []
        for key, job in JOB_STORE.items():
            if job["status"] in {"processing", "queued"}:
                jobs.append({
                    "username": job["username"], "csv_name": job["csv_name"],
                    "status": job["status"], "queue_position": queue_position(key),
                    "current_filename": job["current_filename"],
                    "completed": job["completed"], "total": job["total"],
                })
        return {**data, "jobs": jobs, "limit": state.settings.batch_queue_limit}


def begin_sync(request: Request, name: str, total: int):
    job = {
        "username": request.state.user["username"], "csv_name": name,
        "status": "processing", "current_filename": None, "completed": 0, "total": total,
    }
    begin_usage(request.app, job)
    return job


@router.get("/models")
async def get_models(request: Request):
    return {
        "object": "list",
        "data": [
            {
                "id": request.app.state.settings.model_path,
                "object": "model",
                "created": 0,
                "owned_by": "local",
            }
        ],
    }


@router.post("/audio/speech")
def speech_endpoint(request: Request, payload: SpeechRequest):
    settings = request.app.state.settings
    if payload.voice_id:
        audio, prompt_text = builtin_prompt(request, payload.voice_id)
    else:
        audio = Path(settings.speaker_prompt_audio_path)
        prompt_text = settings.speaker_prompt_text_transcription
    begin_sync(request, "單筆 API", 1)
    try:
        prompt_speech_16k = read_prompt_audio(audio)
        ensure_runtime(request.app)
        prompt_text_bopomo = to_bopomofo(
            request.app.state.cosyvoice,
            request.app.state.bopomofo_converter,
            prompt_text,
        )
        audio_bytes = synthesize_wav_bytes(
            request.app.state.cosyvoice,
            prompt_speech_16k,
            prompt_text_bopomo,
            payload.input,
            request.app.state.bopomofo_converter,
        )
        touch_runtime(request.app)
        record_usage(request.app, converted_files=1)
        return StreamingResponse(
            BytesIO(audio_bytes),
            media_type="audio/wav",
            headers={"Content-Disposition": "attachment; filename=output.wav"},
        )
    finally:
        end_usage(request.app)


@router.post("/batch/speech")
def batch_speech_endpoint(
    request: Request,
    batch_csv: UploadFile,
    prompt: tuple[Path | UploadFile, str] = Depends(batch_prompt),
):
    request.state.csv_name = batch_filename(batch_csv)
    rows = parse_batch_rows(batch_csv.file.read())
    sync_job = begin_sync(request, request.state.csv_name, len(rows))
    try:
        speaker_prompt_audio, prompt_text = prompt
        prompt_speech_16k = read_prompt_audio(speaker_prompt_audio)
        ensure_runtime(request.app)
        prompt_text_bopomo = to_bopomofo(
            request.app.state.cosyvoice,
            request.app.state.bopomofo_converter,
            prompt_text,
        )

        zip_buffer = BytesIO()
        with zipfile.ZipFile(zip_buffer, "w", compression=zipfile.ZIP_DEFLATED) as zip_file:
            for index, row in enumerate(rows):
                request.state.current_filename = row["filename"] + ".wav"
                with JOB_STORE_LOCK:
                    sync_job.update(current_filename=request.state.current_filename, completed=index)
                wav_bytes = synthesize_wav_bytes(
                    request.app.state.cosyvoice,
                    prompt_speech_16k,
                    prompt_text_bopomo,
                    row["text"],
                    request.app.state.bopomofo_converter,
                )
                zip_file.writestr(f"{row['filename']}.wav", wav_bytes)
                touch_runtime(request.app)
            write_manifest(zip_file, rows)

        zip_buffer.seek(0)
        record_usage(request.app, converted_files=len(rows))
        return StreamingResponse(
            zip_buffer,
            media_type="application/zip",
            headers={"Content-Disposition": "attachment; filename=breezyvoice-batch.zip"},
        )
    finally:
        end_usage(request.app)


@router.post("/batch/jobs", response_model=BatchJobResponse)
def create_batch_job_endpoint(
    request: Request,
    batch_csv: UploadFile,
    prompt: tuple[Path | UploadFile, str] = Depends(batch_prompt),
):
    audio, prompt_text = prompt
    user = request.state.user
    state = request.app.state
    csv_name = request.state.csv_name = batch_filename(batch_csv)
    # Bound memory during concurrent uploads. No model lock while parsing or decoding.
    with state.submission_lock:
        with state.work_ready:
            if len(state.pending) >= state.settings.batch_queue_limit:
                raise HTTPException(429, "排隊已滿，請稍後再送出。")
        rows = parse_batch_rows(batch_csv.file.read())
        prompt_speech_16k = read_prompt_audio(audio)
        with state.work_ready:
            job_id = create_batch_job(user["id"], user["username"], rows, csv_name)
            try:
                record_usage(request.app)
            except Exception:
                JOB_STORE.pop(job_id, None)
                raise
            state.pending.append((job_id, user["id"], prompt_speech_16k, prompt_text))
            dispatch_next(request.app)
            return serialize_job(job_id, JOB_STORE[job_id])


@router.get("/batch/jobs")
def list_results(request: Request, offset: int = Query(0, ge=0, le=2147483647)):
    with accounts.connect() as db:
        rows = db.execute(
            """SELECT job_id, csv_name, total, size_bytes, finished_at
               FROM bv_batch_results WHERE user_id=%s
               ORDER BY finished_at DESC, job_id DESC LIMIT 11 OFFSET %s""",
            (request.state.user["id"], offset),
        ).fetchall()
    return {"items": rows[:10], "has_more": len(rows) > 10}


@router.get("/batch/jobs/{job_id}", response_model=BatchJobResponse)
def get_batch_job_endpoint(request: Request, job_id: str):
    return serialize_job(job_id, get_job(job_id, request.state.user["id"]))


@router.get("/batch/jobs/{job_id}/download")
def download_batch_job_endpoint(request: Request, job_id: str):
    job = get_job(job_id, request.state.user["id"])
    if job["status"] != "completed":
        raise HTTPException(409, "工作尚未完成。")
    path = result_path(request.app, job_id)
    if not path.is_file():
        raise HTTPException(404, "找不到 ZIP，請聯絡管理員確認儲存空間。")
    return FileResponse(path, media_type="application/zip", filename=f"breezyvoice-{job_id[:8]}.zip")


@router.delete("/batch/jobs/{job_id}")
def delete_result(request: Request, job_id: str):
    owner = request.state.user["id"]
    with JOB_STORE_LOCK:
        job = JOB_STORE.get(job_id)
        if job and job["owner"] == owner:
            raise HTTPException(409, "只能刪除已完成的合成結果。")
    with accounts.connect() as db:
        row = db.execute(
            "DELETE FROM bv_batch_results WHERE job_id=%s AND user_id=%s RETURNING job_id",
            (job_id, owner),
        ).fetchone()
        if not row:
            raise HTTPException(404, "找不到這筆合成結果。")
        # A failed unlink rolls back the database deletion so the owner can retry.
        try:
            result_path(request.app, row["job_id"]).unlink()
        except OSError as exc:
            raise HTTPException(500, "無法刪除 ZIP，已保留紀錄，請聯絡管理員。") from exc
    return {"deleted": True}


app.include_router(router)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8080")))
