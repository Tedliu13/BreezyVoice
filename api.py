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
from contextlib import asynccontextmanager
from io import BytesIO, StringIO
from pathlib import Path
from typing import TYPE_CHECKING, Any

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
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings

import accounts

if TYPE_CHECKING:
    from g2pw import G2PWConverter

    from single_inference import CustomCosyVoice


def load_wav(*args):
    from cosyvoice.utils.file_utils import load_wav as load
    return load(*args)


class Settings(BaseSettings):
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
    input: str = Field(min_length=1, max_length=500,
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
    current: int = 0
    current_filename: str | None = None
    download_url: str | None = None
    error: str | None = None


class RuntimeStatusResponse(BaseModel):
    model_status: str
    active_users: int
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
    suffix = Path(upload.filename or "prompt.wav").suffix or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
        temp_file.write(upload.file.read())
        temp_path = temp_file.name
    try:
        return load_wav(temp_path, 16000)
    finally:
        os.unlink(temp_path)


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
            detail="CSV must be UTF-8 encoded.",
        ) from exc

    reader = csv.DictReader(StringIO(decoded, newline=""))
    if not reader.fieldnames:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="CSV must include a header row.",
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
            detail="CSV must include one of these columns: text, content_to_synthesize, content, input.",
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
        if filename_field:
            filename = sanitize_filename(row.get(filename_field) or f"row-{index:03d}")
        else:
            filename = f"row-{index:03d}"
        if len(rows) >= 100 or len(text) > 500:
            raise HTTPException(400, "每批最多 100 筆，每筆最多 500 字。")
        rows.append({"filename": filename, "text": text})

    if not rows:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="CSV does not contain any non-empty text rows.",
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
            app.state.prompt_speech_16k = load_wav(
                app.state.settings.speaker_prompt_audio_path, 16000
            )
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
        del app.state.prompt_speech_16k
        app.state.runtime_ready = False
        app.state.runtime_last_used = 0.0
        app.state.runtime_loading = False
        set_runtime_status(app, "已閒置卸載")


def begin_usage(app: FastAPI) -> None:
    with app.state.metrics_lock:
        if app.state.active_users:
            raise HTTPException(429, "目前有合成工作進行中，請稍後再試。")
        app.state.active_users += 1
    app.state.runtime_last_used = time.time()
    if getattr(app.state, "runtime_ready", False):
        set_runtime_status(app, "使用中")


def end_usage(app: FastAPI) -> None:
    with app.state.metrics_lock:
        app.state.active_users = max(0, app.state.active_users - 1)
        active_users = app.state.active_users
    app.state.runtime_last_used = time.time()
    if getattr(app.state, "runtime_ready", False):
        if active_users > 0:
            set_runtime_status(app, "使用中")
        else:
            set_runtime_status(app, "已載入")


def record_usage(app: FastAPI, converted_files: int = 0) -> None:
    with app.state.metrics_lock:
        app.state.usage_count += 1
        app.state.converted_files_count += converted_files
        save_persistent_stats(app)


def record_converted_files(app: FastAPI, converted_files: int) -> None:
    with app.state.metrics_lock:
        app.state.converted_files_count += converted_files
        save_persistent_stats(app)


def get_runtime_status_payload(app: FastAPI) -> RuntimeStatusResponse:
    with app.state.metrics_lock:
        active_users = app.state.active_users
        usage_count = app.state.usage_count
        converted_files_count = app.state.converted_files_count
    return RuntimeStatusResponse(
        model_status=app.state.runtime_status,
        active_users=active_users,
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
JOB_STORE_LOCK = threading.Lock()
JOB_ROOT = Path(tempfile.gettempdir()) / "breezyvoice-batch-jobs"
JOB_ROOT.mkdir(parents=True, exist_ok=True)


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


def serialize_job(job_id: str, job: dict[str, Any]) -> BatchJobResponse:
    download_url = None
    if job["status"] == "completed":
        download_url = f"/v1/batch/jobs/{job_id}/download"
    return BatchJobResponse(
        job_id=job_id,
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


def create_batch_job(
    owner: int,
    csv_bytes: bytes,
    csv_name: str,
    speaker_prompt_audio_bytes: bytes,
    speaker_prompt_audio_filename: str,
    speaker_prompt_text_transcription: str,
) -> str:
    rows = parse_batch_rows(csv_bytes)
    job_id = uuid.uuid4().hex
    job_dir = JOB_ROOT / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    prompt_suffix = Path(speaker_prompt_audio_filename or "prompt.wav").suffix or ".wav"
    prompt_path = job_dir / f"prompt{prompt_suffix}"
    try:
        prompt_path.write_bytes(speaker_prompt_audio_bytes)
    except OSError:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(507, "暫存空間不足，請稍後再試。") from None

    with JOB_STORE_LOCK:
        JOB_STORE[job_id] = {
            "owner": owner,
            "status": "queued",
            "completed": 0,
            "total": len(rows),
            "current": 0,
            "current_filename": None,
            "rows": rows,
            "prompt_path": str(prompt_path),
            "prompt_text": speaker_prompt_text_transcription,
            "csv_name": Path(csv_name.replace("\\", "/")).name[:200] or "batch.csv",
            "error": None,
        }
    return job_id


def run_batch_job(app: FastAPI, job_id: str, owner: int) -> None:
    job = get_job(job_id, owner)
    partial = result_path(app, job_id).with_suffix(".partial")
    set_job_state(job_id, status="processing")
    try:
        ensure_runtime(app)
        prompt_speech_16k = load_wav(job["prompt_path"], 16000)
        prompt_text_bopomo = to_bopomofo(
            app.state.cosyvoice,
            app.state.bopomofo_converter,
            job["prompt_text"],
        )

        with zipfile.ZipFile(partial, "x", compression=zipfile.ZIP_DEFLATED) as zip_file:
            for index, row in enumerate(job["rows"], start=1):
                set_job_state(
                    job_id,
                    current=index,
                    current_filename=f"{row['filename']}.wav",
                )
                wav_bytes = synthesize_wav_bytes(
                    app.state.cosyvoice,
                    prompt_speech_16k,
                    prompt_text_bopomo,
                    row["text"],
                    app.state.bopomofo_converter,
                )
                zip_file.writestr(f"{row['filename']}.wav", wav_bytes)
                set_job_state(job_id, completed=index)
                touch_runtime(app)
                record_converted_files(app, 1)
            write_manifest(zip_file, job["rows"])

        publish_result(app, job_id, job, partial)
    except Exception as exc:  # noqa: BLE001 - terminate the job without logging private input
        logging.getLogger(__name__).error("Batch synthesis failed (%s)", type(exc).__name__)
        set_job_state(job_id, status="failed", failed_at=time.time(), rows=[], prompt_text="",
                      error="合成或儲存失敗，請檢查輸入或聯絡管理員。")
    finally:
        shutil.rmtree(JOB_ROOT / job_id, ignore_errors=True)
        end_usage(app)
        partial.unlink(missing_ok=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.settings = Settings()
    accounts.initialize()
    app.state.runtime_lock = threading.Lock()
    app.state.metrics_lock = threading.Lock()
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
    app.state.runtime_monitor.start()
    if app.state.settings.preload_model:
        ensure_runtime(app)
    try:
        yield
    finally:
        app.state.shutdown_requested = True
        unload_runtime(app)


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
app.middleware("http")(accounts.access_control)
app.include_router(accounts.router)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    # Never echo credentials or uploaded data in a validation response.
    return JSONResponse({"detail": "請確認欄位格式與長度。"}, 422)


@app.exception_handler(accounts.psycopg.Error)
async def database_error(request: Request, exc: Exception):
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
async def runtime_status_endpoint():
    return get_runtime_status_payload(app)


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
    preset = builtin_prompt(request, payload.voice_id) if payload.voice_id else None
    begin_usage(request.app)
    try:
        ensure_runtime(request.app)
        prompt_text_bopomo = to_bopomofo(
            request.app.state.cosyvoice,
            request.app.state.bopomofo_converter,
            preset[1] if preset else request.app.state.settings.speaker_prompt_text_transcription,
        )
        audio_bytes = synthesize_wav_bytes(
            request.app.state.cosyvoice,
            read_prompt_audio(preset[0]) if preset else request.app.state.prompt_speech_16k,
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
    begin_usage(request.app)
    try:
        ensure_runtime(request.app)

        speaker_prompt_audio, prompt_text = prompt

        csv_bytes = batch_csv.file.read()
        rows = parse_batch_rows(csv_bytes)

        prompt_speech_16k = read_prompt_audio(speaker_prompt_audio)
        prompt_text_bopomo = to_bopomofo(
            request.app.state.cosyvoice,
            request.app.state.bopomofo_converter,
            prompt_text,
        )

        zip_buffer = BytesIO()
        with zipfile.ZipFile(zip_buffer, "w", compression=zipfile.ZIP_DEFLATED) as zip_file:
            for row in rows:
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
    owner = request.state.user["id"]
    begin_usage(request.app)
    job_id = None
    try:
        job_id = create_batch_job(
            owner=owner,
            csv_bytes=batch_csv.file.read(),
            csv_name=batch_csv.filename or "batch.csv",
            speaker_prompt_audio_bytes=audio.read_bytes() if isinstance(audio, Path) else audio.file.read(),
            speaker_prompt_audio_filename=audio.name if isinstance(audio, Path) else audio.filename or "prompt.wav",
            speaker_prompt_text_transcription=prompt_text,
        )
        record_usage(request.app)
        threading.Thread(target=run_batch_job, args=(request.app, job_id, owner), daemon=True).start()
    except Exception:
        if job_id:
            with JOB_STORE_LOCK:
                JOB_STORE.pop(job_id, None)
            shutil.rmtree(JOB_ROOT / job_id, ignore_errors=True)
        end_usage(request.app)
        raise
    return serialize_job(job_id, get_job(job_id, owner))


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
