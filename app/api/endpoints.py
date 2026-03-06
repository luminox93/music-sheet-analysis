import os
import shutil
import threading
import uuid
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from pydantic import BaseModel

from app.services.analyzer import SheetMusicAnalyzer

router = APIRouter()

UPLOAD_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "uploads"))
os.makedirs(UPLOAD_DIR, exist_ok=True)

tasks: Dict[str, Dict[str, Any]] = {}
tasks_lock = threading.Lock()


class AnalysisItemResult(BaseModel):
    type: str
    label: str
    bbox: List[float]
    page: int
    system: Optional[int] = None
    group: Optional[int] = None
    track: Optional[int] = None
    details: Optional[Dict[str, str]] = None


class SystemResult(BaseModel):
    bbox: List[float]
    page: int
    system: int
    track_count: int


class MeasureResult(BaseModel):
    page: int
    system: int
    index: int
    bbox: List[float]
    chords: List[str]
    time_signature: Optional[str] = None


class UploadResponse(BaseModel):
    task_id: str
    status: str
    stage: str
    revision: int
    message: str
    result: Optional[List[AnalysisItemResult]] = None
    metadata: Optional[Dict[str, str]] = None
    systems: Optional[List[SystemResult]] = None
    measures: Optional[List[MeasureResult]] = None
    error: Optional[str] = None


class TaskStatus(BaseModel):
    status: str
    stage: str
    revision: int
    message: str
    result: Optional[List[AnalysisItemResult]] = None
    metadata: Optional[Dict[str, str]] = None
    systems: Optional[List[SystemResult]] = None
    measures: Optional[List[MeasureResult]] = None
    error: Optional[str] = None


def _snapshot_task(task_id: str) -> Optional[Dict[str, Any]]:
    with tasks_lock:
        task = tasks.get(task_id)
        return dict(task) if task is not None else None


def _update_task(task_id: str, **changes: Any) -> Dict[str, Any]:
    with tasks_lock:
        current = tasks.get(task_id, {})
        updated = {**current, **changes}
        updated["revision"] = int(current.get("revision", 0)) + 1
        tasks[task_id] = updated
        return dict(updated)


def _build_upload_response(task_id: str, task: Dict[str, Any]) -> UploadResponse:
    return UploadResponse(task_id=task_id, **task)


def _has_overlay_results(items: Optional[List[Dict[str, Any]]], systems: Optional[List[Dict[str, Any]]], measures: Optional[List[Dict[str, Any]]]) -> bool:
    return bool(items or systems or measures)


def _select_analysis_functions(extension: str):
    # OCR/text preview paths are intentionally disabled while OMR-only mode is active.
    if extension == ".pdf":
        return None, SheetMusicAnalyzer.extract_omr_from_pdf
    if extension in {".png", ".jpg", ".jpeg", ".webp"}:
        return None, SheetMusicAnalyzer.extract_omr_from_image
    return None, None


def _run_analysis_task(task_id: str, file_path: str, extension: str) -> None:
    preview_fn, final_fn = _select_analysis_functions(extension)
    if final_fn is None:
        _update_task(
            task_id,
            status="failed",
            stage="failed",
            message="Unsupported file format",
            result=None,
            metadata=None,
            systems=None,
            measures=None,
            error="Unsupported file format",
        )
        if os.path.exists(file_path):
            os.remove(file_path)
        return

    try:
        _update_task(
            task_id,
            status="processing",
            stage="omr",
            message="OMR로 악보 전체를 분석 중...",
            error=None,
        )

        items, metadata, systems, measures = final_fn(file_path)
        if not _has_overlay_results(items, systems, measures):
            raise RuntimeError("Empty OMR result")

        _update_task(
            task_id,
            status="completed",
            stage="completed",
            message="OMR 악보 분석이 완료되었습니다.",
            result=items,
            metadata=metadata,
            systems=systems,
            measures=measures,
            error=None,
        )
    except Exception as exc:
        _update_task(
            task_id,
            status="failed",
            stage="failed",
            message="OMR 악보 분석에 실패했습니다.",
            result=None,
            metadata=None,
            systems=None,
            measures=None,
            error=str(exc),
        )
    finally:
        if os.path.exists(file_path):
            os.remove(file_path)


@router.post("/upload", response_model=UploadResponse)
async def upload_file(file: UploadFile = File(...)):
    task_id = str(uuid.uuid4())
    extension = os.path.splitext(file.filename or "")[1].lower()
    file_path = os.path.join(UPLOAD_DIR, f"{task_id}{extension}")

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    task = _update_task(
        task_id,
        status="processing",
        stage="queued",
        message="업로드가 완료되었습니다. OMR 분석을 시작합니다.",
        result=None,
        metadata=None,
        systems=None,
        measures=None,
        error=None,
    )

    preview_fn, final_fn = _select_analysis_functions(extension)
    if final_fn is None:
        if os.path.exists(file_path):
            os.remove(file_path)
        task = _update_task(
            task_id,
            status="failed",
            stage="failed",
            message="Unsupported file format",
            result=None,
            metadata=None,
            systems=None,
            measures=None,
            error="Unsupported file format",
        )
        return _build_upload_response(task_id, task)

    worker = threading.Thread(target=_run_analysis_task, args=(task_id, file_path, extension), daemon=True)
    worker.start()
    return _build_upload_response(task_id, task)


@router.get("/status/{task_id}", response_model=TaskStatus)
async def get_status(task_id: str):
    task = _snapshot_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")
    return TaskStatus(**task)


@router.websocket("/ws/{client_id}")
async def websocket_endpoint(websocket: WebSocket, client_id: str):
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_text()
            await websocket.send_text(f"Message received: {data}")
    except WebSocketDisconnect:
        print(f"Client {client_id} disconnected")
