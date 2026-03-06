import threading
import uuid
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from pydantic import BaseModel

from app.services.analyzer import SheetMusicAnalyzer

router = APIRouter()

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


def _reduce_to_chord_analysis(
    items: Optional[List[Dict[str, Any]]],
    metadata: Optional[Dict[str, str]],
) -> tuple[Optional[List[Dict[str, Any]]], Optional[Dict[str, str]]]:
    reduced_items = [
        item for item in (items or [])
        if item.get("type") in {"chord", "vertical_line"}
    ]
    chord_items = [item for item in reduced_items if item.get("type") == "chord"]
    vertical_line_items = [item for item in reduced_items if item.get("type") == "vertical_line"]
    if metadata is None:
        return reduced_items, None

    reduced = dict(metadata)
    reduced["notes"] = "0"
    reduced["rests"] = "0"
    reduced["clefs"] = "0"
    reduced["accidentals"] = "0"
    reduced["key_signatures"] = "0"
    reduced["barlines"] = "0"
    reduced["chords"] = str(len(chord_items))
    reduced["vertical_lines"] = str(len(vertical_line_items))
    return reduced_items, reduced


def _select_analysis_functions(extension: str):
    # Current pipeline uses PDF vector/text parsing and image OCR in-memory.
    if extension == ".pdf":
        return None, SheetMusicAnalyzer.extract_omr_from_pdf
    if extension in {".png", ".jpg", ".jpeg", ".webp"}:
        return None, SheetMusicAnalyzer.extract_omr_from_image
    return None, None


def _run_analysis_task(task_id: str, file_bytes: bytes, extension: str) -> None:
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
        return

    try:
        _update_task(
            task_id,
            status="processing",
            stage="analyzing",
            message="악보를 분석 중...",
            error=None,
        )

        items, metadata, systems, measures = final_fn(file_bytes)
        items, metadata = _reduce_to_chord_analysis(items, metadata)
        if not _has_overlay_results(items, systems, measures):
            raise RuntimeError("Empty analysis result")

        _update_task(
            task_id,
            status="completed",
            stage="completed",
            message="악보 분석이 완료되었습니다.",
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
            message="악보 분석에 실패했습니다.",
            result=None,
            metadata=None,
            systems=None,
            measures=None,
            error=str(exc),
        )


@router.post("/upload", response_model=UploadResponse)
async def upload_file(file: UploadFile = File(...)):
    task_id = str(uuid.uuid4())
    filename = file.filename or ""
    extension = f".{filename.rsplit('.', 1)[1].lower()}" if "." in filename else ""
    file_bytes = await file.read()

    task = _update_task(
        task_id,
        status="processing",
        stage="queued",
        message="업로드가 완료되었습니다. 악보 분석을 시작합니다.",
        result=None,
        metadata=None,
        systems=None,
        measures=None,
        error=None,
    )

    preview_fn, final_fn = _select_analysis_functions(extension)
    if final_fn is None:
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

    worker = threading.Thread(target=_run_analysis_task, args=(task_id, file_bytes, extension), daemon=True)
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
