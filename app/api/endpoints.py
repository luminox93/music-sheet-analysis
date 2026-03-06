import os
import shutil
import uuid
from typing import Dict, List, Optional

from fastapi import APIRouter, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from pydantic import BaseModel

from app.services.analyzer import SheetMusicAnalyzer

router = APIRouter()

UPLOAD_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "uploads"))
os.makedirs(UPLOAD_DIR, exist_ok=True)

tasks: Dict[str, Dict] = {}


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
    message: str
    result: Optional[List[AnalysisItemResult]] = None
    metadata: Optional[Dict[str, str]] = None
    systems: Optional[List[SystemResult]] = None
    measures: Optional[List[MeasureResult]] = None


class TaskStatus(BaseModel):
    status: str
    result: Optional[List[AnalysisItemResult]] = None
    metadata: Optional[Dict[str, str]] = None
    systems: Optional[List[SystemResult]] = None
    measures: Optional[List[MeasureResult]] = None
    error: Optional[str] = None


@router.post("/upload", response_model=UploadResponse)
async def upload_file(file: UploadFile = File(...)):
    task_id = str(uuid.uuid4())
    extension = os.path.splitext(file.filename or "")[1].lower()
    file_path = os.path.join(UPLOAD_DIR, f"{task_id}{extension}")

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    tasks[task_id] = {
        "status": "processing",
        "result": None,
        "metadata": None,
        "systems": None,
        "measures": None,
        "error": None,
    }

    try:
        if extension == ".pdf":
            items, metadata, systems, measures = SheetMusicAnalyzer.extract_text_from_pdf(file_path)
        elif extension in {".png", ".jpg", ".jpeg", ".webp"}:
            items, metadata, systems, measures = SheetMusicAnalyzer.extract_text_from_image(file_path)
        else:
            tasks[task_id] = {"status": "failed", "error": "Unsupported file format"}
            return UploadResponse(task_id=task_id, message="Unsupported file format")

        tasks[task_id] = {
            "status": "completed",
            "result": items,
            "metadata": metadata,
            "systems": systems,
            "measures": measures,
            "error": None,
        }
        return UploadResponse(
            task_id=task_id,
            message="Analysis completed",
            result=items,
            metadata=metadata,
            systems=systems,
            measures=measures,
        )
    except Exception as exc:
        tasks[task_id] = {
            "status": "failed",
            "result": None,
            "metadata": None,
            "systems": None,
            "measures": None,
            "error": str(exc),
        }
        return UploadResponse(task_id=task_id, message=f"Analysis failed: {exc}")
    finally:
        if os.path.exists(file_path):
            os.remove(file_path)


@router.get("/status/{task_id}", response_model=TaskStatus)
async def get_status(task_id: str):
    task = tasks.get(task_id)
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
