import io
import cv2
import base64
import threading
import uuid
import time
import numpy as np
from PIL import Image
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor
from enum import Enum

from .preprocess import FacePreprocessor, FaceQualityResult
from .inference import get_model


class TaskStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class Task:
    task_id: str
    status: TaskStatus = TaskStatus.PENDING
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    completed_at: Optional[float] = None
    result: Optional[Dict] = None
    error: Optional[str] = None
    error_code: Optional[str] = None
    mock_mode: Optional[bool] = None


thread_local = threading.local()


def get_thread_local_resources():
    if not hasattr(thread_local, 'preprocessor'):
        thread_local.preprocessor = FacePreprocessor(target_size=(256, 256))
    if not hasattr(thread_local, 'model'):
        thread_local.model = get_model(model_dir="models", use_gpu=False)
    return thread_local.preprocessor, thread_local.model


def cleanup_thread_local_resources():
    if hasattr(thread_local, 'preprocessor'):
        thread_local.preprocessor.close()
        del thread_local.preprocessor
    if hasattr(thread_local, 'model'):
        del thread_local.model


class TaskManager:
    def __init__(self, max_workers: int = 4, max_tasks: int = 1000, task_ttl: int = 300):
        self.max_workers = max_workers
        self.max_tasks = max_tasks
        self.task_ttl = task_ttl
        self._tasks: Dict[str, Task] = {}
        self._lock = threading.RLock()
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="inference-worker",
            initializer=self._init_worker
        )
        self._cleanup_thread = threading.Thread(
            target=self._cleanup_loop,
            daemon=True,
            name="task-cleanup"
        )
        self._cleanup_thread.start()

    def _init_worker(self):
        get_thread_local_resources()

    def _cleanup_loop(self):
        while True:
            time.sleep(60)
            self._cleanup_expired_tasks()

    def _cleanup_expired_tasks(self):
        now = time.time()
        with self._lock:
            expired_ids = [
                task_id for task_id, task in self._tasks.items()
                if task.completed_at and (now - task.completed_at > self.task_ttl)
            ]
            for task_id in expired_ids:
                del self._tasks[task_id]

    def submit_task(self, target_image_data: bytes, source_image_data: bytes) -> str:
        with self._lock:
            if len(self._tasks) >= self.max_tasks:
                raise RuntimeError("Server is busy, please try again later")
            
            task_id = str(uuid.uuid4())
            task = Task(task_id=task_id)
            self._tasks[task_id] = task
        
        self._executor.submit(
            self._process_task,
            task_id,
            target_image_data,
            source_image_data
        )
        
        return task_id

    def _process_task(self, task_id: str, target_image_data: bytes, source_image_data: bytes):
        task = self._get_task(task_id)
        if not task:
            return
        
        try:
            with self._lock:
                task.status = TaskStatus.PROCESSING
                task.started_at = time.time()
            
            preprocessor, model = get_thread_local_resources()
            
            target = self._read_image_from_bytes(target_image_data)
            source = self._read_image_from_bytes(source_image_data)
            
            target_tensor, target_aligned, target_landmarks, target_quality = preprocessor.preprocess(target)
            source_tensor, source_aligned, source_landmarks, source_quality = preprocessor.preprocess(source)
            
            if not target_quality.is_valid:
                self._fail_task(task_id, target_quality.error_message, target_quality.error_code)
                return
            
            if not source_quality.is_valid:
                self._fail_task(task_id, source_quality.error_message, source_quality.error_code)
                return
            
            output_tensor = model.infer(target_tensor, source_tensor)
            
            result_image = preprocessor.postprocess(output_tensor, target, target_landmarks)
            
            result_bytes = self._encode_image(result_image)
            result_base64 = base64.b64encode(result_bytes).decode('utf-8')
            
            target_aligned_bytes = self._encode_image(target_aligned)
            source_aligned_bytes = self._encode_image(source_aligned)
            
            with self._lock:
                task.status = TaskStatus.COMPLETED
                task.completed_at = time.time()
                task.mock_mode = model.use_mock
                task.result = {
                    "success": True,
                    "mock_mode": model.use_mock,
                    "result": f"data:image/png;base64,{result_base64}",
                    "target_aligned": f"data:image/png;base64,{base64.b64encode(target_aligned_bytes).decode('utf-8')}",
                    "source_aligned": f"data:image/png;base64,{base64.b64encode(source_aligned_bytes).decode('utf-8')}",
                    "target_landmarks_detected": target_landmarks is not None,
                    "source_landmarks_detected": source_landmarks is not None
                }
                
        except Exception as e:
            self._fail_task(task_id, f"处理失败: {str(e)}", "INFERENCE_ERROR")

    def _fail_task(self, task_id: str, error_message: str, error_code: str):
        task = self._get_task(task_id)
        if task:
            with self._lock:
                task.status = TaskStatus.FAILED
                task.completed_at = time.time()
                task.error = error_message
                task.error_code = error_code

    def _get_task(self, task_id: str) -> Optional[Task]:
        with self._lock:
            return self._tasks.get(task_id)

    def get_task_status(self, task_id: str) -> Optional[Dict]:
        task = self._get_task(task_id)
        if not task:
            return None
        
        with self._lock:
            response = {
                "task_id": task.task_id,
                "status": task.status.value,
                "created_at": task.created_at,
                "started_at": task.started_at,
                "completed_at": task.completed_at,
                "mock_mode": task.mock_mode
            }
            
            if task.status == TaskStatus.COMPLETED:
                response.update(task.result)
                response["processing_time"] = (
                    task.completed_at - task.started_at
                    if task.completed_at and task.started_at
                    else None
                )
            elif task.status == TaskStatus.FAILED:
                response["success"] = False
                response["error"] = task.error
                response["error_code"] = task.error_code
            elif task.status == TaskStatus.PROCESSING and task.started_at:
                response["elapsed_time"] = time.time() - task.started_at
            
            return response

    def get_queue_size(self) -> Dict:
        with self._lock:
            pending = sum(1 for t in self._tasks.values() if t.status == TaskStatus.PENDING)
            processing = sum(1 for t in self._tasks.values() if t.status == TaskStatus.PROCESSING)
            completed = sum(1 for t in self._tasks.values() if t.status == TaskStatus.COMPLETED)
            failed = sum(1 for t in self._tasks.values() if t.status == TaskStatus.FAILED)
            
            return {
                "max_workers": self.max_workers,
                "max_tasks": self.max_tasks,
                "total_tasks": len(self._tasks),
                "pending": pending,
                "processing": processing,
                "completed": completed,
                "failed": failed
            }

    def shutdown(self):
        for _ in range(self.max_workers):
            try:
                self._executor.submit(cleanup_thread_local_resources)
            except RuntimeError:
                pass
        self._executor.shutdown(wait=True)

    @staticmethod
    def _read_image_from_bytes(image_data: bytes) -> np.ndarray:
        image = Image.open(io.BytesIO(image_data))
        image = np.array(image.convert('RGB'))
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        return image

    @staticmethod
    def _encode_image(image: np.ndarray, format: str = 'PNG') -> bytes:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(image)
        buffer = io.BytesIO()
        pil_image.save(buffer, format=format)
        return buffer.getvalue()


task_manager = TaskManager(max_workers=4, max_tasks=1000, task_ttl=300)
