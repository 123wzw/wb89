import io
import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException, Path
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import Response, JSONResponse
from PIL import Image

from .preprocess import FacePreprocessor, FaceQualityResult
from .inference import get_model
from .tasks import task_manager, TaskStatus

app = FastAPI(
    title="AI Expression Swap Service",
    description="人脸表情替换服务 - 将源图片的表情迁移到目标图片上",
    version="1.1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="static"), name="static")

preprocessor = FacePreprocessor(target_size=(256, 256))
model = get_model(model_dir="models", use_gpu=False)


def read_image(file: UploadFile) -> np.ndarray:
    try:
        image_data = file.file.read()
        image = Image.open(io.BytesIO(image_data))
        image = np.array(image.convert('RGB'))
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        return image
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {str(e)}")


def encode_image(image: np.ndarray, format: str = 'PNG') -> bytes:
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(image)
    buffer = io.BytesIO()
    pil_image.save(buffer, format=format)
    return buffer.getvalue()


@app.get("/")
async def root():
    return {
        "service": "AI Expression Swap Service",
        "version": "1.1.0",
        "features": [
            "同步接口 (POST /swap, POST /swap-json)",
            "异步接口 (POST /swap-async, GET /task/{task_id})",
            "人脸关键点质量校验",
            "ONNX Runtime 推理加速",
            "线程池并发处理"
        ],
        "endpoints": {
            "POST /swap": "同步表情替换接口（返回图片）",
            "POST /swap-json": "同步表情替换接口（返回JSON）",
            "POST /swap-async": "异步表情替换接口（返回任务ID）",
            "GET /task/{task_id}": "查询异步任务状态和结果",
            "GET /queue": "查看任务队列状态",
            "GET /health": "健康检查",
            "GET /static/index.html": "Web 测试页面"
        }
    }


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "model_loaded": not model.use_mock,
        "mock_mode": model.use_mock,
        "input_shape": model.get_input_shape()
    }


@app.post("/swap")
async def swap_expression(
    target_image: UploadFile = File(..., description="目标图片 - 要替换表情的人脸图片"),
    source_image: UploadFile = File(..., description="源图片 - 提供表情参考的人脸图片")
):
    try:
        target = read_image(target_image)
        source = read_image(source_image)
        
        target_tensor, target_aligned, target_landmarks, target_quality = preprocessor.preprocess(target)
        source_tensor, source_aligned, source_landmarks, source_quality = preprocessor.preprocess(source)
        
        if not target_quality.is_valid:
            return JSONResponse(
                status_code=400,
                content={
                    "error": target_quality.error_message,
                    "error_code": target_quality.error_code
                }
            )
        
        if not source_quality.is_valid:
            return JSONResponse(
                status_code=400,
                content={
                    "error": source_quality.error_message,
                    "error_code": source_quality.error_code
                }
            )
        
        output_tensor = model.infer(target_tensor, source_tensor)
        
        result = preprocessor.postprocess(output_tensor, target, target_landmarks)
        
        result_bytes = encode_image(result, format='PNG')
        
        return Response(
            content=result_bytes,
            media_type="image/png",
            headers={
                "Content-Disposition": "attachment; filename=result.png",
                "X-Mock-Mode": str(model.use_mock).lower()
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": f"处理失败: {str(e)}"}
        )


@app.post("/swap-json")
async def swap_expression_json(
    target_image: UploadFile = File(..., description="目标图片"),
    source_image: UploadFile = File(..., description="源图片")
):
    try:
        target = read_image(target_image)
        source = read_image(source_image)
        
        target_tensor, target_aligned, target_landmarks, target_quality = preprocessor.preprocess(target)
        source_tensor, source_aligned, source_landmarks, source_quality = preprocessor.preprocess(source)
        
        if not target_quality.is_valid:
            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "error": target_quality.error_message,
                    "error_code": target_quality.error_code
                }
            )
        
        if not source_quality.is_valid:
            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "error": source_quality.error_message,
                    "error_code": source_quality.error_code
                }
            )
        
        output_tensor = model.infer(target_tensor, source_tensor)
        
        result = preprocessor.postprocess(output_tensor, target, target_landmarks)
        
        result_bytes = encode_image(result, format='PNG')
        import base64
        result_base64 = base64.b64encode(result_bytes).decode('utf-8')
        
        target_aligned_bytes = encode_image(target_aligned, format='PNG')
        source_aligned_bytes = encode_image(source_aligned, format='PNG')
        
        return {
            "success": True,
            "mock_mode": model.use_mock,
            "result": f"data:image/png;base64,{result_base64}",
            "target_aligned": f"data:image/png;base64,{base64.b64encode(target_aligned_bytes).decode('utf-8')}",
            "source_aligned": f"data:image/png;base64,{base64.b64encode(source_aligned_bytes).decode('utf-8')}",
            "target_landmarks_detected": target_landmarks is not None,
            "source_landmarks_detected": source_landmarks is not None
        }
        
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"success": False, "error": f"处理失败: {str(e)}"}
        )


@app.post("/swap-async")
async def swap_expression_async(
    target_image: UploadFile = File(..., description="目标图片 - 要替换表情的人脸图片"),
    source_image: UploadFile = File(..., description="源图片 - 提供表情参考的人脸图片")
):
    try:
        target_data = target_image.file.read()
        source_data = source_image.file.read()
        
        if len(target_data) == 0:
            return JSONResponse(
                status_code=400,
                content={"success": False, "error": "目标图片为空", "error_code": "EMPTY_IMAGE"}
            )
        
        if len(source_data) == 0:
            return JSONResponse(
                status_code=400,
                content={"success": False, "error": "源图片为空", "error_code": "EMPTY_IMAGE"}
            )
        
        try:
            Image.open(io.BytesIO(target_data)).verify()
            Image.open(io.BytesIO(source_data)).verify()
        except Exception as e:
            return JSONResponse(
                status_code=400,
                content={"success": False, "error": f"无效的图片文件: {str(e)}", "error_code": "INVALID_IMAGE"}
            )
        
        try:
            task_id = task_manager.submit_task(target_data, source_data)
        except RuntimeError as e:
            return JSONResponse(
                status_code=503,
                content={"success": False, "error": str(e), "error_code": "SERVER_BUSY"}
            )
        
        return {
            "success": True,
            "task_id": task_id,
            "status": TaskStatus.PENDING.value,
            "poll_url": f"/task/{task_id}",
            "message": "任务已提交，请使用 task_id 轮询获取结果"
        }
        
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"success": False, "error": f"提交任务失败: {str(e)}", "error_code": "SUBMIT_ERROR"}
        )


@app.get("/task/{task_id}")
async def get_task_status(
    task_id: str = Path(..., description="任务ID，由 /swap-async 接口返回")
):
    task_status = task_manager.get_task_status(task_id)
    
    if task_status is None:
        return JSONResponse(
            status_code=404,
            content={
                "success": False,
                "error": "任务不存在或已过期",
                "error_code": "TASK_NOT_FOUND"
            }
        )
    
    return task_status


@app.get("/queue")
async def get_queue_status():
    return task_manager.get_queue_size()


@app.on_event("shutdown")
async def shutdown_event():
    preprocessor.close()
    task_manager.shutdown()
