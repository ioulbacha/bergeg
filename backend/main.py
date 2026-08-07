import os
import json
from typing import List, Optional

from fastapi import FastAPI, Depends, HTTPException, status
from pydantic import BaseModel, ConfigDict
from sqlalchemy.orm import Session
from sqlalchemy import text
from celery import Celery
import redis

import models
from database import SessionLocal, engine, get_db

# Initialize database tables automatically on launch
models.Base.metadata.create_all(bind=engine)

app = FastAPI(title="YOLO Smart Mobility Backend API")

# --- 🚀 GLOBAL SETTINGS & SERVICES ---
CELERY_BROKER_URL = os.getenv("REDIS_URL", "redis://redis:6379/0")
DATA_DIR = "/data"
MAPPING_FILE = os.path.join(DATA_DIR, "metadata_mappings.json")

# Connection instances
celery_client = Celery('tasks', broker=CELERY_BROKER_URL)
redis_client = redis.Redis.from_url(CELERY_BROKER_URL, decode_responses=True)

# --- PYDANTIC SCHEMAS ---

class CameraLink(BaseModel):
    name: str
    url: str

class CameraResponse(BaseModel):
    id: int
    name: str
    url: str
    status: str
    hours_recorded: float

    model_config = ConfigDict(from_attributes=True)

class PipelineCommandRequest(BaseModel):
    camera_id: int
    url: Optional[str] = None

class DataManagementRequest(BaseModel):
    camera_id: int
    model_name: str  # e.g., "yolov8", "yolov5"
    action: str  # e.g., "import", "delete", "finetune"

class PipelineConfig(BaseModel):
    zip_interval_hours: int
    detection_threshold: float

class VideoCompileRequest(BaseModel):
    camera_id: str
    fps: int = 5


# --- HELPER FUNCTIONS ---

def sync_camera_status(camera_id: int, status_str: str, db: Session):
    """Syncs state to both PostgreSQL (persistence) and Redis (real-time worker loop)."""
    db_camera = db.query(models.Camera).filter(models.Camera.id == camera_id).first()
    if not db_camera:
        raise HTTPException(status_code=404, detail=f"Camera {camera_id} not found")

    db_camera.status = status_str
    db.commit()

    # Fast key readout for background worker loop
    redis_client.set(f"camera:{camera_id}:status", status_str)
    return db_camera


# --- API ENDPOINTS ---

@app.post("/cameras/", response_model=CameraResponse, status_code=status.HTTP_201_CREATED)
def add_camera(camera_data: CameraLink, db: Session = Depends(get_db)):
    """Registers new camera and dispatches video stream worker."""
    db_camera = models.Camera(name=camera_data.name, url=camera_data.url, status="active")
    db.add(db_camera)
    db.commit()
    db.refresh(db_camera)

    # Set initial state in Redis
    redis_client.set(f"camera:{db_camera.id}:status", "active")

    try:
        celery_client.send_task(
            "tasks.process_video_stream", 
            args=[db_camera.id, db_camera.url]
        )
    except Exception as e:
        print(f"[Error] Failed to dispatch Celery task for camera {db_camera.id}: {e}")

    return db_camera


@app.get("/cameras/stats", response_model=List[CameraResponse])
def get_camera_stats(db: Session = Depends(get_db)):
    """Fetches real-time status and telemetry records for all cameras."""
    return db.query(models.Camera).all()


@app.put("/config")
def update_config(config: PipelineConfig):
    """Updates dynamic processing configurations in Redis."""
    config_dict = {
        "zip_interval_hours": config.zip_interval_hours,
        "detection_threshold": config.detection_threshold
    }
    redis_client.set("pipeline_global_config", json.dumps(config_dict))
    return {"status": "updated", "config": config_dict}


# --- PIPELINE CONTROLS ---

@app.post("/pipeline/start")
def start_pipeline(payload: PipelineCommandRequest, db: Session = Depends(get_db)):
    """Resumes processing for a target camera pipeline."""
    camera = sync_camera_status(payload.camera_id, "active", db)
    return {"status": "success", "message": f"Camera {camera.id} pipeline started."}


@app.post("/pipeline/pause")
def pause_pipeline(payload: PipelineCommandRequest, db: Session = Depends(get_db)):
    """Pauses frame ingestion for a target camera pipeline."""
    camera = sync_camera_status(payload.camera_id, "paused", db)
    return {"status": "success", "message": f"Camera {camera.id} pipeline paused."}


@app.post("/pipeline/stop")
def stop_pipeline(payload: PipelineCommandRequest, db: Session = Depends(get_db)):
    """Stops and terminates processing for a target camera pipeline."""
    camera = sync_camera_status(payload.camera_id, "stopped", db)
    return {"status": "success", "message": f"Camera {camera.id} pipeline stopped."}
####
import os
import shutil
import logging
from pathlib import Path
from fastapi import FastAPI, Depends, HTTPException, status
from pydantic import BaseModel
from sqlalchemy.orm import Session

# Setup logging
logger = logging.getLogger(__name__)

class DataManagementRequest(BaseModel):
    camera_id: int
    model_name: str  # e.g., "yolov8", "yolov5", "SegFormer"
    action: str      # e.g., "import", "delete", "finetune"


# Define standard container volume paths
# Inside Docker containers, mapped volumes usually reside at /app/data or /workspace/data
from pathlib import Path
import os

# Resolves both relative/tilde paths and container mount paths safely
SOURCE_DATA_BASE = Path(os.getenv("SOURCE_DATA_DIR", "~/yolo-smart-mobility/data")).expanduser().resolve()
TARGET_DATA_BASE = Path(os.getenv("TARGET_DATA_DIR", "~/yolo-smart-mobility/data")).expanduser().resolve()

SOURCE_MODELS_BASE = Path(os.getenv("SOURCE_MODELS_DIR", "~/my-ml-workspace/models")).expanduser().resolve()
TARGET_MODELS_BASE = Path(os.getenv("TARGET_MODELS_DIR", "~/yolo-smart-mobility/models")).expanduser().resolve()

@app.post("/preprocess-to-mlm/transfer")
def transfer_data(payload: DataManagementRequest, db: Session = Depends(get_db)):
    """
    Transfers, manages, or deletes preprocessed dataset files for ML training pipelines.
    """
    camera_id = payload.camera_id
    model_name = payload.model_name
    action = payload.action.lower()

    # Define camera specific source and target paths
    #camera_str = f"cam_{camera_id}" if isinstance(camera_id, int) else str(camera_id)
    camera_str =f"camera_{camera_id}"
        # # Target directory mapping based on model type
        # if model_name in ["yolov8", "yolov5","YOLO"]:
        #     target_dir = TARGET_DATA_BASE / "YOLOMasks" / "YOLO" / camera_str
        # elif model_name == "SegFormer":
        #     target_dir = TARGET_DATA_BASE / "YOLOMasks" / "SegFormer" / camera_str
        # else:
        #     raise HTTPException(
        #         status_code=status.HTTP_400_BAD_REQUEST,
        #         detail=f"Invalid model name '{model_name}'. Must be 'yolov8', 'yolov5', or 'SegFormer'."
        #     )

    # Source directory for preprocessed images/masks of this camera
    #source_dir = SOURCE_DATA_BASE / camera_str

    # =========================================================================
    # ACTION: IMPORT (Translates the terminal bash copy & permissions script)
    # =========================================================================
    if action == "import":

        if model_name == "SegFormer":
            # For SegFormer, we expect a specific subdirectory structure
            #source_dir = source_dir / "SegFormer"  # e.g., /app/data/cam_01/SegFormer
            source_path = SOURCE_MODELS_BASE / "SegFormer" / camera_str
            target_path = TARGET_MODELS_BASE / "SegFormer" / camera_str
        elif model_name =="YOLO":

            source_path = SOURCE_MODELS_BASE / "YOLO" / camera_str
            target_path = TARGET_MODELS_BASE / "YOLO" / camera_str

        # Check if source data actually exists
        if not source_path.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Source directory '{source_path}' does not exist for camera {camera_id}."
            )
        if not target_path.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Target directory '{target_path}' does not exist for camera {camera_id}."
            )
        try:
            # 1. Clean out target directory if it already exists (translates: rm -rf data/*)
            if target_path.exists():
                logger.info(f"Cleaning existing target directory: {target_path}")
                shutil.rmtree(target_path)

            # 2. Create target folder structure (translates: mkdir -p $TARGET_DIR)
            target_path.mkdir(parents=True, exist_ok=True)
            logger.info(f"Target directory verified/created: {target_path}")

            # 3. Copy contents from source to target (translates: cp -r $SOURCE_DIR/* $TARGET_DIR/)
            logger.info(f"Copying preprocessed data from {source_path} -> {target_path}...")
            for item in source_path.iterdir():
                dest = target_path / item.name
                if item.is_dir():
                    shutil.copytree(item, dest, dirs_exist_ok=True)
                else:
                    shutil.copy2(item, dest)

            # 4. Recursively fix permissions (translates: chmod -R 777)
            logger.info("Setting read/write/execute permissions on target directory...")
            for root, dirs, files in os.walk(target_path):
                for d in dirs:
                    os.chmod(os.path.join(root, d), 0o777)
                for f in files:
                    os.chmod(os.path.join(root, f), 0o777)
            os.chmod(target_path, 0o777)

            return {
                "status": "success",
                "action": "import",
                "camera_id": camera_id,
                "model_name": model_name,
                "source_dir": str(source_path),
                "target_dir": str(target_path),
                "message": f"Successfully transferred preprocessed data for camera {camera_id} to {model_name} workspace."
            }

        except Exception as e:
            logger.error(f"Failed to transfer data: {str(e)}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Data transfer failed: {str(e)}"
            )

    # =========================================================================
    # ACTION: DELETE
    # =========================================================================
    elif action == "delete":
        if model_name == "SegFormer":
            # For SegFormer, we expect a specific subdirectory structure
            #source_dir = source_dir / "SegFormer"  # e.g., /app/data/cam_01/SegFormer
            #source__path = SOURCE_MODELS_BASE / "SegFormer" / camera_str
            target_path = TARGET_MODELS_BASE / "SegFormer" / camera_str
        elif model_name =="YOLO":

           # source_path = SOURCE_MODELS_BASE / "YOLO" / camera_str
            target_path = TARGET_MODELS_BASE / "YOLO" / camera_str

        # Check if source data actually exists

        if not target_path.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Target directory '{target_path}' does not exist for camera {camera_id}."
            )
        
        try:
            if target_path.exists():
                shutil.rmtree(target_path)
                logger.info(f"Deleted dataset directory: {target_path}")
                return {
                    "status": "success",
                    "action": "delete",
                    "camera_id": camera_id,
                    "model_name": model_name,
                    "target_dir": str(target_path),
                    "message": f"Successfully deleted data for camera {camera_id} in {model_name}."
                }
            else:
                return {
                    "status": "ignored",
                    "action": "delete",
                    "message": f"Directory {target_path} did not exist."
                }
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to delete directory {target_path}: {str(e)}"
            )

    # =========================================================================
    # ACTION: FINETUNE (Triggers downstream fine-tuning job)
    # =========================================================================
    elif action == "finetune":
        if model_name == "SegFormer":
            # For SegFormer, we expect a specific subdirectory structure
            #source_dir = source_dir / "SegFormer"  # e.g., /app/data/cam_01/SegFormer
            source_path = SOURCE_DATA_BASE / "SegFormer" / camera_str
            target_path = TARGET_DATA_BASE / "SegFormer" / camera_str
        elif model_name =="YOLO":

            source_path = SOURCE_MODELS_BASE / "YOLO" / camera_str
            target_path = TARGET_MODELS_BASE / "YOLO" / camera_str
        if not target_path.exists() or not any(target_path.iterdir()):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Cannot trigger fine-tuning. Data path '{target_path}' is empty or does not exist. Import data first."
            )

        # Trigger Celery fine-tuning task asynchronously
        # from tasks import trigger_segformer_finetuning, trigger_yolo_finetuning
        # task = trigger_segformer_finetuning.delay(camera_id=camera_id, data_path=str(target_dir))

        return {
            "status": "initiated",
            "action": "finetune",
            "camera_id": camera_id,
            "model_name": model_name,
            "data_path": str(target_path),
            "message": f"Fine-tuning job queued for camera {camera_id} with model {model_name}."
        }

    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid action '{action}'. Must be 'import', 'delete', or 'finetune'."
        )
# exemple curl command to test the endpoint:
# curl -X POST "http://localhost:8000/preprocess-to-mlm/transfer" -H "Content-Type: application/json" -d '{"camera_id": 1, "model_name": "SegFormer", "action": "import"}'

########### data management endpoints #########
#### transfer like this :
# --- ASYNC COMPILATION ROUTE ---

@app.post("/pipeline/compile_video")
def compile_video_history(request: VideoCompileRequest):
    """Triggers worker compilation job to stitch image frames into video."""
    if not os.path.exists(MAPPING_FILE):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, 
            detail="Metadata registry tracking records not found."
        )

    try:
        task = celery_client.send_task(
            "tasks.compile_pipeline_video",
            args=[request.camera_id, request.fps]
        )

        expected_output_path = os.path.join(
            DATA_DIR, "raw", "animation", str(request.camera_id), "pipeline_history.mp4"
        )

        return {
            "status": "queued",
            "task_id": task.id,
            "saved_path": expected_output_path
        }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, 
            detail=f"Failed to submit task to worker: {str(e)}"
        )