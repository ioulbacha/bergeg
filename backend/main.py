import os
import json
import base64
import hashlib
import hmac
import secrets
import smtplib
import datetime
import shutil
import uuid
from pathlib import Path
from typing import List, Optional, Literal

from fastapi import FastAPI, Depends, HTTPException, status, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator
from sqlalchemy.orm import Session
from sqlalchemy import inspect, text
from celery import Celery
import redis

import models
from database import SessionLocal, engine, get_db
# Initialize database tables automatically on launch
models.Base.metadata.create_all(bind=engine)


def ensure_camera_registration_schema():
    """Apply the small, backwards-compatible camera-registration migration.

    This project does not yet use a migration runner. `create_all` creates new
    tables but does not add columns to an existing cameras table, so perform the
    additive migration here and give every older row a public identifier.
    """
    columns = {column["name"] for column in inspect(engine).get_columns("cameras")}
    additions = {
        "camera_uid": "VARCHAR(36)",
        "city": "VARCHAR",
        "country": "VARCHAR",
        "postal_code": "VARCHAR",
    }
    with engine.begin() as connection:
        for column, definition in additions.items():
            if column not in columns:
                connection.execute(text(f"ALTER TABLE cameras ADD COLUMN {column} {definition}"))
        rows_without_uid = connection.execute(
            text("SELECT id FROM cameras WHERE camera_uid IS NULL OR camera_uid = ''")
        ).scalars().all()
        for camera_id in rows_without_uid:
            connection.execute(
                text("UPDATE cameras SET camera_uid = :camera_uid WHERE id = :id"),
                {"camera_uid": str(uuid.uuid4()), "id": camera_id},
            )
        connection.execute(text("CREATE UNIQUE INDEX IF NOT EXISTS ix_cameras_camera_uid ON cameras (camera_uid)"))


ensure_camera_registration_schema()

app = FastAPI(title="YOLO Smart Mobility Backend API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "http://localhost:5173,http://localhost:8501").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- 🚀 GLOBAL SETTINGS & SERVICES ---
CELERY_BROKER_URL = os.getenv("REDIS_URL", "redis://redis:6379/0")
DATA_DIR = "/data"
MAPPING_FILE = os.path.join(DATA_DIR, "metadata_mappings.json")
AUTH_SECRET = os.getenv("AUTH_SECRET", "replace-this-development-secret")
OTP_TTL_MINUTES = int(os.getenv("OTP_TTL_MINUTES", "10"))
app.mount("/files", StaticFiles(directory=DATA_DIR, check_dir=False), name="files")

# Connection instances
celery_client = Celery('tasks', broker=CELERY_BROKER_URL, backend=CELERY_BROKER_URL)
redis_client = redis.Redis.from_url(CELERY_BROKER_URL, decode_responses=True)

# --- PYDANTIC SCHEMAS ---

class CameraLink(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    url: str = Field(min_length=1, max_length=2048)
    city: str = Field(min_length=1, max_length=255)
    country: str = Field(min_length=1, max_length=255)
    postal_code: str = Field(min_length=1, max_length=32)

    @field_validator("name", "url", "city", "country", "postal_code")
    @classmethod
    def reject_blank_values(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("This field cannot be blank.")
        return value

class CameraResponse(BaseModel):
    id: int
    camera_uid: str
    name: str
    url: str
    city: Optional[str] = None
    country: Optional[str] = None
    postal_code: Optional[str] = None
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
    max_concurrent_cameras: int = Field(default=4, ge=1, le=25)

class CameraPipelineConfig(BaseModel):
    detection_threshold: float = Field(default=0.25, ge=0.1, le=1.0)
    labelme_mask_enabled: bool = True
    labelme_mask_style: Literal["normal", "inverted"] = "normal"
    labelme_visualization_input: Literal["raw", "labelme"] = "labelme"
    segformer_enabled: bool = True
    segformer_input: Literal["raw", "labelme"] = "labelme"
    segformer_visualization_input: Literal["raw", "labelme", "segformer"] = "segformer"
    segformer_mask_style: Literal["normal", "inverted"] = "normal"
    temporal_average_enabled: bool = True
    temporal_average_input: Literal["raw", "labelme", "segformer"] = "segformer"
    temporal_average_visualization_input: Literal["raw", "labelme", "segformer", "averaged"] = "averaged"
    temporal_average_mask_style: Literal["normal", "inverted"] = "normal"
    temporal_average_frames: int = Field(default=12, ge=2, le=200)
    temporal_presence_ratio: float = Field(default=0.7, ge=0.05, le=1.0)
    detection_input: Literal["raw", "labelme", "segformer", "averaged"] = "averaged"
    visualization_input: Literal["raw", "labelme", "segformer", "averaged", "results"] = "results"
    tracking_enabled: bool = True
    tracking_overlap_threshold: float = Field(default=0.95, ge=0.05, le=1.0)
    tracking_max_gap_seconds: float = Field(default=75.0, ge=1.0, le=600.0)
    tracking_box_presence_ratio: float = Field(default=0.05, ge=0.0, le=1.0)
    # Four or more matching points: [image_x, image_y] -> [meters_x, meters_y].
    ground_plane_image_points: List[List[float]] = Field(default_factory=list)
    ground_plane_world_points: List[List[float]] = Field(default_factory=list)
    night_start: str = "18:00"
    night_end: str = "06:00"
    night_gamma: float = Field(default=0.72, gt=0.1, le=3.0)
    night_clahe_clip: float = Field(default=2.0, gt=0.1, le=10.0)
    auto_dark_luma_threshold: Optional[float] = Field(default=45.0, ge=0, le=255)

class VideoCompileRequest(BaseModel):
    camera_id: str
    fps: int = 5

class SignupRequest(BaseModel):
    email: EmailStr
    password: str

class VerifyOtpRequest(BaseModel):
    email: EmailStr
    otp: str

class LoginRequest(BaseModel):
    email: EmailStr
    password: str

class FleetCommandRequest(BaseModel):
    camera_ids: List[int]

class LabelMeAnnotationRequest(BaseModel):
    annotation: dict

class TrainingClassesRequest(BaseModel):
    classes: List[str]

class ModelActionRequest(BaseModel):
    filename: str

class ModelUploadRequest(ModelActionRequest):
    content_base64: str

class YoloTrainingRequest(BaseModel):
    base_model: str
    epochs: int = Field(default=50, ge=1, le=1000)
    image_size: int = Field(default=640, ge=128, le=2048)


def _hash_password(password: str, salt: str | None = None, enforce_length: bool = True) -> str:
    if enforce_length and len(password) < 10:
        raise HTTPException(status_code=400, detail="Password must be at least 10 characters.")
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 310000)
    return f"{salt}${base64.b64encode(digest).decode()}"


def _verify_password(password: str, encoded: str) -> bool:
    salt, expected = encoded.split("$", 1)
    return hmac.compare_digest(_hash_password(password, salt, enforce_length=False), encoded)


def _token_for(user: models.User) -> str:
    payload = {"sub": user.id, "email": user.email, "exp": int((datetime.datetime.utcnow() + datetime.timedelta(hours=12)).timestamp())}
    body = base64.urlsafe_b64encode(json.dumps(payload).encode()).decode().rstrip("=")
    signature = hmac.new(AUTH_SECRET.encode(), body.encode(), hashlib.sha256).hexdigest()
    return f"{body}.{signature}"


def require_user(authorization: Optional[str] = Header(default=None)):
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Authentication required")
    try:
        body, signature = authorization[7:].split(".", 1)
        valid = hmac.new(AUTH_SECRET.encode(), body.encode(), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(signature, valid):
            raise ValueError()
        data = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
        if data["exp"] < int(datetime.datetime.utcnow().timestamp()):
            raise ValueError()
        return data
    except Exception:
        raise HTTPException(status_code=401, detail="Invalid or expired session")


def _send_otp(email: str, otp: str):
    """Send with SMTP when configured; development logs the code instead."""
    smtp_host = os.getenv("SMTP_HOST")
    if not smtp_host:
        print(f"[DEV ONLY] Verification OTP for {email}: {otp}")
        return
    with smtplib.SMTP(smtp_host, int(os.getenv("SMTP_PORT", "587"))) as server:
        if os.getenv("SMTP_TLS", "true").lower() == "true":
            server.starttls()
        if os.getenv("SMTP_USER"):
            server.login(os.getenv("SMTP_USER"), os.getenv("SMTP_PASSWORD", ""))
        server.sendmail(os.getenv("SMTP_FROM", "noreply@example.com"), [email], f"Subject: Verify your Smart Mobility account\n\nYour verification code is {otp}. It expires in {OTP_TTL_MINUTES} minutes.")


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


@app.post("/auth/signup", status_code=status.HTTP_201_CREATED)
def signup(payload: SignupRequest, db: Session = Depends(get_db)):
    email = payload.email.lower()
    user = db.query(models.User).filter(models.User.email == email).first()
    if user and user.is_verified:
        raise HTTPException(status_code=409, detail="An account already exists for this email.")
    otp = f"{secrets.randbelow(1_000_000):06d}"
    if not user:
        user = models.User(email=email, password_hash=_hash_password(payload.password))
        db.add(user)
    else:
        user.password_hash = _hash_password(payload.password)
    user.is_verified = False
    user.otp_code_hash = _hash_password(otp, enforce_length=False)
    user.otp_expires_at = datetime.datetime.utcnow() + datetime.timedelta(minutes=OTP_TTL_MINUTES)
    db.commit()
    _send_otp(email, otp)
    return {"message": "Verification code sent. Check your email."}


@app.post("/auth/verify")
def verify_signup(payload: VerifyOtpRequest, db: Session = Depends(get_db)):
    user = db.query(models.User).filter(models.User.email == payload.email.lower()).first()
    if not user or not user.otp_code_hash or not user.otp_expires_at or user.otp_expires_at < datetime.datetime.utcnow():
        raise HTTPException(status_code=400, detail="Verification code is invalid or expired.")
    if not _verify_password(payload.otp, user.otp_code_hash):
        raise HTTPException(status_code=400, detail="Verification code is invalid or expired.")
    user.is_verified = True
    user.otp_code_hash = None
    user.otp_expires_at = None
    db.commit()
    return {"token": _token_for(user), "user": {"email": user.email}}


@app.post("/auth/login")
def login(payload: LoginRequest, db: Session = Depends(get_db)):
    user = db.query(models.User).filter(models.User.email == payload.email.lower()).first()
    if not user or not _verify_password(payload.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Incorrect email or password.")
    if not user.is_verified:
        raise HTTPException(status_code=403, detail="Verify your email before signing in.")
    return {"token": _token_for(user), "user": {"email": user.email}}


# --- API ENDPOINTS ---

@app.post("/cameras/", response_model=CameraResponse, status_code=status.HTTP_201_CREATED)
def add_camera(camera_data: CameraLink, db: Session = Depends(get_db), user=Depends(require_user)):
    """Registers new camera and dispatches video stream worker."""
    db_camera = models.Camera(
        name=camera_data.name.strip(),
        url=camera_data.url.strip(),
        city=camera_data.city.strip(),
        country=camera_data.country.strip(),
        postal_code=camera_data.postal_code.strip(),
        status="active",
    )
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
        # Do not advertise an active camera when no worker was queued.
        sync_camera_status(db_camera.id, "stopped", db)

    return db_camera


@app.get("/cameras/stats", response_model=List[CameraResponse])
def get_camera_stats(db: Session = Depends(get_db), user=Depends(require_user)):
    """Fetches real-time status and telemetry records for all cameras."""
    return db.query(models.Camera).all()


@app.put("/config")
def update_config(config: PipelineConfig, user=Depends(require_user)):
    """Updates dynamic processing configurations in Redis."""
    config_dict = {
        "max_concurrent_cameras": config.max_concurrent_cameras,
    }
    redis_client.set("pipeline_global_config", json.dumps(config_dict))
    return {"status": "updated", "config": config_dict}


@app.get("/config", response_model=PipelineConfig)
def get_config(user=Depends(require_user)):
    """Return live fleet-capacity and pipeline settings for the admin UI."""
    saved = redis_client.get("pipeline_global_config")
    return PipelineConfig(**json.loads(saved)) if saved else PipelineConfig()


@app.get("/cameras/{camera_id}/pipeline-config", response_model=CameraPipelineConfig)
def get_camera_pipeline_config(camera_id: int, db: Session = Depends(get_db), user=Depends(require_user)):
    if not db.query(models.Camera).filter(models.Camera.id == camera_id).first():
        raise HTTPException(status_code=404, detail="Camera not found")
    saved = redis_client.get(f"camera:{camera_id}:pipeline_config")
    return CameraPipelineConfig(**json.loads(saved)) if saved else CameraPipelineConfig()


@app.put("/cameras/{camera_id}/pipeline-config")
def update_camera_pipeline_config(camera_id: int, config: CameraPipelineConfig, db: Session = Depends(get_db), user=Depends(require_user)):
    if not db.query(models.Camera).filter(models.Camera.id == camera_id).first():
        raise HTTPException(status_code=404, detail="Camera not found")
    config_dict = config.model_dump()
    redis_client.set(f"camera:{camera_id}:pipeline_config", json.dumps(config_dict))
    return {"status": "updated", "config": config_dict}


# --- PIPELINE CONTROLS ---

@app.post("/pipeline/start")
def start_pipeline(payload: PipelineCommandRequest, db: Session = Depends(get_db), user=Depends(require_user)):
    """Resumes processing for a target camera pipeline."""
    existing = db.query(models.Camera).filter(models.Camera.id == payload.camera_id).first()
    was_stopped = existing is not None and existing.status == "stopped"
    camera = sync_camera_status(payload.camera_id, "active", db)
    # A stopped worker has exited, so it must be explicitly dispatched again.
    if was_stopped:
        celery_client.send_task("tasks.process_video_stream", args=[camera.id, camera.url])
    return {"status": "success", "message": f"Camera {camera.id} pipeline started."}


@app.post("/pipeline/pause")
def pause_pipeline(payload: PipelineCommandRequest, db: Session = Depends(get_db), user=Depends(require_user)):
    """Pauses frame ingestion for a target camera pipeline."""
    camera = sync_camera_status(payload.camera_id, "paused", db)
    return {"status": "success", "message": f"Camera {camera.id} pipeline paused."}


@app.post("/pipeline/stop")
def stop_pipeline(payload: PipelineCommandRequest, db: Session = Depends(get_db), user=Depends(require_user)):
    """Stops and terminates processing for a target camera pipeline."""
    camera = sync_camera_status(payload.camera_id, "stopped", db)
    return {"status": "success", "message": f"Camera {camera.id} pipeline stopped."}


@app.post("/pipeline/fleet/{action}")
def fleet_pipeline(action: str, payload: FleetCommandRequest, db: Session = Depends(get_db), user=Depends(require_user)):
    if action not in {"start", "pause", "stop"}:
        raise HTTPException(status_code=400, detail="Action must be start, pause, or stop.")
    cameras = db.query(models.Camera).filter(models.Camera.id.in_(payload.camera_ids)).all()
    found = {camera.id for camera in cameras}
    for camera in cameras:
        was_stopped = camera.status == "stopped"
        sync_camera_status(camera.id, "active" if action == "start" else action + "ped" if action == "stop" else "paused", db)
        if action == "start" and was_stopped:
            celery_client.send_task("tasks.process_video_stream", args=[camera.id, camera.url])
    return {"status": "success", "updated": sorted(found), "missing": sorted(set(payload.camera_ids) - found)}


@app.get("/cameras/{camera_id}/analytics")
def camera_analytics(camera_id: int, user=Depends(require_user)):
    """Summarise the per-camera mapping registry for the admin dashboard."""
    mapping_path = os.path.join(DATA_DIR, "mapping", f"camera_{camera_id}", f"{camera_id}_mapping.json")
    if not os.path.exists(mapping_path):
        return {"frames": [], "summary": {"frame_count": 0, "detections": 0, "avg_confidence": 0, "tracked_vehicles": 0}, "pipeline_state": None}
    with open(mapping_path, "r") as file:
        mapping = json.load(file)
    frames, confidences, track_ids, visits = [], [], set(), {}
    for frame_id, record in mapping.items():
        detections = record.get("detections", [])
        confidences.extend(float(item.get("confidence", 0)) for item in detections)
        for item in detections:
            visit_id = item.get("visit_id")
            if visit_id:
                track_ids.add(visit_id)
                if visit_id not in visits:
                    visits[visit_id] = {
                        "visit_id": visit_id,
                        "class": item.get("class", "vehicle"),
                        "frames_present": item.get("frames_present", 0),
                        "frames_captured": item.get("frames_captured", 0),
                        "coverage_ratio": item.get("coverage_ratio", 0),
                        "observed_stay_seconds": item.get("duration_seconds", 0),
                        "start_time": record.get("timestamp"),
                        "end_time": record.get("timestamp"),
                    }
                # Mapping records are chronological, but compare explicitly so
                # imported or manually repaired registries remain correct.
                previous = visits[visit_id]
                previous.update({"class": item.get("class", previous["class"]), "frames_present": item.get("frames_present", 0), "frames_captured": item.get("frames_captured", 0), "coverage_ratio": item.get("coverage_ratio", 0), "observed_stay_seconds": item.get("duration_seconds", 0)})
                timestamp = record.get("timestamp")
                if timestamp:
                    if not previous.get("start_time") or timestamp < previous["start_time"]:
                        previous["start_time"] = timestamp
                    if not previous.get("end_time") or timestamp > previous["end_time"]:
                        previous["end_time"] = timestamp
        files = record.get("file_paths", {})
        frames.append({
            "id": frame_id, "timestamp": record.get("timestamp"),
            "vehicle_count": record.get("vehicle_count", 0),
            "filtered_count": record.get("vehicle_count_filtered", 0),
            "raw": f"/files/{files['raw']}" if files.get("raw") else None,
            "labelme": f"/files/{files['labelme']}" if files.get("labelme") else None,
            "masked": f"/files/{files['masked']}" if files.get("masked") else None,
            "segmentation_heatmap": f"/files/{files['segmentation_heatmap']}" if files.get("segmentation_heatmap") else None,
            "averaged": f"/files/{files['averaged']}" if files.get("averaged") else None,
            "results": f"/files/{files['results']}" if files.get("results") else None,
            "visualization": f"/files/{files['visualization']}" if files.get("visualization") else None,
            "occupancy": record.get("occupancy"),
            "detections": detections,
        })
    frames.sort(key=lambda item: item["timestamp"] or "")
    def state_for(frame_id, record):
        state = record.get("pipeline_state")
        if state:
            return state
        detections = record.get("detections", [])
        temporal = record.get("temporal_filter", {})
        return {"frame_id": frame_id, "timestamp": record.get("timestamp"), "occupancy": record.get("occupancy"), "detection": {"input": temporal.get("detection_input", "not recorded"), "vehicle_count": record.get("vehicle_count", len(detections)), "persistent_vehicle_count": record.get("vehicle_count_filtered", 0), "average_confidence": round(sum(float(item.get("confidence", 0)) for item in detections) / len(detections), 3) if detections else 0}}
    pipeline_states = [state_for(frame_id, record) for frame_id, record in sorted(mapping.items(), key=lambda item: item[1].get("timestamp", ""))][-200:]
    latest_state = pipeline_states[-1] if pipeline_states else None
    # Older mappings predate the state ledger. Derive the values that were
    # already stored with those frames so the Performance view is useful while
    # newly processed frames begin writing frame_states.json.
    return {
        "frames": frames[-100:],
        "visits": sorted(visits.values(), key=lambda item: item["visit_id"]),
        "summary": {
            "frame_count": len(frames), "detections": sum(item["vehicle_count"] for item in frames),
            "avg_confidence": round(sum(confidences) / len(confidences), 3) if confidences else 0,
            "tracked_vehicles": len(track_ids),
        },
        "pipeline_state": latest_state,
        "pipeline_states": pipeline_states,
        "scrape_interval_seconds": int(os.getenv("SCRAPE_INTERVAL_SECONDS", "60")),
    }


@app.post("/cameras/{camera_id}/labelme/workspace")
def prepare_labelme_workspace(camera_id: int, db: Session = Depends(get_db), user=Depends(require_user)):
    """Copy saved raw frames into LabelMe's shared workspace for one camera."""
    if not db.query(models.Camera).filter(models.Camera.id == camera_id).first():
        raise HTTPException(status_code=404, detail="Camera not found")
    source = os.path.join(DATA_DIR, "raw", f"camera_{camera_id}")
    workspace = os.path.join(DATA_DIR, "labelme", f"camera_{camera_id}", "images")
    os.makedirs(workspace, exist_ok=True)
    copied = 0
    if os.path.isdir(source):
        for filename in os.listdir(source):
            if filename.lower().endswith((".jpg", ".jpeg", ".png")):
                shutil.copy2(os.path.join(source, filename), os.path.join(workspace, filename))
                copied += 1
    return {"copied_frames": copied, "image_directory": f"/data/labelme/camera_{camera_id}/images", "desktop_url": os.getenv("LABELME_URL", "http://localhost:8080")}


@app.post("/cameras/{camera_id}/labelme/parking-area")
def import_parking_area(camera_id: int, payload: LabelMeAnnotationRequest, db: Session = Depends(get_db), user=Depends(require_user)):
    """Store LabelMe rectangles/polygons labelled parking or parking_area."""
    if not db.query(models.Camera).filter(models.Camera.id == camera_id).first():
        raise HTTPException(status_code=404, detail="Camera not found")
    shapes = payload.annotation.get("shapes", [])
    parking_shapes = [shape for shape in shapes if str(shape.get("label", "")).lower() in {"parking", "parking_area", "parking-space", "parking_space"}]
    if not parking_shapes:
        raise HTTPException(status_code=400, detail="No parking areas found. Label LabelMe rectangles or polygons as 'parking'.")
    destination = os.path.join(DATA_DIR, "labelme", f"camera_{camera_id}")
    os.makedirs(destination, exist_ok=True)
    with open(os.path.join(destination, "parking_area.json"), "w") as file:
        json.dump({"imageWidth": payload.annotation.get("imageWidth"), "imageHeight": payload.annotation.get("imageHeight"), "shapes": parking_shapes}, file, indent=2)
    return {"status": "saved", "parking_areas": len(parking_shapes)}


# --- YOLO TRAINING WORKSPACE AND MODEL REGISTRY ---
# The mounted models directory is the single source of truth for weights.  Each
# camera owns models/YOLO/camera_<id>, while annotations/datasets remain in data.
MODELS_DIR = Path(os.getenv("MODELS_ROOT", "/app/models"))
YOLO_MODELS_DIR = MODELS_DIR / "YOLO"
YOLO_BASE_MODELS_DIR = YOLO_MODELS_DIR / "base"
VALID_WEIGHT_EXTENSIONS = {".pt", ".onnx", ".engine"}

def _camera_training_root(camera_id: int) -> Path:
    return Path(DATA_DIR) / "labelme" / f"camera_{camera_id}"

def _camera_model_dir(camera_id: int) -> Path:
    path = YOLO_MODELS_DIR / f"camera_{camera_id}"
    path.mkdir(parents=True, exist_ok=True)
    return path

def _safe_filename(value: str) -> str:
    name = Path(value).name
    if not name or name != value or name in {".", ".."}:
        raise HTTPException(status_code=400, detail="Invalid file name.")
    return name

@app.get("/cameras/{camera_id}/training-workspace")
def get_training_workspace(camera_id: int, db: Session = Depends(get_db), user=Depends(require_user)):
    if not db.query(models.Camera).filter(models.Camera.id == camera_id).first():
        raise HTTPException(status_code=404, detail="Camera not found")
    root = _camera_training_root(camera_id)
    classes_file = root / "classes.json"
    classes = json.loads(classes_file.read_text()).get("classes", []) if classes_file.exists() else []
    annotation_dir = root / "annotations"
    annotations = len(list(annotation_dir.glob("*.json"))) if annotation_dir.exists() else 0
    images = root / "images"
    image_count = len([p for p in images.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]) if images.exists() else 0
    return {"classes": classes, "annotations": annotations, "images": image_count,
            "labelme_image_directory": f"/data/labelme/camera_{camera_id}/images",
            "dataset_directory": f"/data/datasets/yolo/camera_{camera_id}"}

@app.put("/cameras/{camera_id}/training-workspace/classes")
def save_training_classes(camera_id: int, payload: TrainingClassesRequest, db: Session = Depends(get_db), user=Depends(require_user)):
    if not db.query(models.Camera).filter(models.Camera.id == camera_id).first():
        raise HTTPException(status_code=404, detail="Camera not found")
    classes = list(dict.fromkeys(item.strip() for item in payload.classes if item.strip()))
    if not classes:
        raise HTTPException(status_code=400, detail="Define at least one class.")
    root = _camera_training_root(camera_id); root.mkdir(parents=True, exist_ok=True)
    (root / "classes.json").write_text(json.dumps({"classes": classes}, indent=2))
    return {"classes": classes}

@app.post("/cameras/{camera_id}/training-workspace/annotations")
def import_training_annotation(camera_id: int, payload: LabelMeAnnotationRequest, db: Session = Depends(get_db), user=Depends(require_user)):
    if not db.query(models.Camera).filter(models.Camera.id == camera_id).first():
        raise HTTPException(status_code=404, detail="Camera not found")
    annotation = payload.annotation
    if not annotation.get("shapes"):
        raise HTTPException(status_code=400, detail="The LabelMe JSON contains no shapes.")
    image_name = _safe_filename(str(annotation.get("imagePath") or f"annotation_{secrets.token_hex(6)}.jpg"))
    root = _camera_training_root(camera_id); annotations = root / "annotations"; annotations.mkdir(parents=True, exist_ok=True)
    (annotations / f"{Path(image_name).stem}.json").write_text(json.dumps(annotation, indent=2))
    return {"status": "saved", "image": image_name, "shapes": len(annotation["shapes"])}

@app.post("/cameras/{camera_id}/training-workspace/export-yolo")
def export_yolo_dataset(camera_id: int, db: Session = Depends(get_db), user=Depends(require_user)):
    if not db.query(models.Camera).filter(models.Camera.id == camera_id).first():
        raise HTTPException(status_code=404, detail="Camera not found")
    root = _camera_training_root(camera_id)
    classes_file = root / "classes.json"
    classes = json.loads(classes_file.read_text()).get("classes", []) if classes_file.exists() else []
    if not classes:
        raise HTTPException(status_code=400, detail="Define training classes before exporting.")
    annotation_dir, image_dir = root / "annotations", root / "images"
    if not annotation_dir.exists() or not image_dir.exists():
        raise HTTPException(status_code=400, detail="Prepare LabelMe frames and import annotations first.")
    dataset = Path(DATA_DIR) / "datasets" / "yolo" / f"camera_{camera_id}"
    for split in ("train", "val"):
        (dataset / "images" / split).mkdir(parents=True, exist_ok=True)
        (dataset / "labels" / split).mkdir(parents=True, exist_ok=True)
    exported = skipped = 0
    for index, annotation_path in enumerate(sorted(annotation_dir.glob("*.json"))):
        annotation = json.loads(annotation_path.read_text())
        image_name = _safe_filename(str(annotation.get("imagePath", "")))
        source = image_dir / image_name
        if not source.exists():
            skipped += 1; continue
        width, height = annotation.get("imageWidth"), annotation.get("imageHeight")
        if not width or not height:
            skipped += 1; continue
        lines = []
        for shape in annotation.get("shapes", []):
            label = str(shape.get("label", "")).strip()
            if label not in classes: continue
            points = shape.get("points", [])
            if len(points) < 2: continue
            xs, ys = [float(p[0]) for p in points], [float(p[1]) for p in points]
            x1, x2 = max(0, min(xs)), min(float(width), max(xs)); y1, y2 = max(0, min(ys)), min(float(height), max(ys))
            if x2 <= x1 or y2 <= y1: continue
            lines.append(f"{classes.index(label)} {(x1+x2)/2/width:.6f} {(y1+y2)/2/height:.6f} {(x2-x1)/width:.6f} {(y2-y1)/height:.6f}")
        split = "val" if index % 5 == 0 else "train"
        shutil.copy2(source, dataset / "images" / split / image_name)
        (dataset / "labels" / split / f"{Path(image_name).stem}.txt").write_text("\n".join(lines))
        exported += 1
    # This file is consumed in the worker container, so use the shared absolute
    # /data path rather than a path relative to Ultralytics' working directory.
    (dataset / "data.yaml").write_text(f"path: {dataset}\ntrain: images/train\nval: images/val\nnames:\n" + "\n".join(f"  {i}: {name}" for i, name in enumerate(classes)) + "\n")
    return {"status": "exported", "exported_images": exported, "skipped_images": skipped, "dataset_directory": str(dataset), "data_yaml": str(dataset / "data.yaml")}

@app.get("/cameras/{camera_id}/yolo-models")
def list_yolo_models(camera_id: int, db: Session = Depends(get_db), user=Depends(require_user)):
    if not db.query(models.Camera).filter(models.Camera.id == camera_id).first():
        raise HTTPException(status_code=404, detail="Camera not found")
    directory = _camera_model_dir(camera_id); marker = directory / "active_model.json"
    active = json.loads(marker.read_text()).get("filename") if marker.exists() else None
    weights = [{"filename": p.name, "size_bytes": p.stat().st_size, "modified_at": datetime.datetime.fromtimestamp(p.stat().st_mtime).isoformat()} for p in directory.iterdir() if p.is_file() and p.suffix.lower() in VALID_WEIGHT_EXTENSIONS]
    archives = [{"filename": p.name, "archived_at": datetime.datetime.fromtimestamp(p.stat().st_mtime).isoformat()} for p in (directory / "archive").iterdir() if (directory / "archive").exists() and p.is_file() and p.suffix.lower() in VALID_WEIGHT_EXTENSIONS] if (directory / "archive").exists() else []
    weights = sorted(weights, key=lambda item: item["modified_at"], reverse=True)
    preferred = next((item["filename"] for item in weights if "best" in item["filename"].lower()), weights[0]["filename"] if weights else None)
    return {"directory": str(directory), "active": active, "inference_model": active or preferred or "default/yolov8n.pt", "weights": weights, "archives": sorted(archives, key=lambda item: item["archived_at"], reverse=True)}

@app.get("/yolo-base-models")
def list_yolo_base_models(user=Depends(require_user)):
    YOLO_BASE_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    return {"directory": str(YOLO_BASE_MODELS_DIR), "models": sorted(p.name for p in YOLO_BASE_MODELS_DIR.iterdir() if p.is_file() and p.suffix.lower() in VALID_WEIGHT_EXTENSIONS)}

@app.post("/yolo-base-models/upload")
def upload_yolo_base_model(payload: ModelUploadRequest, user=Depends(require_user)):
    YOLO_BASE_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    filename = _safe_filename(payload.filename)
    if Path(filename).suffix.lower() not in VALID_WEIGHT_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Upload .pt, .onnx, or .engine model weights.")
    try: content = base64.b64decode(payload.content_base64, validate=True)
    except Exception: raise HTTPException(status_code=400, detail="Invalid model upload.")
    if not content or len(content) > 2 * 1024 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Model file is empty or exceeds the 2 GB limit.")
    (YOLO_BASE_MODELS_DIR / filename).write_bytes(content)
    return {"status": "uploaded", "filename": filename}

@app.post("/cameras/{camera_id}/yolo-models/train")
def train_yolo_model(camera_id: int, payload: YoloTrainingRequest, db: Session = Depends(get_db), user=Depends(require_user)):
    if not db.query(models.Camera).filter(models.Camera.id == camera_id).first():
        raise HTTPException(status_code=404, detail="Camera not found")
    base_model = _safe_filename(payload.base_model)
    if not (YOLO_BASE_MODELS_DIR / base_model).is_file():
        raise HTTPException(status_code=404, detail="Choose an uploaded base model first.")
    data_yaml = Path(DATA_DIR) / "datasets" / "yolo" / f"camera_{camera_id}" / "data.yaml"
    if not data_yaml.is_file():
        raise HTTPException(status_code=400, detail="Export the YOLO dataset before training.")
    task = celery_client.send_task("tasks.train_yolo_model", args=[camera_id, str(YOLO_BASE_MODELS_DIR / base_model), str(data_yaml), payload.epochs, payload.image_size])
    return {"status": "queued", "task_id": task.id, "message": "YOLO training has started in the background. Refresh this page after it completes to activate best.pt."}

@app.get("/yolo-training-jobs/{task_id}")
def yolo_training_status(task_id: str, user=Depends(require_user)):
    task = celery_client.AsyncResult(task_id)
    log_path = Path(DATA_DIR) / "training_jobs" / f"{_safe_filename(task_id)}.log"
    # Return only the tail to keep polling cheap even for verbose Ultralytics runs.
    log = log_path.read_text(encoding="utf-8", errors="replace")[-24000:] if log_path.exists() else "Waiting for a worker to start the job…"
    return {"task_id": task_id, "state": task.state, "result": task.result if task.successful() else None, "error": str(task.result) if task.failed() else None, "log": log}

@app.post("/cameras/{camera_id}/yolo-models/activate")
def activate_yolo_model(camera_id: int, payload: ModelActionRequest, db: Session = Depends(get_db), user=Depends(require_user)):
    directory = _camera_model_dir(camera_id); filename = _safe_filename(payload.filename)
    if not (directory / filename).is_file() or Path(filename).suffix.lower() not in VALID_WEIGHT_EXTENSIONS:
        raise HTTPException(status_code=404, detail="Model weights were not found in this camera directory.")
    (directory / "active_model.json").write_text(json.dumps({"filename": filename, "activated_at": datetime.datetime.utcnow().isoformat()}))
    return {"status": "active", "filename": filename, "restart_required": True}

@app.post("/cameras/{camera_id}/yolo-models/upload")
def upload_yolo_model(camera_id: int, payload: ModelUploadRequest, db: Session = Depends(get_db), user=Depends(require_user)):
    directory = _camera_model_dir(camera_id); filename = _safe_filename(payload.filename)
    if Path(filename).suffix.lower() not in VALID_WEIGHT_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Upload .pt, .onnx, or .engine model weights.")
    try:
        content = base64.b64decode(payload.content_base64, validate=True)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid model upload.")
    if not content or len(content) > 2 * 1024 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Model file is empty or exceeds the 2 GB limit.")
    (directory / filename).write_bytes(content)
    return {"status": "uploaded", "filename": filename, "size_bytes": len(content)}

@app.post("/cameras/{camera_id}/yolo-models/archive")
def archive_yolo_model(camera_id: int, payload: ModelActionRequest, db: Session = Depends(get_db), user=Depends(require_user)):
    directory = _camera_model_dir(camera_id); filename = _safe_filename(payload.filename); source = directory / filename
    if not source.is_file(): raise HTTPException(status_code=404, detail="Model weights were not found.")
    archive = directory / "archive"; archive.mkdir(exist_ok=True)
    destination = archive / f"{datetime.datetime.utcnow().strftime('%Y%m%d_%H%M%S')}_{filename}"
    shutil.move(str(source), str(destination))
    return {"status": "archived", "filename": destination.name}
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
