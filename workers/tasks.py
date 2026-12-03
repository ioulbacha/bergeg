import datetime
import contextlib
import functools
import json
import os
import sys
import time
import cv2
import numpy as np
import redis

os.environ["YOLO_AUTOINSTALL"] = "False"
SCRAPE_INTERVAL_SECONDS = max(1, int(os.getenv("SCRAPE_INTERVAL_SECONDS", "60")))
# --- FIX FOR PYTORCH 2.6+ WEIGHTS_ONLY PICKLE ERROR ---
import torch
import torch.nn as nn
from ultralytics import YOLO

try:
    import ultralytics.nn.tasks

    if hasattr(torch.serialization, "add_safe_globals"):
        torch.serialization.add_safe_globals([ultralytics.nn.tasks.DetectionModel])
except ImportError:
    pass

if hasattr(torch.serialization, "add_safe_globals"):
    torch.serialization.add_safe_globals([nn.Sequential])
# ------------------------------------------------------

from celery import Celery
from sqlalchemy import Column, DateTime, Float, Integer, String, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

from pipeline.detector import YOLODetector
from pipeline.preprocessor import MaskApplicator, TemporalMaskAverager
from pipeline.scraper import ImageScraper
from pipeline.visualizer import Visualizer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

possible_backend_paths = [
    os.path.join(BASE_DIR, "backend"),
    os.path.join(BASE_DIR, "..", "backend"),
    "/app/backend",
    "/backend",
]

for path in possible_backend_paths:
    if os.path.exists(path) and path not in sys.path:
        sys.path.insert(0, path)

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://smart_mobility_user:secure_password_123@db:5432/smart_mobility_db",
)
engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def make_dir_accessible(path):
    """Creates directory if it doesn't exist and opens permissions for shared containers."""
    os.makedirs(path, exist_ok=True)
    try:
        os.chmod(path, 0o777)
    except Exception as e:
        print(f"[Warning] Could not set 777 permissions on {path}: {e}")


DATA_ROOT = "/data"
DATA_DIR = DATA_ROOT
RAW_DIR = os.path.join(DATA_ROOT, "raw")
MASKED_DIR = os.path.join(DATA_ROOT, "masked")
AVERAGED_DIR = os.path.join(DATA_ROOT, "averaged")
RESULTS_DIR = os.path.join(DATA_ROOT, "results")
LABELME_DIR = os.path.join(DATA_ROOT, "labelme_visualisation")
MAPPING_DIR = os.path.join(DATA_ROOT, "mapping")
MAPPING_FILE = os.path.join(MAPPING_DIR, "metadata_mappings.json")

REDIS_URL = os.getenv("REDIS_URL", "redis://redis:6379/0")
redis_client = redis.Redis.from_url(REDIS_URL, decode_responses=True)
PIPELINE_CONFIG_KEY = "pipeline_global_config"
ACTIVE_CAMERAS_KEY = "pipeline_active_cameras"

SEGFORMER_MODELS_DIR = os.getenv(
    "SEGFORMER_MODELS_ROOT",
    os.path.expanduser("~/yolo-smart-mobility/models/SegFormer"),
)
YOLO_MODELS_DIR = os.getenv(
    "YOLO_MODELS_ROOT",
    os.path.expanduser("~/yolo-smart-mobility/models/YOLO"),
)


def acquire_camera_slot(camera_id: int) -> bool:
    """Admit a distinct camera only when fleet capacity is available."""
    lock_key = "pipeline_active_cameras_lock"
    lock_token = str(time.time_ns())
    if not redis_client.set(lock_key, lock_token, nx=True, ex=5):
        return False
    try:
        config = json.loads(redis_client.get(PIPELINE_CONFIG_KEY) or "{}")
        limit = int(config.get("max_concurrent_cameras", 4))
        camera_key = str(camera_id)
        active = redis_client.smembers(ACTIVE_CAMERAS_KEY)
        if camera_key in active:
            return True
        if len(active) >= limit:
            return False
        redis_client.sadd(ACTIVE_CAMERAS_KEY, camera_key)
        print(
            f"[Capacity] Admitted camera {camera_id} ({len(active) + 1}/{limit})",
            flush=True,
        )
        return True
    finally:
        if redis_client.get(lock_key) == lock_token:
            redis_client.delete(lock_key)


def release_camera_slot(camera_id: int):
    redis_client.srem(ACTIVE_CAMERAS_KEY, str(camera_id))
    print(f"[Capacity] Released camera {camera_id}", flush=True)


class Camera(Base):
    __tablename__ = "cameras"
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, index=True)
    url = Column(String)
    status = Column(String, default="active")
    hours_recorded = Column(Float, default=0.0)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)


celery_app = Celery("tasks", broker=os.getenv("REDIS_URL", "redis://redis:6379/0"), backend=os.getenv("REDIS_URL", "redis://redis:6379/0"))
app = celery_app


def initialize_storage():
    """Guarantees directory paths, camera models directories, and index mappings exist."""
    for path in [
        RAW_DIR,
        MASKED_DIR,
        AVERAGED_DIR,
        RESULTS_DIR,
        LABELME_DIR,
        MAPPING_DIR,
        SEGFORMER_MODELS_DIR,
        YOLO_MODELS_DIR,
    ]:
        make_dir_accessible(path)

    db = SessionLocal()
    try:
        for camera in db.query(Camera).all():
            make_dir_accessible(os.path.join(RAW_DIR, f"camera_{camera.id}"))
            make_dir_accessible(os.path.join(MAPPING_DIR, f"camera_{camera.id}"))
            make_dir_accessible(os.path.join(SEGFORMER_MODELS_DIR, f"camera_{camera.id}"))
            make_dir_accessible(os.path.join(YOLO_MODELS_DIR, f"camera_{camera.id}"))
    finally:
        db.close()


def append_to_mapping_registry(frame_id, frame_metadata, mapping_file_path=MAPPING_FILE):
    """Safely updates the master JSON mapping file."""
    try:
        if os.path.exists(mapping_file_path):
            with open(mapping_file_path, "r") as f:
                data = json.load(f)
        else:
            data = {}

        data[frame_id] = frame_metadata

        temp_file = mapping_file_path + ".tmp"
        with open(temp_file, "w") as f:
            json.dump(data, f, indent=4)
        os.replace(temp_file, mapping_file_path)
    except Exception as e:
        print(f"Failed to update metadata registry: {e}")


def append_pipeline_state(state, state_file_path):
    """Maintain a per-camera, chronological state ledger for visualisation."""
    try:
        states = []
        if os.path.exists(state_file_path):
            with open(state_file_path, "r") as file:
                states = json.load(file)
        states.append(state)
        # Bound the dashboard ledger while retaining a useful recent history.
        states = states[-1000:]
        temp_file = state_file_path + ".tmp"
        with open(temp_file, "w") as file:
            json.dump(states, file, indent=2)
        os.replace(temp_file, state_file_path)
    except Exception as error:
        print(f"Failed to update pipeline state ledger: {error}", flush=True)


def draw_bounding_boxes(frame, boxes):
    """Draws visual detection boxes directly onto a copy of the frame."""
    return YOLODetector.draw_detections(frame, boxes)


@celery_app.task(bind=True)
def manage_video_pipeline(self, camera_id: int, action: str):
    db = SessionLocal()
    try:
        camera = db.query(Camera).filter(Camera.id == camera_id).first()
        if not camera:
            return {"status": "failed", "error": f"Camera {camera_id} not found."}

        if action == "start":
            camera.status = "active"
            db.commit()
            process_video_stream.delay(camera_id, camera.url)
            return {"status": "success", "message": f"Camera {camera_id} pipeline started."}

        if action == "pause":
            camera.status = "paused"
            db.commit()
            return {"status": "success", "message": f"Camera {camera_id} pipeline paused."}

        if action == "stop":
            camera.status = "stopped"
            db.commit()
            return {"status": "success", "message": f"Camera {camera_id} pipeline stopped."}

        return {"status": "failed", "error": f"Invalid action '{action}' specified."}
    finally:
        db.close()


def aggregate_mapping_data(
    mapping_file_path: str,
    min_duration_seconds: float = 0.0,
    min_frame_count: int = 1,
) -> tuple:
    if not os.path.exists(mapping_file_path):
        return set(), {}

    try:
        with open(mapping_file_path, "r") as f:
            mapping_data = json.load(f)
    except Exception:
        return set(), {}

    aggregated_stats = {}

    for _, frame_meta in mapping_data.items():
        for det in frame_meta.get("detections", []):
            tid = det.get("visit_id")
            if tid is None:
                continue

            duration = float(det.get("duration_seconds", 0.0))

            if tid not in aggregated_stats:
                aggregated_stats[tid] = {
                    "frame_count": 0,
                    "max_duration": 0.0,
                    "class": det.get("class", "vehicle"),
                }

            aggregated_stats[tid]["frame_count"] += 1
            if duration > aggregated_stats[tid]["max_duration"]:
                aggregated_stats[tid]["max_duration"] = duration

    valid_track_ids = {
        tid
        for tid, stats in aggregated_stats.items()
        if stats["max_duration"] >= min_duration_seconds
        and stats["frame_count"] >= min_frame_count
    }

    filtered_stats = {
        tid: stats for tid, stats in aggregated_stats.items() if tid in valid_track_ids
    }

    return valid_track_ids, filtered_stats


def aggregate_recent_visits(mapping_file_path: str, lookback_frames: int, min_presence_frames: int) -> tuple:
    """Validate visits retrospectively over only the newest captured frames."""
    if not os.path.exists(mapping_file_path):
        return set(), {}
    try:
        with open(mapping_file_path, "r") as file:
            records = list(json.load(file).values())
    except Exception:
        return set(), {}
    recent = sorted(records, key=lambda record: record.get("timestamp", ""))[-lookback_frames:]
    stats = {}
    for record in recent:
        for detection in record.get("detections", []):
            visit_id = detection.get("visit_id")
            if not visit_id:
                continue
            item = stats.setdefault(visit_id, {"frame_count": 0, "max_duration": 0.0, "class": detection.get("class", "vehicle")})
            item["frame_count"] += 1
            item["max_duration"] = max(item["max_duration"], float(detection.get("duration_seconds", 0.0)))
    accepted = {visit_id for visit_id, item in stats.items() if item["frame_count"] >= min_presence_frames}
    return accepted, {visit_id: item for visit_id, item in stats.items() if visit_id in accepted}


class ParkingVisitTracker:
    """Assign stable parking-visit IDs without claiming returning cars are identical.

    Tracker IDs and IoU are used only across a short continuous-presence gap.
    Once absent longer than `max_gap_seconds`, a vehicle is closed; a later
    detection always creates a new visit until plate recognition is available.
    """
    def __init__(self, max_gap_seconds: float = 75.0):
        self.max_gap_seconds = max_gap_seconds
        self.active = {}
        self.next_visit = 1
        self.session_id = int(time.time())
        self.frame_count = 0

    @staticmethod
    def _iou(first, second):
        x1, y1 = max(first[0], second[0]), max(first[1], second[1])
        x2, y2 = min(first[2], second[2]), min(first[3], second[3])
        intersection = max(0, x2-x1) * max(0, y2-y1)
        union = max(0, first[2]-first[0]) * max(0, first[3]-first[1]) + max(0, second[2]-second[0]) * max(0, second[3]-second[1]) - intersection
        return intersection / union if union else 0.0

    @staticmethod
    def _box_has_vehicle(mask, box, minimum_ratio):
        if mask is None:
            return False
        height, width = mask.shape[:2]
        x1, y1, x2, y2 = [max(0, int(value)) for value in box]
        x2, y2 = min(width, x2), min(height, y2)
        if x2 <= x1 or y2 <= y1:
            return False
        return cv2.countNonZero(mask[y1:y2, x1:x2]) / ((x2-x1) * (y2-y1)) >= minimum_ratio

    @staticmethod
    def _appearance(frame, vehicle_mask, box):
        """Keep a compact colour-and-texture reference from a detected vehicle."""
        if frame is None:
            return None
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = [max(0, int(value)) for value in box]
        x2, y2 = min(width, x2), min(height, y2)
        if x2 <= x1 or y2 <= y1:
            return None
        pixels = cv2.resize(frame[y1:y2, x1:x2], (64, 64), interpolation=cv2.INTER_AREA)
        foreground = np.full((64, 64), 255, dtype=np.uint8)
        if vehicle_mask is not None:
            foreground = cv2.resize(vehicle_mask[y1:y2, x1:x2], (64, 64), interpolation=cv2.INTER_NEAREST)
        hsv = cv2.cvtColor(pixels, cv2.COLOR_BGR2HSV)
        histogram = cv2.calcHist([hsv], [0, 1], foreground, [12, 8], [0, 180, 0, 256])
        cv2.normalize(histogram, histogram)
        return {"pixels": pixels, "foreground": foreground, "histogram": histogram}

    @staticmethod
    def _appearance_matches(frame, vehicle_mask, box, reference):
        """Require the old box to still resemble its detected vehicle, not empty space."""
        if reference is None:
            return False
        current = ParkingVisitTracker._appearance(frame, vehicle_mask, box)
        if current is None or cv2.countNonZero(current["foreground"]) < 80:
            return False
        colour_score = cv2.compareHist(reference["histogram"], current["histogram"], cv2.HISTCMP_CORREL)
        reference_gray = cv2.cvtColor(reference["pixels"], cv2.COLOR_BGR2GRAY)
        current_gray = cv2.cvtColor(current["pixels"], cv2.COLOR_BGR2GRAY)
        texture_score = float(cv2.matchTemplate(current_gray, reference_gray, cv2.TM_CCOEFF_NORMED)[0][0])
        return colour_score >= 0.45 and texture_score >= 0.20

    def update(self, detections, now, vehicle_mask=None, raw_frame=None, overlap_threshold=0.95, max_gap_seconds=None, box_presence_ratio=0.05, enabled=True):
        """Link detector boxes and recheck misses using foreground pixels plus appearance."""
        self.frame_count += 1
        if max_gap_seconds is not None:
            self.max_gap_seconds = max_gap_seconds
        for visit_id in list(self.active):
            if now - self.active[visit_id]["last_seen"] > self.max_gap_seconds:
                del self.active[visit_id]
        claimed = set()
        for detection in detections:
            track_id = detection.get("track_id")
            visit_id = next((key for key, visit in self.active.items() if visit.get("raw_track_id") == track_id and track_id is not None), None)
            if visit_id is None:
                candidates = [(key, visit) for key, visit in self.active.items() if key not in claimed and visit["class"] == detection.get("class") and self._iou(visit["box"], detection["box"]) >= overlap_threshold]
                visit_id = max(candidates, key=lambda pair: self._iou(pair[1]["box"], detection["box"]))[0] if candidates else None
            if visit_id is None:
                visit_id = f"visit-{self.session_id}-{self.next_visit:06d}"
                self.next_visit += 1
                self.active[visit_id] = {"first_seen": now, "last_seen": now, "observed_seconds": 0.0, "frames_present": 0, "box": detection["box"], "class": detection.get("class"), "raw_track_id": track_id, "appearance": None}
            visit = self.active[visit_id]
            gap = now - visit["last_seen"]
            if visit["frames_present"] and gap <= self.max_gap_seconds:
                visit["observed_seconds"] += gap
            visit.update({"last_seen": now, "box": detection["box"], "class": detection.get("class"), "raw_track_id": track_id})
            appearance = self._appearance(raw_frame, vehicle_mask, detection["box"])
            if appearance is not None:
                visit["appearance"] = appearance
            visit["frames_present"] += 1
            claimed.add(visit_id)
            detection.update({"visit_id": visit_id, "tracking_source": "detector", "duration_seconds": round(visit["observed_seconds"], 2), "frames_present": visit["frames_present"], "frames_captured": self.frame_count, "coverage_ratio": round(visit["frames_present"] / self.frame_count, 4)})
        # When YOLO misses a vehicle, foreground pixels alone are not enough:
        # the saved vehicle's colour and texture must also still match.
        if enabled:
            for visit_id, visit in self.active.items():
                if (visit_id in claimed or
                    not self._box_has_vehicle(vehicle_mask, visit["box"], box_presence_ratio) or
                    not self._appearance_matches(raw_frame, vehicle_mask, visit["box"], visit.get("appearance"))):
                    continue
                gap = now - visit["last_seen"]
                if visit["frames_present"] and gap <= self.max_gap_seconds:
                    visit["observed_seconds"] += gap
                visit["last_seen"] = now
                visit["frames_present"] += 1
                detections.append({"box": visit["box"].copy(), "class": visit["class"], "confidence": 0.0, "visit_id": visit_id, "tracking_source": "box_recheck", "duration_seconds": round(visit["observed_seconds"], 2), "frames_present": visit["frames_present"], "frames_captured": self.frame_count, "coverage_ratio": round(visit["frames_present"] / self.frame_count, 4)})
        return {"captured_frames": self.frame_count, "active_visits": len(self.active)}


class ParkingAreaMask:
    """Loads LabelMe parking rectangles/polygons and rasterises them per frame."""
    def __init__(self, camera_id: int):
        self.path = os.path.join(DATA_ROOT, "labelme", f"camera_{camera_id}", "parking_area.json")

    def for_frame(self, frame_shape):
        if not os.path.exists(self.path):
            return None

        try:
            with open(self.path, "r") as file:
                data = json.load(file)
            height, width = frame_shape[:2]
            source_width, source_height = float(data.get("imageWidth") or width), float(data.get("imageHeight") or height)
            mask = np.zeros((height, width), dtype=np.uint8)
            for shape in data.get("shapes", []):
                points = shape.get("points", [])
                if len(points) < 2:
                    continue
                scaled = np.array([[round(float(x) * width / source_width), round(float(y) * height / source_height)] for x, y in points], dtype=np.int32)
                if len(scaled) == 2:  # LabelMe rectangle
                    cv2.rectangle(mask, tuple(scaled[0]), tuple(scaled[1]), 255, thickness=-1)
                else:
                    cv2.fillPoly(mask, [scaled], 255)
            return mask if cv2.countNonZero(mask) else None
        except Exception as error:
            print(f"[Parking area] Unable to read LabelMe annotation: {error}", flush=True)
            return None


def colored_mask_preview(frame, mask, color, style="normal", restriction_mask=None):
    """Tint a mask (or its inverse), optionally only inside an acceptance region."""
    preview = frame.copy()
    if mask is not None:
        overlay = frame.copy()
        color_area = mask == 0 if style == "inverted" else mask > 0
        if restriction_mask is not None:
            color_area &= restriction_mask > 0
        overlay[color_area] = color
        preview = cv2.addWeighted(frame, 0.55, overlay, 0.45, 0)
    return preview


def mask_polygons(mask):
    """Represent a binary stage as its actual contour polygons for the UI."""
    if mask is None:
        return []
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons = []
    for contour in contours:
        if cv2.contourArea(contour) < 25:
            continue
        simplified = cv2.approxPolyDP(contour, 1.5, True).reshape(-1, 2)
        if len(simplified) >= 3:
            polygons.append({"points": [[int(x), int(y)] for x, y in simplified]})
    return polygons


def detection_polygons(detections):
    return [{**item, "points": [[int(item["box"][0]), int(item["box"][1])], [int(item["box"][2]), int(item["box"][1])], [int(item["box"][2]), int(item["box"][3])], [int(item["box"][0]), int(item["box"][3])]]} for item in detections]


def ground_area_occupancy(parking_mask, vehicle_mask, image_points, world_points):
    """Calculate occupancy by mapping every annotated pixel to ground area."""
    if len(image_points) < 4 or len(image_points) != len(world_points):
        return None
    try:
        source = np.asarray(image_points, dtype=np.float32)
        destination = np.asarray(world_points, dtype=np.float32)
        if source.ndim != 2 or destination.shape != source.shape or source.shape[1] != 2:
            return None
        homography, _ = cv2.findHomography(source, destination, method=0)
        if homography is None or not np.isfinite(homography).all():
            return None
        ys, xs = np.nonzero(parking_mask)
        if not len(xs):
            return None
        # Far/top pixels map to larger ground footprints than foreground pixels.
        corners = np.stack((np.column_stack((xs, ys)), np.column_stack((xs + 1, ys)),
                            np.column_stack((xs + 1, ys + 1)), np.column_stack((xs, ys + 1))), axis=1).astype(np.float32)
        projected = cv2.perspectiveTransform(corners.reshape(-1, 1, 2), homography).reshape(-1, 4, 2)
        cross = projected[:, :, 0] * np.roll(projected[:, :, 1], -1, axis=1) - projected[:, :, 1] * np.roll(projected[:, :, 0], -1, axis=1)
        weights = np.abs(cross.sum(axis=1)) / 2
        valid = np.isfinite(weights) & (weights > 0)
        if not valid.any():
            return None
        occupied = vehicle_mask[ys, xs] > 0
        parking_area = float(weights[valid].sum())
        occupied_area = float(weights[valid & occupied].sum())
        return {"occupied_ground_area_m2": round(occupied_area, 4), "parking_ground_area_m2": round(parking_area, 4),
                "rate": round(occupied_area / parking_area, 4) if parking_area else None, "calibration_points": int(len(source))}
    except (cv2.error, ValueError, TypeError, np.linalg.LinAlgError):
        return None


@celery_app.task(bind=True, name="tasks.train_yolo_model")
def train_yolo_model(self, camera_id: int, base_model_path: str, data_yaml: str, epochs: int, image_size: int):
    """Fine-tune an uploaded base model and register the resulting best weights."""
    if not os.path.isfile(base_model_path):
        raise FileNotFoundError(f"Base model not found: {base_model_path}")
    if not os.path.isfile(data_yaml):
        raise FileNotFoundError(f"Dataset definition not found: {data_yaml}")
    camera_dir = os.path.join(YOLO_MODELS_DIR, f"camera_{camera_id}")
    runs_dir = os.path.join(camera_dir, "runs")
    make_dir_accessible(camera_dir); make_dir_accessible(runs_dir)
    run_name = f"finetune_{datetime.datetime.utcnow().strftime('%Y%m%d_%H%M%S')}"
    log_dir = os.path.join(DATA_ROOT, "training_jobs")
    make_dir_accessible(log_dir)
    log_path = os.path.join(log_dir, f"{self.request.id}.log")
    class _LiveLog:
        def __init__(self, file): self.file = file
        def write(self, value): self.file.write(value); self.file.flush(); return len(value)
        def flush(self): self.file.flush()
    with open(log_path, "w", encoding="utf-8") as log:
        log.write(f"Training queued for camera {camera_id}\nBase model: {base_model_path}\nDataset: {data_yaml}\nEpochs: {epochs}; image size: {image_size}\n\n")
        log.flush()
        try:
            stream = _LiveLog(log)
            with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
                # Ultralytics 8.1 calls torch.load without this argument; PyTorch
                # 2.6 changed its default to weights_only=True. Base models here
                # are operator-uploaded, so match the inference loader behaviour.
                original_torch_load = torch.load
                torch.load = functools.partial(original_torch_load, weights_only=False)
                try:
                    model = YOLO(base_model_path)
                    model.train(data=data_yaml, epochs=epochs, imgsz=image_size, project=runs_dir, name=run_name, exist_ok=False)
                finally:
                    torch.load = original_torch_load
        except Exception as exc:
            log.write(f"\nTRAINING FAILED: {exc}\n")
            raise
    best_path = os.path.join(runs_dir, run_name, "weights", "best.pt")
    if not os.path.isfile(best_path):
        raise RuntimeError("Training completed without producing best.pt")
    registered_name = f"{run_name}_best.pt"
    registered_path = os.path.join(camera_dir, registered_name)
    import shutil
    shutil.copy2(best_path, registered_path)
    with open(log_path, "a", encoding="utf-8") as log:
        log.write(f"\nTRAINING COMPLETE\nRegistered model: {registered_path}\n")
    return {"camera_id": camera_id, "model": registered_name, "path": registered_path}


@celery_app.task(bind=True)
def process_video_stream(self, camera_id: int, url: str):
    if not acquire_camera_slot(camera_id):
        print(
            f"[Capacity] Camera {camera_id} is queued; fleet capacity is full. Retrying in 30 seconds.",
            flush=True,
        )
        raise self.retry(countdown=30, max_retries=None)

    initialize_storage()

    camera_raw_dir = os.path.join(RAW_DIR, f"camera_{camera_id}")
    camera_masked_dir = os.path.join(MASKED_DIR, f"camera_{camera_id}")
    camera_averaged_dir = os.path.join(AVERAGED_DIR, f"camera_{camera_id}")
    camera_results_dir = os.path.join(RESULTS_DIR, f"camera_{camera_id}")
    camera_labelme_dir = os.path.join(LABELME_DIR, f"camera_{camera_id}")
    camera_mapping_dir = os.path.join(MAPPING_DIR, f"camera_{camera_id}")
    camera_vis_dir = os.path.join(DATA_ROOT, "visualisation", f"camera_{camera_id}")

    for d in (
        camera_raw_dir,
        camera_masked_dir,
        camera_averaged_dir,
        camera_results_dir,
        camera_labelme_dir,
        camera_mapping_dir,
        camera_vis_dir,
    ):
        make_dir_accessible(d)

    scraper = ImageScraper(url)

    preprocessor = None
    detector = None
    model_errors = []
    try:
        preprocessor = MaskApplicator(camera_id)
    except Exception as err:
        model_errors.append(f"segmentation unavailable: {err}")
        print(f"[Pipeline Degraded] Camera {camera_id}: {model_errors[-1]}", flush=True)
    try:
        detector = YOLODetector(camera_id)
    except Exception as err:
        model_errors.append(f"detection unavailable: {err}")
        print(f"[Pipeline Degraded] Camera {camera_id}: {model_errors[-1]}", flush=True)

    visualizer = Visualizer(camera_id, data_root=DATA_ROOT)
    visit_tracker = ParkingVisitTracker()
    temporal_averager = TemporalMaskAverager()
    parking_area_mask = ParkingAreaMask(camera_id)

    print(f"[Pipeline Initialized] Started stream monitor for Camera ID: {camera_id}", flush=True)

    while True:
        db = SessionLocal()
        try:
            camera = db.query(Camera).filter(Camera.id == camera_id).first()

            if not camera or camera.status == "stopped":
                scraper.close()
                release_camera_slot(camera_id)
                break

            if camera.status == "paused":
                time.sleep(5)
                continue

            if camera.status == "active":
                start_time = time.time()
                current_dt = datetime.datetime.now()

                frame = scraper.fetch_frame()
                if frame is not None:
                    config = json.loads(redis_client.get(f"camera:{camera_id}:pipeline_config") or "{}")
                    average_frames = int(config.get("temporal_average_frames", 12))
                    presence_ratio = float(config.get("temporal_presence_ratio", 0.7))
                    # YOLO always sees the untouched camera frame. The selected
                    # stage supplies only a binary acceptance mask so coloured
                    # review previews never affect inference.
                    detection_input = config.get("detection_input", "averaged")
                    segformer_enabled = bool(config.get("segformer_enabled", True))
                    temporal_average_enabled = bool(config.get("temporal_average_enabled", True))
                    annotated_parking_mask = parking_area_mask.for_frame(frame.shape)
                    use_labelme = bool(config.get("labelme_mask_enabled", True)) and annotated_parking_mask is not None
                    # "labelme" denotes this stage's own completed output.
                    labelme_preview = (colored_mask_preview(frame, annotated_parking_mask if use_labelme else None, (255, 180, 0), config.get("labelme_mask_style", "normal"))
                        if config.get("labelme_visualization_input", "labelme") == "labelme" else frame.copy())
                    # Inference always uses the raw image.  A prior mask is an
                    # acceptance boundary, never an image transformation: this
                    # preserves scene context for SegFormer and YOLO while
                    # preventing results outside the configured region.
                    segformer_input = frame
                    segformer_visualization_input = config.get("segformer_visualization_input", "segformer")
                    segformer_preview_base = labelme_preview if segformer_visualization_input == "labelme" and use_labelme else frame
                    segmentation_heatmap = None
                    if preprocessor and segformer_enabled:
                        preprocessor.night_start = datetime.datetime.strptime(config.get("night_start", "18:00"), "%H:%M").time()
                        preprocessor.night_end = datetime.datetime.strptime(config.get("night_end", "06:00"), "%H:%M").time()
                        preprocessor.night_gamma = float(config.get("night_gamma", 0.72))
                        preprocessor.night_clahe_clip = float(config.get("night_clahe_clip", 2.0))
                        preprocessor.auto_dark_luma_threshold = config.get("auto_dark_luma_threshold", 45.0)
                        vehicle_mask = preprocessor.generate_mask(segformer_input, frame_name=f"{camera_id}_{current_dt.strftime('%Y%m%d_%H%M%S')}", sample_time=current_dt.time())
                        segmentation_heatmap = preprocessor.activation_heatmap(frame)
                    else:
                        vehicle_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
                        segformer_masked = frame.copy()

                    if use_labelme:
                        vehicle_mask = cv2.bitwise_and(vehicle_mask, annotated_parking_mask)
                    # Build this preview only after applying the LabelMe boundary,
                    # so the coloured SegFormer result cannot leak outside it.
                    segformer_masked = colored_mask_preview(segformer_preview_base, vehicle_mask, (0, 0, 255), config.get("segformer_mask_style", "normal"), annotated_parking_mask if use_labelme else None) if segformer_enabled else frame.copy()
                    parking_pixels = int(cv2.countNonZero(annotated_parking_mask)) if use_labelme else 0
                    occupied_pixels = int(cv2.countNonZero(vehicle_mask)) if use_labelme and segformer_enabled else 0
                    occupancy = {"parking_pixels": parking_pixels, "occupied_pixels": occupied_pixels, "empty_pixels": max(0, parking_pixels - occupied_pixels), "rate": round(occupied_pixels / parking_pixels, 4) if parking_pixels else None}
                    if use_labelme:
                        occupancy["height_adjusted"] = ground_area_occupancy(
                            annotated_parking_mask, vehicle_mask,
                            config.get("ground_plane_image_points", []),
                            config.get("ground_plane_world_points", []),
                        )
                    else:
                        occupancy["height_adjusted"] = None

                    pre_average_frames = {"raw": frame}
                    pre_average_masks = {"raw": np.full(frame.shape[:2], 255, dtype=np.uint8)}
                    if use_labelme:
                        pre_average_frames["labelme"], pre_average_masks["labelme"] = labelme_preview, annotated_parking_mask
                    if segformer_enabled:
                        pre_average_frames["segformer"], pre_average_masks["segformer"] = segformer_masked, vehicle_mask
                    average_input = config.get("temporal_average_input", "segformer")
                    average_visualization_input = config.get("temporal_average_visualization_input", "averaged")
                    average_mask = pre_average_masks.get(average_input, pre_average_masks["raw"])
                    binary_mask = temporal_averager.update(average_mask, average_frames, presence_ratio) if temporal_average_enabled else np.zeros(frame.shape[:2], dtype=np.uint8)
                    # "averaged" is this stage's output, so use raw as its
                    # non-circular base while drawing the average mask itself.
                    average_preview_base = pre_average_frames.get(average_visualization_input, frame) if average_visualization_input != "averaged" else frame
                    averaged_preview = colored_mask_preview(
                        average_preview_base, binary_mask, (60, 210, 80),
                        config.get("temporal_average_mask_style", "normal"),
                        annotated_parking_mask if use_labelme else None,
                    )
                    stage_frames, stage_masks = dict(pre_average_frames), dict(pre_average_masks)
                    if temporal_average_enabled:
                        stage_frames["averaged"], stage_masks["averaged"] = averaged_preview, binary_mask
                    if detection_input not in stage_masks:
                        detection_input = "raw"
                    detector_mask = stage_masks[detection_input]
                    detector_frame = frame

                    detections = (
                        detector.detect_and_track_vehicles(
                            detector_frame, binary_parking_mask=detector_mask,
                            conf=float(config.get("detection_threshold", detector.conf_threshold)),
                        )
                        if detector
                        else {"vehicle_count": 0, "boxes": []}
                    )

                    all_boxes = detections.get("boxes", [])

                    frame_metrics = visit_tracker.update(
                        all_boxes, current_dt.timestamp(), vehicle_mask=vehicle_mask, raw_frame=frame,
                        enabled=bool(config.get("tracking_enabled", True)),
                        overlap_threshold=float(config.get("tracking_overlap_threshold", 0.95)),
                        max_gap_seconds=float(config.get("tracking_max_gap_seconds", 75.0)),
                        box_presence_ratio=float(config.get("tracking_box_presence_ratio", 0.05)),
                    )
                    for det in all_boxes:
                        print(
                            f"[Tracking] {det['visit_id']}: frames_present={det['frames_present']}/"
                            f"{det['frames_captured']} coverage={det['coverage_ratio']:.1%} "
                            f"observed_stay={det['duration_seconds']:.1f}s raw_track={det.get('track_id')}",
                            flush=True,
                        )

                    timestamp_str = current_dt.strftime("%Y%m%d_%H%M%S_%f")
                    frame_uid = f"cam_{camera_id}_{timestamp_str}"

                    raw_path = os.path.join(camera_raw_dir, f"{frame_uid}_raw.jpg")
                    heatmap_path = os.path.join(camera_masked_dir, f"{frame_uid}_segmentation_heatmap.jpg")
                    visualization_json_path = os.path.join(camera_vis_dir, f"{frame_uid}_visualization.json")
                    mapping_path = os.path.join(
                        camera_mapping_dir, f"{camera.id}_mapping.json"
                    )

                    cv2.imwrite(raw_path, frame)
                    if segmentation_heatmap is not None:
                        cv2.imwrite(heatmap_path, segmentation_heatmap)
                    visualization_stages = {
                        "detections": {"color": "#39ff88", "polygons": detection_polygons([item for item in all_boxes if item.get("tracking_source") != "box_recheck"])},
                        "tracking": {"color": "#60a5fa", "polygons": detection_polygons([item for item in all_boxes if item.get("visit_id")])},
                    }
                    if use_labelme:
                        visualization_stages["labelme"] = {"color": "#ffb400", "style": config.get("labelme_mask_style", "normal"), "polygons": mask_polygons(annotated_parking_mask)}
                    if segformer_enabled:
                        visualization_stages["segformer"] = {"color": "#ff3b30", "style": config.get("segformer_mask_style", "normal"), "polygons": mask_polygons(vehicle_mask)}
                    if temporal_average_enabled:
                        visualization_stages["averaged"] = {"color": "#3cd270", "style": config.get("temporal_average_mask_style", "normal"), "polygons": mask_polygons(binary_mask)}
                    visualization_payload = {
                        "frame_id": frame_uid,
                        "timestamp": current_dt.isoformat(),
                        "source": {"raw_frame": os.path.relpath(raw_path, DATA_ROOT)},
                        "stages": visualization_stages,
                    }
                    with open(visualization_json_path, "w") as visualization_file:
                        json.dump(visualization_payload, visualization_file, indent=2)

                    for p in (raw_path, visualization_json_path):
                        try:
                            os.chmod(p, 0o666)
                        except Exception:
                            pass

                    print(
                        f"[Pipeline] Camera {camera_id}: saved verified frame {frame_uid} ({len(all_boxes)} boxes)",
                        flush=True,
                    )

                    meta_payload = {
                        "camera_id": camera_id,
                        "timestamp": current_dt.isoformat(),
                        "vehicle_count": detections.get("vehicle_count", 0),
                        "processing_mode": "full" if not model_errors else "scrape_only",
                        "temporal_filter": {"window_frames": average_frames, "presence_ratio": presence_ratio, "detection_input": detection_input},
                        "occupancy": occupancy,
                        "model_errors": model_errors,
                        "file_paths": {
                            "raw": os.path.relpath(raw_path, DATA_ROOT),
                            "segmentation_heatmap": os.path.relpath(heatmap_path, DATA_ROOT) if segmentation_heatmap is not None else None,
                            "visualization": os.path.relpath(visualization_json_path, DATA_ROOT),
                        },
                        "detections": all_boxes,
                        "tracking_metrics": frame_metrics,
                    }
                    append_to_mapping_registry(
                        frame_uid, meta_payload, mapping_file_path=mapping_path
                    )

                    valid_track_ids, aggregated_stats = aggregate_mapping_data(
                        mapping_path, min_duration_seconds=10.0, min_frame_count=2
                    )

                    filtered_detections = [
                        det for det in all_boxes if det.get("visit_id") in valid_track_ids
                    ]

                    vis_paths = visualizer.generate_all_visualizations(
                        frame_uid=frame_uid,
                        raw_frame=segformer_masked,
                        filtered_detections=all_boxes,
                        aggregated_vehicles=aggregated_stats,
                    )

                    meta_payload["file_paths"].update(vis_paths)
                    meta_payload["vehicle_count_filtered"] = len(filtered_detections)
                    average_mask_pixels = int(cv2.countNonZero(binary_mask))
                    state = {
                        "frame_id": frame_uid,
                        "timestamp": current_dt.isoformat(),
                        "occupancy": occupancy,
                        "average_mask": {
                            "enabled": bool(config.get("temporal_average_enabled", True)),
                            "input": average_input,
                            "pixels": average_mask_pixels,
                            "frame_ratio": round(average_mask_pixels / (frame.shape[0] * frame.shape[1]), 4),
                            "window_frames": average_frames,
                            "presence_ratio": presence_ratio,
                        },
                        "detection": {
                            "input": detection_input,
                            "vehicle_count": detections.get("vehicle_count", 0),
                            "persistent_vehicle_count": len(filtered_detections),
                            "average_confidence": round(sum(float(item.get("confidence", 0)) for item in all_boxes) / len(all_boxes), 3) if all_boxes else 0,
                        },
                    }
                    meta_payload["pipeline_state"] = state
                    append_to_mapping_registry(
                        frame_uid, meta_payload, mapping_file_path=mapping_path
                    )
                    append_pipeline_state(state, os.path.join(camera_vis_dir, "frame_states.json"))

                    elapsed_hours = (time.time() - start_time) / 3600.0
                    camera.hours_recorded += elapsed_hours
                    db.commit()

                if frame is None:
                    print(
                        f"[Pipeline] Camera {camera_id}: no valid source image this cycle",
                        flush=True,
                    )

        except Exception as err:
            print(f"[Pipeline Error] Exception in loop for Camera {camera_id}: {err}", flush=True)
            db.rollback()
        finally:
            db.close()

        time.sleep(SCRAPE_INTERVAL_SECONDS)


@celery_app.task(name="tasks.compile_pipeline_video")
def compile_pipeline_video(camera_id: str, fps: int = 5):
    if not os.path.exists(MAPPING_FILE):
        return {"status": "failed", "error": "Metadata mapping file not found on volume"}

    try:
        with open(MAPPING_FILE, "r") as f:
            mappings = json.load(f)
    except Exception as e:
        return {"status": "failed", "error": f"Failed reading JSON: {str(e)}"}

    frames = []
    for _, item in mappings.items():
        if str(item.get("camera_id")) == str(camera_id):
            rel_res = item.get("file_paths", {}).get("results")
            if rel_res:
                frames.append(
                    {
                        "timestamp": item.get("timestamp"),
                        "img_path": os.path.join(DATA_DIR, rel_res),
                    }
                )

    if not frames:
        return {
            "status": "failed",
            "error": f"No frame sequence files found for camera: {camera_id}",
        }

    frames.sort(key=lambda x: x["timestamp"])

    output_dir = os.path.join(DATA_DIR, "raw", "animation", str(camera_id))
    os.makedirs(output_dir, exist_ok=True)
    video_output_path = os.path.join(output_dir, "pipeline_history.mp4")

    first_img_path = frames[0]["img_path"]
    if not os.path.exists(first_img_path):
        return {
            "status": "failed",
            "error": f"Base image file missing from volume target path: {first_img_path}",
        }

    sample_img = cv2.imread(first_img_path)
    height, width, _ = sample_img.shape

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video = cv2.VideoWriter(video_output_path, fourcc, fps, (width, height))

    try:
        for frame in frames:
            img_path = frame["img_path"]
            if os.path.exists(img_path):
                img = cv2.imread(img_path)
                video.write(img)
    finally:
        video.release()

    return {
        "status": "success",
        "saved_path": video_output_path,
        "frame_count": len(frames),
    }
