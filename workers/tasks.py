import os
import sys
import time
import datetime
import json
import cv2

# --- FIX FOR PYTORCH 2.6+ WEIGHTS_ONLY PICKLE ERROR ---
import torch
try:
    import ultralytics.nn.tasks
    torch.serialization.add_safe_globals([ultralytics.nn.tasks.DetectionModel])
except ImportError:
    pass
import torch
import torch.nn as nn

# Allow PyTorch to safely unpickle Sequential modules in PyTorch 2.6+
if hasattr(torch.serialization, "add_safe_globals"):
    torch.serialization.add_safe_globals([nn.Sequential])
# ------------------------------------------------------

from celery import Celery
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime
from sqlalchemy.orm import declarative_base, sessionmaker


##
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Check all possible locations where backend/ database.py might be
possible_backend_paths = [
    os.path.join(BASE_DIR, "backend"),          # If backend is copied inside workers
    os.path.join(BASE_DIR, "..", "backend"),    # If running locally or from root
    "/app/backend",                             # Standard Docker mount path
    "/backend",                                 # Alternative Docker mount path
]

for path in possible_backend_paths:
    if os.path.exists(path) and path not in sys.path:
        sys.path.insert(0, path)

# NOW your existing import will work cleanly!
from database import SessionLocal
from models import Camera

# Now import safely
from database import SessionLocal
from models import Camera
###-------
# 1. Self-contained Database Config (No imports required)
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://smart_mobility_user:secure_password_123@db:5432/smart_mobility_db")
engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

####
def make_dir_accessible(path):
    """Creates directory if it doesn't exist and opens permissions so other containers (e.g. Labelme) can write to it."""
    os.makedirs(path, exist_ok=True)
    try:
        os.chmod(path, 0o777)
    except Exception as e:
        print(f"[Warning] Could not set 777 permissions on {path}: {e}")


DATA_DIR = "/data"
MAPPING_FILE = os.path.join(DATA_DIR, "metadata_mappings.json")
class Camera(Base):
    __tablename__ = "cameras"
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, index=True)
    url = Column(String)
    status = Column(String, default="active")
    hours_recorded = Column(Float, default=0.0)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

# 2. Import Pipeline Components safely
from pipeline.scraper import ImageScraper
from pipeline.preprocessor import MaskApplicator
from pipeline.detector import YOLODetector

# 3. Initialize Celery App
celery_app = Celery('tasks', broker=os.getenv("REDIS_URL", "redis://redis:6379/0"))
app = celery_app  # Fallback handler alias

# 4. Storage Configuration & Initializer Utility
DATA_ROOT = "/data"
RAW_DIR = os.path.join(DATA_ROOT, "raw")
MASKED_DIR = os.path.join(DATA_ROOT, "masked")
RESULTS_DIR = os.path.join(DATA_ROOT, "results")
MAPPING_DIR = os.path.join(DATA_ROOT, "mapping")
MAPPING_FILE = os.path.join(MAPPING_DIR, "metadata_mappings.json")
# Base models path definition (can also be pulled from ENV)
SEGFORMER_MODELS_DIR = os.getenv(
    "SEGFORMER_MODELS_ROOT",
    os.path.expanduser("~/yolo-smart-mobility/models/SegFormer")
)
DEFAULT_MODEL_DIR = os.path.join("~/yolo-smart-mobility/models", "default")

YOLO_MODELS_DIR = os.getenv(
    "YOLO_MODELS_ROOT",
    os.path.expanduser("~/yolo-smart-mobility/models/YOLO")
)
DEFAULT_MODEL_DIR = os.path.join("~/yolo-smart-mobility/models", "default")


def initialize_storage():
    """Guarantees directory paths, camera models directories, and index mappings exist gracefully with write permissions."""
    # 1. Base storage & models root directories
    for path in [RAW_DIR, MASKED_DIR, RESULTS_DIR, MAPPING_DIR, SEGFORMER_MODELS_DIR, YOLO_MODELS_DIR]:
        make_dir_accessible(path)
    
    # 2. Per-camera storage & model directories
    db = SessionLocal() 
    try:
        for camera in db.query(Camera).all():
            camera_raw_dir = os.path.join(RAW_DIR, f"camera_{camera.id}")
            make_dir_accessible(camera_raw_dir)

            mapping_camera_dir = os.path.join(MAPPING_DIR, f"camera_{camera.id}")
            make_dir_accessible(mapping_camera_dir)

            # Ensure camera-specific SegFormer directory exists
            camera_models_dir = os.path.join(SEGFORMER_MODELS_DIR, f"camera_{camera.id}")
            make_dir_accessible(camera_models_dir)

            # Ensure camera-specific YOLO directory exists
            camera_yolo_dir = os.path.join(YOLO_MODELS_DIR, f"camera_{camera.id}")
            make_dir_accessible(camera_yolo_dir)    

    finally:
        db.close()


def append_to_mapping_registry(frame_id, frame_metadata, mapping_file_path=MAPPING_FILE):
    """Safely updates the master JSON mapping file."""
    try:
        if os.path.exists(mapping_file_path):
            with open(mapping_file_path, 'r') as f:
                data = json.load(f)
        else:
            data = {}
        
        data[frame_id] = frame_metadata
        
        # Atomic write pattern to avoid file corruption
        temp_file = mapping_file_path + ".tmp"
        with open(temp_file, 'w') as f:
            json.dump(data, f, indent=4)
        os.replace(temp_file, mapping_file_path)
    except Exception as e:
        print(f"Failed to update metadata registry: {e}")

def draw_bounding_boxes(frame, boxes):
    """Draws visual detection boxes directly onto the frame copy."""
    annotated = frame.copy()
    for item in boxes:
        box = item["box"]
        # Convert coordinates to integers
        x1, y1, x2, y2 = map(int, box)
        label = f"{item['class']} {item['confidence']:.2f}"
        
        # Draw dynamic bounding boxes (Neon Green)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(annotated, label, (x1, max(y1 - 10, 20)), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    return annotated



# celery task for managing the video stream pipelines ,this will setup flags: start,pause,stop for each camera id, and will be able to start and stop the pipeline for each camera id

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
            # Trigger the video stream processing task
            process_video_stream.delay(camera_id, camera.url)
            return {"status": "success", "message": f"Camera {camera_id} pipeline started."}
        
        elif action == "pause":
            camera.status = "paused"
            db.commit()
            return {"status": "success", "message": f"Camera {camera_id} pipeline paused."}
        
        elif action == "stop":
            camera.status = "stopped"
            db.commit()
            return {"status": "success", "message": f"Camera {camera_id} pipeline stopped."}
        
        else:
            return {"status": "failed", "error": f"Invalid action '{action}' specified."}
    finally:
        db.close()





# Assuming these are imported from your project pipeline modules:
# from utils import initialize_storage, ImageScraper, MaskApplicator, YOLODetector, draw_bounding_boxes, append_to_mapping_registry

# @celery_app.task(bind=True)
# def process_video_stream(self, camera_id: int, url: str):
#     initialize_storage()

#     # Pre-create output directories for this camera ONCE at task start
#     camera_raw_dir = os.path.join(RAW_DIR, f"camera_{camera_id}")
#     camera_masked_dir = os.path.join(MASKED_DIR, f"camera_{camera_id}")
#     camera_results_dir = os.path.join(RESULTS_DIR, f"camera_{camera_id}")
#     camera_mapping_dir = os.path.join(MAPPING_DIR, f"camera_{camera_id}")
#     camera_models_dir = os.path.join(SEGFORMER_MODELS_DIR, f"camera_{camera_id}")    

#     make_dir_accessible(camera_raw_dir)
#     make_dir_accessible(camera_masked_dir)
#     make_dir_accessible(camera_results_dir)
#     make_dir_accessible(camera_mapping_dir)
#     make_dir_accessible(camera_models_dir)

#     scraper = ImageScraper(url)
#     preprocessor = MaskApplicator(camera_id)
#     detector = YOLODetector()

#     print(f"[Pipeline Initialized] Started stream monitor for Camera ID: {camera_id}")

#     while True:
#         # Create a fresh DB session for state checking & telemetry
#         db = SessionLocal()
#         try:
#             camera = db.query(Camera).filter(Camera.id == camera_id).first()

#             # Guard 1: Camera removed from Database
#             if not camera:
#                 print(f"[Pipeline Exit] Camera ID {camera_id} no longer exists in DB.")
#                 break

#             # Guard 2: Explicit STOP state
#             if camera.status == "stopped":
#                 print(f"[Pipeline Terminated] Camera ID {camera_id} state is 'stopped'. Exiting worker loop.")
#                 break

#             # Guard 3: PAUSED state (Idle loop without killing task)
#             if camera.status == "paused":
#                 print(f"[Pipeline Paused] Camera ID {camera_id} is currently paused. Retrying in 5s...")
#                 time.sleep(5)
#                 continue

#             # --- ACTIVE PROCESSING LOGIC ---
#             if camera.status == "active":
#                 start_time = time.time()

#                 frame = scraper.fetch_frame()
#                 if frame is not None:
#                     # 1. Pipeline Execution Stages
#                     masked = preprocessor.apply_mask(frame)
#                     detections = detector.detect_vehicles(masked)

#                     # 2. Build Structural Storage Entities
#                     timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
#                     frame_uid = f"cam_{camera_id}_{timestamp}"

#                     raw_path = os.path.join(camera_raw_dir, f"{frame_uid}_raw.jpg")
#                     masked_path = os.path.join(camera_masked_dir, f"{frame_uid}_masked.jpg")
#                     result_path = os.path.join(camera_results_dir, f"{frame_uid}_results.jpg")
#                     mapping_path = os.path.join(camera_mapping_dir, f"{camera.id}_mapping.json")


#                     # Annotate objects detected on a separate image array copy
#                     annotated_frame = draw_bounding_boxes(masked, detections.get("boxes", []))

#                     # 3. Persist Image Entities onto Disk
#                     cv2.imwrite(raw_path, frame)
#                     cv2.imwrite(masked_path, masked)
#                     cv2.imwrite(result_path, annotated_frame)

#                     for p in [raw_path, masked_path, result_path]:
#                         try:
#                             os.chmod(p, 0o666)
#                         except Exception:
#                             pass
#                     # 4. Map references to the master JSON Root index
#                     meta_payload = {
#                         "camera_id": camera_id,
#                         "timestamp": datetime.datetime.now().isoformat(),
#                         "vehicle_count": detections.get("vehicle_count", 0),
#                         "file_paths": {
#                             "raw": os.path.relpath(raw_path, DATA_ROOT),
#                             "masked": os.path.relpath(masked_path, DATA_ROOT),
#                             "results": os.path.relpath(result_path, DATA_ROOT)
#                         },
#                         "detections": detections.get("boxes", [])
#                     }
#                     append_to_mapping_registry(frame_uid, meta_payload, mapping_file_path=mapping_path)

#                     # 5. Database Telemetry Update
#                     elapsed_hours = (time.time() - start_time) / 3600.0
#                     camera.hours_recorded += elapsed_hours
#                     db.commit()

#         except Exception as err:
#             print(f"[Pipeline Error] Exception in loop for Camera {camera_id}: {err}")
#             db.rollback()
#         finally:
#             db.close()  # Always release DB connection before sleeping

#         # Processing Interval Delay
#         time.sleep(10)

@celery_app.task(bind=True)
def process_video_stream(self, camera_id: int, url: str):
    initialize_storage()

    # Pre-create output directories for this camera ONCE at task start
    camera_raw_dir = os.path.join(RAW_DIR, f"camera_{camera_id}")
    camera_masked_dir = os.path.join(MASKED_DIR, f"camera_{camera_id}")
    camera_results_dir = os.path.join(RESULTS_DIR, f"camera_{camera_id}")
    camera_mapping_dir = os.path.join(MAPPING_DIR, f"camera_{camera_id}")
    
    # Model directories (SegFormer & YOLO)
    camera_segformer_dir = os.path.join(SEGFORMER_MODELS_DIR, f"camera_{camera_id}")
    camera_yolo_dir = os.path.join(YOLO_MODELS_DIR, f"camera_{camera_id}")

    make_dir_accessible(camera_raw_dir)
    make_dir_accessible(camera_masked_dir)
    make_dir_accessible(camera_results_dir)
    make_dir_accessible(camera_mapping_dir)
    make_dir_accessible(camera_segformer_dir)
    make_dir_accessible(camera_yolo_dir)

    # Initialize handlers (Pass camera_id so detector locates custom weights if present)
    scraper = ImageScraper(url)
    preprocessor = MaskApplicator(camera_id)
    detector = YOLODetector(camera_id)

    print(f"[Pipeline Initialized] Started stream monitor for Camera ID: {camera_id}")

    while True:
        # Create a fresh DB session for state checking & telemetry
        db = SessionLocal()
        try:
            camera = db.query(Camera).filter(Camera.id == camera_id).first()

            # Guard 1: Camera removed from Database
            if not camera or camera.status == "stopped":
                print(f"[Pipeline Terminated] Camera ID {camera_id} stopping task.")
                scraper.close()  # <-- Clean up browser instance
                break

            if camera.status == "paused":
                time.sleep(5)
                continue

            # --- ACTIVE PROCESSING LOGIC ---
            if camera.status == "active":
                start_time = time.time()

                frame = scraper.fetch_frame()
                if frame is not None:
                    # 1. Pipeline Execution Stages
                    masked = preprocessor.apply_mask(frame)
                    detections = detector.detect_vehicles(masked)

                    # 2. Build Structural Storage Entities
                    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                    frame_uid = f"cam_{camera_id}_{timestamp}"

                    raw_path = os.path.join(camera_raw_dir, f"{frame_uid}_raw.jpg")
                    masked_path = os.path.join(camera_masked_dir, f"{frame_uid}_masked.jpg")
                    result_path = os.path.join(camera_results_dir, f"{frame_uid}_results.jpg")
                    mapping_path = os.path.join(camera_mapping_dir, f"{camera.id}_mapping.json")

                    # Annotate objects detected on a separate image array copy
                    annotated_frame = draw_bounding_boxes(masked, detections.get("boxes", []))

                    # 3. Persist Image Entities onto Disk
                    cv2.imwrite(raw_path, frame)
                    cv2.imwrite(masked_path, masked)
                    cv2.imwrite(result_path, annotated_frame)

                    for p in [raw_path, masked_path, result_path]:
                        try:
                            os.chmod(p, 0o666)
                        except Exception:
                            pass

                    # 4. Map references to the master JSON Root index
                    meta_payload = {
                        "camera_id": camera_id,
                        "timestamp": datetime.datetime.now().isoformat(),
                        "vehicle_count": detections.get("vehicle_count", 0),
                        "file_paths": {
                            "raw": os.path.relpath(raw_path, DATA_ROOT),
                            "masked": os.path.relpath(masked_path, DATA_ROOT),
                            "results": os.path.relpath(result_path, DATA_ROOT)
                        },
                        "detections": detections.get("boxes", [])
                    }
                    append_to_mapping_registry(frame_uid, meta_payload, mapping_file_path=mapping_path)

                    # 5. Database Telemetry Update
                    elapsed_hours = (time.time() - start_time) / 3600.0
                    camera.hours_recorded += elapsed_hours
                    db.commit()

        except Exception as err:
            print(f"[Pipeline Error] Exception in loop for Camera {camera_id}: {err}")
            db.rollback()
        finally:
            db.close()  # Always release DB connection before sleeping

        # Processing Interval Delay
        time.sleep(60)
@celery_app.task(name="tasks.compile_pipeline_video")
def compile_pipeline_video(camera_id: str, fps: int = 5):
    if not os.path.exists(MAPPING_FILE):
        return {"status": "failed", "error": "Metadata mapping file not found on volume"}
        
    try:
        with open(MAPPING_FILE, "r") as f:
            mappings = json.load(f)
    except Exception as e:
        return {"status": "failed", "error": f"Failed reading JSON: {str(e)}"}

    # 1. Gather frames belonging to target camera
    frames = []
    for frame_key, item in mappings.items():
        if str(item.get("camera_id")) == str(camera_id):
            frames.append({
                "timestamp": item.get("timestamp"),
                "img_path": os.path.join(DATA_DIR, item["file_paths"]["results"])
            })
            
    if not frames:
        return {"status": "failed", "error": f"No frame sequence files found for camera: {camera_id}"}
        
    frames.sort(key=lambda x: x["timestamp"])
    
    # 2. Build the nested storage directories
    output_dir = os.path.join(DATA_DIR, "raw", "animation", str(camera_id))
    os.makedirs(output_dir, exist_ok=True)
    video_output_path = os.path.join(output_dir, "pipeline_history.mp4")
    
    # 3. Read structure sizing specs from first image asset
    first_img_path = frames[0]["img_path"]
    if not os.path.exists(first_img_path):
        return {"status": "failed", "error": f"Base image file missing from volume target path: {first_img_path}"}
        
    sample_img = cv2.imread(first_img_path)
    height, width, _ = sample_img.shape
    
    # 4. Open and write out stream file content safely
    fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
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
        "frame_count": len(frames)
    }