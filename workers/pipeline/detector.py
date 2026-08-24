import os
import sys
import functools
import numpy as np
import torch
from ultralytics import YOLO

class YOLODetector:
    def __init__(self, camera_id: int = None):
        self.camera_id = camera_id
        
        self.models_root = os.getenv(
            "MODELS_ROOT", 
            "/app/models" if os.path.exists("/app/models") else os.path.expanduser("~/yolo-smart-mobility/models")
        )
        self.yolo_root = os.path.join(self.models_root, "YOLO")
        self.default_dir = os.path.join(self.yolo_root, "default")
        self.default_model_path = os.path.join(self.default_dir, "yolov8n.pt")

        self.is_custom_weights = False
        self.model_path = self._resolve_model_path()

        print(f"[YOLODetector] Loading model weights from: {self.model_path}")
        original_torch_load = torch.load
        torch.load = functools.partial(original_torch_load, weights_only=False)
        try:
            self.model = YOLO(self.model_path)
        finally:
            torch.load = original_torch_load
        print("[YOLODetector] Model initialized successfully.")

    def _resolve_model_path(self) -> str:
        if self.camera_id is None:
            self._ensure_default_model_exists()
            return self.default_model_path

        camera_dir = os.path.join(self.yolo_root, f"camera_{self.camera_id}")
        os.makedirs(camera_dir, exist_ok=True)

        valid_extensions = ('.pt', '.onnx', '.engine')
        candidates = [
            os.path.join(camera_dir, f) for f in os.listdir(camera_dir)
            if f.endswith(valid_extensions)
        ]

        if candidates:
            best_weights = [c for c in candidates if "best" in os.path.basename(c).lower()]
            selected_weights = best_weights[0] if best_weights else candidates[0]
            self.is_custom_weights = True
            print(f"[YOLODetector] Loaded custom weights for Camera {self.camera_id}: {selected_weights}")
            return selected_weights

        print(f"[YOLODetector] Folder 'camera_{self.camera_id}' is empty. Falling back to default YOLO model.")
        self._ensure_default_model_exists()
        return self.default_model_path

    def _ensure_default_model_exists(self):
        os.makedirs(self.default_dir, exist_ok=True)

    def detect_and_track_vehicles(self, frame: np.ndarray, binary_parking_mask: np.ndarray = None) -> dict:
        """
        Runs ByteTRACK on frame and filters out detections outside the valid parking area.
        
        binary_parking_mask: 
            255 at valid parking locations, 0 at masked/red locations.
        """
        if frame is None:
            return {"vehicle_count": 0, "boxes": []}

        kwargs = {
            "verbose": False,
            "persist": True,      # Retains track IDs between frames
            "tracker": "bytetrack.yaml"
        }
        if not self.is_custom_weights:
            kwargs["classes"] = [2, 3, 5, 7]  # COCO vehicle classes

        # Execute object tracking
        results = self.model.track(frame, **kwargs)

        boxes_payload = []
        vehicle_count = 0

        for result in results:
            if not result.boxes or len(result.boxes) == 0:
                continue

            # Extract tracking IDs (None if tracking failed to assign)
            track_ids = result.boxes.id.int().cpu().tolist() if result.boxes.id is not None else [None] * len(result.boxes)

            for box, track_id in zip(result.boxes, track_ids):
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                cls_name = self.model.names.get(cls_id, str(cls_id))

                # --- MASK FILTERING LOGIC ---
                if binary_parking_mask is not None:
                    # Test bottom-center point of bounding box (where car tires/base touch ground)
                    cx = int((x1 + x2) / 2)
                    cy = int(y2)  

                    # Bound checks against frame dimensions
                    h, w = binary_parking_mask.shape[:2]
                    cx = min(max(0, cx), w - 1)
                    cy = min(max(0, cy), h - 1)

                    # Skip detection if center point sits inside masked non-parking area
                    if binary_parking_mask[cy, cx] == 0:
                        continue

                boxes_payload.append({
                    "track_id": track_id,
                    "box": [x1, y1, x2, y2],
                    "confidence": conf,
                    "class": cls_name
                })
                vehicle_count += 1

        return {
            "vehicle_count": vehicle_count,
            "boxes": boxes_payload
        }