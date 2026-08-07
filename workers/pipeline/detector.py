import os
import sys
import functools
import torch
from ultralytics import YOLO

class YOLODetector:
    def __init__(self, camera_id: int = None):
        self.camera_id = camera_id
        
        # Default to /app/models inside Docker containers, fallback to local path if unset
        self.models_root = os.getenv(
            "MODELS_ROOT", 
            "/app/models" if os.path.exists("/app/models") else os.path.expanduser("~/yolo-smart-mobility/models")
        )
        self.yolo_root = os.path.join(self.models_root, "YOLO")
        self.default_dir = os.path.join(self.yolo_root, "default")
        self.default_model_path = os.path.join(self.default_dir, "yolov8n.pt")

        self.is_custom_weights = False
        self.model_path = self._resolve_model_path()

        # Load YOLO model
        print(f"[YOLODetector] Loading model weights from: {self.model_path}")
        original_torch_load = torch.load
        torch.load = functools.partial(original_torch_load, weights_only=False)
        try:
            self.model = YOLO(self.model_path)
        finally:
            torch.load = original_torch_load
        print("[YOLODetector] Model initialized successfully.")

    def _resolve_model_path(self) -> str:
        """
        1. Guarantees camera_{id} folder exists.
        2. Checks for camera-specific weights (.pt, .onnx, .engine).
        3. If found, sets is_custom_weights = True and returns custom weights path.
        4. If empty/missing, falls back to default model.
        """
        if self.camera_id is None:
            self._ensure_default_model_exists()
            return self.default_model_path

        # Step 1: Ensure camera_{id} directory exists
        camera_dir = os.path.join(self.yolo_root, f"camera_{self.camera_id}")
        os.makedirs(camera_dir, exist_ok=True)

        # Step 2: Check for valid weight files inside
        valid_extensions = ('.pt', '.onnx', '.engine')
        candidates = [
            os.path.join(camera_dir, f) for f in os.listdir(camera_dir)
            if f.endswith(valid_extensions)
        ]

        # Step 3: Use custom weights if present
        if candidates:
            best_weights = [c for c in candidates if "best" in os.path.basename(c).lower()]
            selected_weights = best_weights[0] if best_weights else candidates[0]
            
            # FIX 1: Set flag so class filtering is skipped for custom 6-class model
            self.is_custom_weights = True
            print(f"[YOLODetector] Loaded custom weights for Camera {self.camera_id}: {selected_weights}")
            return selected_weights

        # Step 4: Fallback to default if folder is empty
        print(f"[YOLODetector] Folder 'camera_{self.camera_id}' is empty. Falling back to default YOLO model.")
        self._ensure_default_model_exists()
        return self.default_model_path

    def _ensure_default_model_exists(self):
        os.makedirs(self.default_dir, exist_ok=True)

    def detect_vehicles(self, frame):
        if frame is None:
            return {"vehicle_count": 0, "boxes": []}

        kwargs = {"verbose": False}
        if not self.is_custom_weights:
            # Filter COCO classes (car, motorcycle, bus, truck) only for pretrained model
            kwargs["classes"] = [2, 3, 5, 7]

        results = self.model(frame, **kwargs)

        boxes_payload = []
        vehicle_count = 0

        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                cls_name = self.model.names.get(cls_id, str(cls_id))

                boxes_payload.append({
                    "box": [x1, y1, x2, y2],
                    "confidence": conf,
                    "class": cls_name
                })
                vehicle_count += 1

        return {
            "vehicle_count": vehicle_count,
            "boxes": boxes_payload
        }