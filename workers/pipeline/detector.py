import functools
import os
import cv2
import numpy as np
import torch
from ultralytics import YOLO


class YOLODetector:
    def __init__(self, camera_id: int = None, conf_threshold: float = 0.35):
        self.camera_id = camera_id
        self.conf_threshold = conf_threshold

        self.models_root = os.getenv(
            "MODELS_ROOT",
            "/app/models"
            if os.path.exists("/app/models")
            else os.path.expanduser("~/yolo-smart-mobility/models"),
        )
        self.yolo_root = os.path.join(self.models_root, "YOLO")
        self.default_dir = os.path.join(self.yolo_root, "default")
        self.default_model_path = os.path.join(self.default_dir, "yolov8n.pt")

        self.is_custom_weights = False
        self.model_path = self._resolve_model_path()

        print(f"[YOLODetector] Loading model weights from: {self.model_path}", flush=True)
        original_torch_load = torch.load
        torch.load = functools.partial(original_torch_load, weights_only=False)
        try:
            self.model = YOLO(self.model_path)
        finally:
            torch.load = original_torch_load
        print("[YOLODetector] Model initialized successfully.", flush=True)

    def _resolve_model_path(self) -> str:
        if self.camera_id is None:
            self._ensure_default_model_exists()
            return self.default_model_path

        camera_dir = os.path.join(self.yolo_root, f"camera_{self.camera_id}")
        os.makedirs(camera_dir, exist_ok=True)

        valid_extensions = (".pt", ".onnx", ".engine")
        # The registry writes this marker when an operator activates a model.
        # Honour it before applying the normal best.pt fallback convention.
        active_marker = os.path.join(camera_dir, "active_model.json")
        if os.path.isfile(active_marker):
            try:
                import json
                active_name = json.load(open(active_marker)).get("filename")
                active_path = os.path.join(camera_dir, active_name or "")
                if active_name and active_path.endswith(valid_extensions) and os.path.isfile(active_path):
                    self.is_custom_weights = True
                    print(f"[YOLODetector] Loaded activated model for Camera {self.camera_id}: {active_path}", flush=True)
                    return active_path
            except (OSError, ValueError, TypeError):
                pass
        candidates = [
            os.path.join(camera_dir, f)
            for f in os.listdir(camera_dir)
            if f.endswith(valid_extensions)
        ]

        if candidates:
            best_weights = [
                c for c in candidates if "best" in os.path.basename(c).lower()
            ]
            selected_weights = best_weights[0] if best_weights else candidates[0]
            self.is_custom_weights = True
            print(
                f"[YOLODetector] Loaded custom weights for Camera {self.camera_id}: {selected_weights}",
                flush=True,
            )
            return selected_weights

        print(
            f"[YOLODetector] Folder 'camera_{self.camera_id}' is empty. Falling back to default YOLO model.",
            flush=True,
        )
        self._ensure_default_model_exists()
        return self.default_model_path

    def _ensure_default_model_exists(self):
        os.makedirs(self.default_dir, exist_ok=True)

    def detect_and_track_vehicles(
        self,
        frame: np.ndarray,
        binary_parking_mask: np.ndarray = None,
        conf: float = None,
    ) -> dict:
        """
        Runs ByteTrack on frame and filters out detections outside the valid parking area.

        binary_parking_mask:
            255 at valid parking locations, 0 at masked/red locations.
        """
        if frame is None:
            return {"vehicle_count": 0, "boxes": []}

        effective_conf = self.conf_threshold if conf is None else conf

        kwargs = {
            "verbose": False,
            "persist": True,
            "tracker": "bytetrack.yaml",
            "conf": effective_conf,
        }
        if not self.is_custom_weights:
            kwargs["classes"] = [2, 3, 5, 7]  # COCO vehicle classes

        results = self.model.track(frame, **kwargs)

        boxes_payload = []
        vehicle_count = 0

        for result in results:
            if not result.boxes or len(result.boxes) == 0:
                continue

            track_ids = (
                result.boxes.id.int().cpu().tolist()
                if result.boxes.id is not None
                else [None] * len(result.boxes)
            )

            for box, track_id in zip(result.boxes, track_ids):
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf_score = float(box.conf[0])
                cls_id = int(box.cls[0])
                cls_name = self.model.names.get(cls_id, str(cls_id))

                if binary_parking_mask is not None:
                    cx = int((x1 + x2) / 2)
                    cy = int(y2)

                    h, w = binary_parking_mask.shape[:2]
                    cx = min(max(0, cx), w - 1)
                    cy = min(max(0, cy), h - 1)

                    if binary_parking_mask[cy, cx] == 0:
                        continue

                boxes_payload.append(
                    {
                        "track_id": track_id,
                        "box": [x1, y1, x2, y2],
                        "confidence": conf_score,
                        "class": cls_name,
                    }
                )
                vehicle_count += 1

        # Guard against duplicate boxes from custom weights / tracker handoff.
        boxes_payload.sort(key=lambda item: item["confidence"], reverse=True)
        deduplicated = []
        for candidate in boxes_payload:
            x1, y1, x2, y2 = candidate["box"]
            candidate_area = max(0, x2 - x1) * max(0, y2 - y1)
            duplicate = False
            for accepted in deduplicated:
                if accepted["class"] != candidate["class"]:
                    continue
                ax1, ay1, ax2, ay2 = accepted["box"]
                intersection = max(0, min(x2, ax2) - max(x1, ax1)) * max(0, min(y2, ay2) - max(y1, ay1))
                union = candidate_area + max(0, ax2 - ax1) * max(0, ay2 - ay1) - intersection
                if union and intersection / union >= 0.7:
                    duplicate = True
                    break
            if not duplicate:
                deduplicated.append(candidate)

        return {"vehicle_count": len(deduplicated), "boxes": deduplicated}

    @staticmethod
    def draw_detections(frame: np.ndarray, boxes: list) -> np.ndarray:
        """Draws bounding boxes and labels onto a copy of frame."""
        annotated = frame.copy()
        for item in boxes or []:
            box = item.get("box")
            if not box or len(box) < 4:
                continue
            x1, y1, x2, y2 = map(int, box)
            cls_name = item.get("class", "vehicle")
            conf_score = item.get("confidence", 0.0)
            track_id = item.get("track_id")
            id_prefix = f"#{track_id} " if track_id is not None else ""
            label = f"{id_prefix}{cls_name} {conf_score:.2f}"

            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                annotated,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2,
            )
        return annotated
