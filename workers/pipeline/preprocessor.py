import os
import cv2
import logging
import numpy as np
import torch
from pathlib import Path
from transformers import SegformerForSemanticSegmentation

# Configure logger for MaskApplicator
logger = logging.getLogger("MaskApplicator")
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter('[%(asctime)s] [%(name)s] [%(levelname)s] %(message)s')
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


class MaskApplicator:
    def __init__(self, camera_id: int = None, model_path: str = None, device: str = None):
        self.camera_id = camera_id
        
        # 1. Resolve potential root candidate directories inside containers/workspace
        file_dir = Path(__file__).resolve().parent  # pipeline/ directory
        project_root = file_dir.parent             # /app or /root/yolo-smart-mobility

        candidate_roots = [
            os.getenv("SEGFORMER_MODELS_ROOT"),
            str(project_root / "models"),
            str(project_root / "models" / "SegFormer"),
            "/app/models",
            "/app/models/SegFormer",
            "/root/yolo-smart-mobility/models",
            "/root/yolo-smart-mobility/models/SegFormer",
        ]
        
        # Filter out None or empty paths
        candidate_roots = [os.path.abspath(os.path.expanduser(p)) for p in candidate_roots if p]

        def is_valid_model_dir(path: str) -> bool:
            if not path:
                return False
            config_file = os.path.join(path, "config.json")
            return os.path.exists(config_file)

        selected_model_path = None
        selection_reason = ""

        # 2. If an explicit model_path was passed into __init__
        if model_path:
            abs_custom = os.path.abspath(os.path.expanduser(model_path))
            if is_valid_model_dir(abs_custom):
                selected_model_path = abs_custom
                selection_reason = f"Explicitly provided model_path parameter"
            else:
                logger.warning(f"Provided model_path '{abs_custom}' does not contain 'config.json'.")

        # 3. Check for camera-specific model first across candidate roots
        if not selected_model_path and camera_id is not None:
            for root in candidate_roots:
                camera_dir = os.path.join(root, f"camera_{camera_id}")
                if is_valid_model_dir(camera_dir):
                    selected_model_path = camera_dir
                    selection_reason = f"Found camera-specific model for camera_id={camera_id}"
                    break

        # 4. Fall back to default/ model across candidate roots
        if not selected_model_path:
            for root in candidate_roots:
                default_dir = os.path.join(root, "default")
                if is_valid_model_dir(default_dir):
                    selected_model_path = default_dir
                    selection_reason = f"Fallback default model (camera_{camera_id} model not found)"
                    break

        # 5. Fail gracefully if config.json was not found in any path
        if not selected_model_path:
            searched_paths = "\n - ".join(candidate_roots)
            error_msg = (
                f"Cannot find 'config.json' for camera_id={camera_id}.\n"
                f"Searched across candidate root directories:\n - {searched_paths}"
            )
            logger.error(error_msg)
            raise FileNotFoundError(f"[MaskApplicator Error] {error_msg}")

        self.model_path = selected_model_path

        # 6. Device setup
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        # Explicit Initialization Log
        logger.info(
            f"Active Model Loaded | Path: '{self.model_path}' | "
            f"Camera ID: {self.camera_id} | Reason: {selection_reason} | Device: {self.device}"
        )

        self.model = SegformerForSemanticSegmentation.from_pretrained(
            self.model_path,
            local_files_only=True
        )
        self.model.to(self.device)
        self.model.eval()

        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def generate_mask(self, frame: np.ndarray) -> np.ndarray:
        # Log active model path during execution cycle
        logger.debug(f"Generating mask using model at: '{self.model_path}' for Camera ID: {self.camera_id}")

        orig_h, orig_w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resized_frame = cv2.resize(rgb_frame, (512, 512), interpolation=cv2.INTER_LINEAR)

        norm_img = (resized_frame.astype(np.float32) / 255.0 - self.mean) / self.std
        input_tensor = torch.tensor(norm_img, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).to(self.device)

        with torch.no_grad():
            outputs = self.model(pixel_values=input_tensor)
            logits = outputs.logits
            upsampled_logits = torch.nn.functional.interpolate(
                logits, size=(orig_h, orig_w), mode="bilinear", align_corners=False
            )
            pred_mask = torch.argmax(upsampled_logits, dim=1).squeeze(0).cpu().numpy()

        binary_mask = (pred_mask > 0).astype(np.uint8) * 255
        return binary_mask

    def apply_mask(self, frame: np.ndarray) -> np.ndarray:
        # Per-execution path log
        logger.info(f"[MaskApplicator] Applying mask to frame | Active Model Path: '{self.model_path}'")
        
        binary_mask = self.generate_mask(frame)
        return cv2.bitwise_and(frame, frame, mask=binary_mask)