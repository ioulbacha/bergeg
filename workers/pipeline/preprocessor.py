import os
import re
import sys
import types
import logging
from collections import deque
from datetime import datetime, time
from pathlib import Path

import cv2
import numpy as np
import torch

# 1. Intercept MultiScaleDeformableAttention BEFORE mask2former gets imported.
# Mask2Former's ms_deform_attn_func.py throws a ModuleNotFoundError if this C++ extension isn't found.
try:
    import MultiScaleDeformableAttention
except ImportError:
    # Pure PyTorch implementation fallback for CPU evaluation
    def ms_deform_attn_core_pytorch(value, spatial_shapes, level_start_index, sampling_locations, attention_weights, im2col_step):
        N_, S_, M_, D_ = value.shape
        _, Lq_, M_, L_, P_, _ = sampling_locations.shape
        value_list = value.split([H_ * W_ for H_, W_ in spatial_shapes], dim=1)
        sampling_grids = 2 * sampling_locations - 1
        output = []
        for lid_, (H_, W_) in enumerate(spatial_shapes):
            value_l_ = value_list[lid_].flatten(2).transpose(1, 2).reshape(N_ * M_, D_, H_, W_)
            sampling_grid_l_ = sampling_grids[:, :, :, lid_].transpose(1, 2).flatten(0, 1)
            sampling_value_l_ = torch.nn.functional.grid_sample(
                value_l_, sampling_grid_l_, mode='bilinear', padding_mode='zeros', align_corners=False
            )
            output.append(sampling_value_l_)
        attn_weights = attention_weights.transpose(1, 2).reshape(N_ * M_, 1, Lq_, L_ * P_)
        output = torch.stack(output, dim=-2).flatten(-2)
        output = (output * attn_weights).sum(-1).view(N_, M_ * D_, Lq_).transpose(1, 2)
        return output

    # Build a stub module with real PyTorch functions rather than MagicMock
    msda_module = types.ModuleType("MultiScaleDeformableAttention")
    msda_module.ms_deform_attn_forward = ms_deform_attn_core_pytorch
    msda_module.ms_deform_attn_backward = lambda *args: None
    sys.modules["MultiScaleDeformableAttention"] = msda_module

from detectron2.config import get_cfg
from detectron2.engine import DefaultPredictor
from detectron2.projects.deeplab import add_deeplab_config

# 2. Now safe to import mask2former
from mask2former.config import add_maskformer2_config

# Configure logger for MaskApplicator
logger = logging.getLogger("MaskApplicator")
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter('[%(asctime)s] [%(name)s] [%(levelname)s] %(message)s')
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


def _parse_time_str(val: str | time | None, default: time) -> time:
    if isinstance(val, time):
        return val
    if not val:
        return default
    parts = [int(p) for p in str(val).strip().split(":")]
    if len(parts) == 2:
        return time(parts[0], parts[1], 0)
    if len(parts) == 3:
        return time(parts[0], parts[1], parts[2])
    return default


def parse_timestamp_from_name(frame_name: str | None) -> time | None:
    """Extract HH:MM:SS from filenames like cam_1_20261129_183000_123456_raw.jpg."""
    if not frame_name:
        return None
    match = re.search(r"_\d{8}_(\d{2})(\d{2})(\d{2})_", Path(frame_name).name)
    if not match:
        return None
    return time(int(match.group(1)), int(match.group(2)), int(match.group(3)))


def is_nighttime(
    sample_time: time | None = None,
    night_start: time = time(18, 0),
    night_end: time = time(6, 0),
) -> bool:
    """Return True when sample_time (or current clock time) falls inside the night window."""
    t = sample_time if sample_time is not None else datetime.now().time()
    if night_start > night_end:
        return t >= night_start or t < night_end
    return night_start <= t < night_end


def enhance_low_light(frame: np.ndarray, gamma: float = 0.72, clip_limit: float = 2.0) -> np.ndarray:
    """Brighten shadows and boost local contrast on dark BGR frames before inference."""
    inv_gamma = 1.0 / max(gamma, 1e-3)
    lut = np.array([((i / 255.0) ** inv_gamma) * 255.0 for i in range(256)], dtype=np.uint8)
    gamma_frame = cv2.LUT(frame, lut)

    lab = cv2.cvtColor(gamma_frame, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l_channel)
    return cv2.cvtColor(cv2.merge((l_enhanced, a_channel, b_channel)), cv2.COLOR_LAB2BGR)


class MaskApplicator:
    def __init__(
        self,
        camera_id: int = None,
        model_path: str = None,
        device: str = None,
        night_start: str | time = None,
        night_end: str | time = None,
        night_gamma: float = 0.72,
        night_clahe_clip: float = 2.0,
        auto_dark_luma_threshold: float | None = 45.0,
    ):
        self.camera_id = camera_id

        env_night_start = os.getenv("NIGHT_START", "18:00")
        env_night_end = os.getenv("NIGHT_END", "06:00")
        self.night_start = _parse_time_str(night_start if night_start is not None else env_night_start, time(18, 0))
        self.night_end = _parse_time_str(night_end if night_end is not None else env_night_end, time(6, 0))
        self.night_gamma = float(os.getenv("NIGHT_GAMMA", str(night_gamma)))
        self.night_clahe_clip = float(os.getenv("NIGHT_CLAHE_CLIP", str(night_clahe_clip)))
        self.auto_dark_luma_threshold = auto_dark_luma_threshold

        # 1. Resolve candidate root directories
        file_dir = Path(__file__).resolve().parent  # pipeline/ directory
        project_root = file_dir.parent             # /app or /root/yolo-smart-mobility

        raw_candidate_roots = [
            os.getenv("MASK2FORMER_MODELS_ROOT"),
            str(project_root / "models" / "Mask2Former"),
            "/app/models/Mask2Former",
        ]

        # Filter out None/empty and preserve deduplicated paths
        candidate_roots = []
        for p in raw_candidate_roots:
            if p:
                abs_p = os.path.abspath(os.path.expanduser(p))
                if abs_p not in candidate_roots:
                    candidate_roots.append(abs_p)

        # Helper function to check and return existing config path (.yaml or .yml)
        def get_config_path(path: str) -> str | None:
            if not path or not os.path.isdir(path):
                return None
            for ext in ["config.yaml", "config.yml"]:
                config_candidate = os.path.join(path, ext)
                if os.path.exists(config_candidate):
                    return config_candidate
            return None

        # Validation function verifying mask2former.pth and (config.yaml OR config.yml)
        def is_valid_model_dir(path: str) -> bool:
            if not path or not os.path.isdir(path):
                return False
            config_file = get_config_path(path)
            weights_file = os.path.join(path, "mask2former.pth")
            return (config_file is not None) and os.path.exists(weights_file)

        selected_model_path = None
        selection_reason = ""

        # 2. Explicit model_path provided
        if model_path:
            abs_custom = os.path.abspath(os.path.expanduser(model_path))
            if is_valid_model_dir(abs_custom):
                selected_model_path = abs_custom
                selection_reason = "Explicitly provided model_path parameter"
            else:
                logger.warning(
                    f"Provided model_path '{abs_custom}' does not contain both 'mask2former.pth' "
                    f"and 'config.yaml'/'config.yml'."
                )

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

        # 5. Error out if valid Mask2Former files were not found
        if not selected_model_path:
            searched_paths = "\n - ".join(candidate_roots)
            error_msg = (
                f"Cannot find 'mask2former.pth' and 'config.yaml'/'config.yml' for camera_id={camera_id}.\n"
                f"Searched across candidate root directories:\n - {searched_paths}"
            )
            logger.error(error_msg)
            raise FileNotFoundError(f"[MaskApplicator Error] {error_msg}")

        self.model_path = selected_model_path

        # 6. Device setup
        self.device_str = device if device else ("cuda" if torch.cuda.is_available() else "cpu")

        # Explicit Initialization Log
        logger.info(
            f"Active Model Loaded | Path: '{self.model_path}' | "
            f"Camera ID: {self.camera_id} | Reason: {selection_reason} | "
            f"Device: {self.device_str} | Night Window: {self.night_start.strftime('%H:%M')}–{self.night_end.strftime('%H:%M')}"
        )

        # 7. Load Detectron2 Mask2Former Predictor
        cfg = get_cfg()
        add_deeplab_config(cfg)
        add_maskformer2_config(cfg)

        cfg.set_new_allowed(True)

        config_file_path = get_config_path(self.model_path)
        weights_file_path = os.path.join(self.model_path, "mask2former.pth")

        cfg.merge_from_file(config_file_path)
        cfg.MODEL.WEIGHTS = weights_file_path
        cfg.MODEL.DEVICE = self.device_str

        self.predictor = DefaultPredictor(cfg)
        self._activation = None
        conv_layers = [module for module in self.predictor.model.modules() if isinstance(module, torch.nn.Conv2d)]
        self._activation_hook = conv_layers[-1].register_forward_hook(self._capture_activation) if conv_layers else None

    def _capture_activation(self, _module, _inputs, output):
        """Keep the final convolution feature map for operator inspection."""
        tensor = output[0] if isinstance(output, (list, tuple)) else output
        if isinstance(tensor, torch.Tensor) and tensor.ndim == 4:
            self._activation = tensor.detach().float().cpu()[0]

    def activation_heatmap(self, frame: np.ndarray) -> np.ndarray | None:
        """Render a Grad-CAM-style aggregate of the final convolution activations."""
        if self._activation is None or frame is None:
            return None
        activation = self._activation.abs().mean(dim=0).numpy()
        activation = cv2.resize(activation, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_CUBIC)
        activation -= activation.min()
        maximum = activation.max()
        if maximum <= 1e-8:
            return None
        heat = cv2.applyColorMap(np.uint8(255 * activation / maximum), cv2.COLORMAP_JET)
        return cv2.addWeighted(frame, 0.45, heat, 0.55, 0)

    def _should_use_night_enhancement(
        self,
        frame: np.ndarray,
        frame_name: str | None = None,
        sample_time: time | None = None,
        night_mode: bool | None = None,
    ) -> tuple[bool, float]:
        gray_luma = float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean())
        if night_mode is not None:
            return bool(night_mode), gray_luma

        parsed_time = sample_time or parse_timestamp_from_name(frame_name)
        time_is_night = is_nighttime(parsed_time, self.night_start, self.night_end)
        dark_by_luma = (
            self.auto_dark_luma_threshold is not None
            and gray_luma < self.auto_dark_luma_threshold
        )
        return (time_is_night or dark_by_luma), gray_luma

    def generate_mask(
        self,
        frame: np.ndarray,
        frame_name: str | None = None,
        sample_time: time | None = None,
        night_mode: bool | None = None,
    ) -> np.ndarray:
        use_night, gray_luma = self._should_use_night_enhancement(
            frame=frame,
            frame_name=frame_name,
            sample_time=sample_time,
            night_mode=night_mode,
        )
        model_input = (
            enhance_low_light(frame, gamma=self.night_gamma, clip_limit=self.night_clahe_clip)
            if use_night
            else frame
        )
        logger.info(
            f"[MaskApplicator] Night enhancement: {use_night} | Mean luma: {gray_luma:.1f} | "
            f"Frame: {frame_name or 'in-memory'}"
        )

        self._activation = None
        outputs = self.predictor(model_input)

        if "sem_seg" in outputs:
            sem_seg_tensor = outputs["sem_seg"]  # Shape: (NUM_CLASSES, H, W)
            pred_classes = sem_seg_tensor.argmax(dim=0).cpu().numpy()

            unique_classes, counts = np.unique(pred_classes, return_counts=True)
            logger.info(f"[MaskApplicator Debug] Predicted class pixel counts: {dict(zip(unique_classes.tolist(), counts.tolist()))}")

            # Assuming Class 0 represents vehicles (as confirmed by your current output)
            VEHICLE_CLASS_ID = 0

            # Mask = 255 for vehicles, 0 for background (roads, buildings, etc.)
            vehicle_mask = (pred_classes == VEHICLE_CLASS_ID).astype(np.uint8) * 255

        elif "instances" in outputs:
            instances = outputs["instances"].to("cpu")
            if len(instances) > 0 and instances.has("pred_masks"):
                # Combine all detected vehicle instance masks
                combined_mask = instances.pred_masks.any(dim=0).numpy()
                vehicle_mask = combined_mask.astype(np.uint8) * 255
            else:
                vehicle_mask = np.zeros((frame.shape[0], frame.shape[1]), dtype=np.uint8)
        else:
            vehicle_mask = np.zeros((frame.shape[0], frame.shape[1]), dtype=np.uint8)

        return vehicle_mask

    def apply_mask(
        self,
        frame: np.ndarray,
        vehicle_mask: np.ndarray = None,
        frame_name: str | None = None,
        sample_time: time | None = None,
        night_mode: bool | None = None,
    ) -> np.ndarray:
        logger.info(f"[MaskApplicator] Applying non-vehicle overlay to frame | Active Model Path: '{self.model_path}'")

        # vehicle_mask is 255 at vehicle locations, 0 elsewhere
        vehicle_mask = (
            vehicle_mask
            if vehicle_mask is not None
            else self.generate_mask(
                frame=frame,
                frame_name=frame_name,
                sample_time=sample_time,
                night_mode=night_mode,
            )
        )

        # Invert: 255 for roads/buildings/background, 0 for vehicles
        background_mask = cv2.bitwise_not(vehicle_mask)

        # Create overlay base
        overlay = frame.copy()

        # Apply red color [BGR: 0, 0, 255] only to roads, buildings, and background
        overlay[background_mask > 0] = [0, 0, 255]

        # Blend original frame (60%) with overlay (40%) for a light red tint
        masked_frame = cv2.addWeighted(frame, 0.6, overlay, 0.4, 0)

        return masked_frame


class TemporalMaskAverager:
    """Keeps vehicle pixels that recur through a recent capture interval."""
    def __init__(self):
        self._masks = deque()
        self._shape = None

    def update(self, vehicle_mask: np.ndarray, window_frames: int, presence_ratio: float) -> np.ndarray:
        if self._shape != vehicle_mask.shape:
            self._masks.clear()
            self._shape = vehicle_mask.shape
        while len(self._masks) >= window_frames:
            self._masks.popleft()
        self._masks.append((vehicle_mask > 0).astype(np.float32))
        average = np.mean(np.stack(self._masks, axis=0), axis=0)
        stable = (average >= presence_ratio) & (vehicle_mask > 0)
        return stable.astype(np.uint8) * 255

    @staticmethod
    def apply(frame: np.ndarray, stable_mask: np.ndarray) -> np.ndarray:
        """Return a detector-safe final mask: stable pixels, black elsewhere."""
        return cv2.bitwise_and(frame, frame, mask=stable_mask)
