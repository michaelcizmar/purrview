"""Object detection wrapper using YOLOv8 for cat detection."""

import logging
from dataclasses import dataclass
from typing import List, Optional, Tuple
import cv2
import numpy as np
from ultralytics import YOLO
import config

logger = logging.getLogger(__name__)


@dataclass
class Detection:
    """Represents a detected cat with bounding box and confidence."""

    label: str
    confidence: float
    bbox: Tuple[float, float, float, float]  # (x1, y1, x2, y2)


class CatDetector:
    """Wrapper for YOLOv8 model optimized for cat detection on CPU."""

    def __init__(self, model_path: str = None, device: str = "cpu"):
        """
        Initialize the detector with YOLOv8 model.

        Args:
            model_path: Path to YOLO model file (will download if not exists).
                       If None, uses value from config file.
            device: Device to run inference on ('cpu' or 'cuda')
        """
        if model_path is None:
            model_path = config.get_model_name()
        logger.info(f"Loading YOLO model: {model_path}")
        try:
            self.model = YOLO(model_path)
            self.model.to(device)
            # Set model to use smaller input size for better CPU performance
            # This can be adjusted: smaller = faster but less accurate
            self.imgsz = config.get_model_size()
            logger.info(f"Model loaded successfully. Using device: {device}, input size: {self.imgsz}")
        except Exception as e:
            logger.error(f"Failed to load detection model: {e}")
            raise RuntimeError(f"Failed to load detection model: {e}")

    def detect_cats(
        self, frame: np.ndarray, threshold: float = None
    ) -> List[Detection]:
        """
        Detect cats in a frame.

        Args:
            frame: BGR image as numpy array (OpenCV format)
            threshold: Minimum confidence threshold for detections.
                      If None, uses value from config file.

        Returns:
            List of Detection objects for cats above the threshold
        """
        if frame is None or frame.size == 0:
            return []

        if threshold is None:
            threshold = config.get_detection_threshold()

        try:
            # Run inference
            # Note: imgsz parameter controls input size - smaller values run faster
            # on CPU but may reduce accuracy. Adjust model_size in config.yaml
            # if you need better performance (e.g., 416) or accuracy (e.g., 640).
            results = self.model(frame, imgsz=self.imgsz, conf=threshold, device="cpu", verbose=False)

            detections: List[Detection] = []

            cat_class_id = config.get_cat_class_id()

            for result in results:
                boxes = result.boxes
                if boxes is None:
                    continue

                for box in boxes:
                    # Check if this is a cat detection
                    # COCO class 15 is "cat"
                    class_id = int(box.cls[0])
                    if class_id == cat_class_id:
                        confidence = float(box.conf[0])
                        if confidence >= threshold:
                            # Get bounding box coordinates
                            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                            detections.append(
                                Detection(
                                    label="cat",
                                    confidence=confidence,
                                    bbox=(float(x1), float(y1), float(x2), float(y2)),
                                )
                            )

            return detections
        except Exception as e:
            logger.error(f"Error during detection: {e}")
            return []
