"""Reference preprocessing pipeline for OCR on engineering drawings.

This is a sanitized, standalone example. It does not include private paths,
project-specific region rules, GUI integration, or production storage logic.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image


@dataclass
class PreprocessingResult:
    processed: Image.Image
    deskew_angle: float
    lines_detected: int
    mean_intensity: float


def preprocess_for_ocr(page: Image.Image) -> PreprocessingResult:
    """Normalize a scanned drawing page before OCR.

    The steps are intentionally compact:
    - convert to grayscale;
    - sharpen thin strokes;
    - improve local contrast;
    - remove small noise;
    - estimate page skew from line segments;
    - produce an adaptive binary image for OCR.
    """

    # Normalize palette and one-bit images using their actual colors, not palette indices.
    if page.mode not in ("RGB", "RGBA", "L", "I", "F", "I;16"):
        page = page.convert("RGB")
    img_array = np.array(page)
    if img_array.dtype != np.uint8:
        img_array = cv2.normalize(img_array, None, 0, 255, cv2.NORM_MINMAX)
        img_array = img_array.astype(np.uint8)

    if len(img_array.shape) == 3 and img_array.shape[2] == 4:
        bgr = cv2.cvtColor(img_array, cv2.COLOR_RGBA2BGR)
    elif len(img_array.shape) == 3:
        bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    else:
        bgr = cv2.cvtColor(img_array, cv2.COLOR_GRAY2BGR)

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape

    gaussian = cv2.GaussianBlur(gray, (0, 0), 1.0)
    sharpened = cv2.addWeighted(gray, 1.5, gaussian, -0.5, 0)

    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(sharpened)
    denoised = cv2.medianBlur(enhanced, 3)

    edges = cv2.Canny(denoised, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        80,
        minLineLength=max(width // 8, 30),
        maxLineGap=15,
    )

    angles: list[float] = []
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
            # Include level baselines; excluding zero biases upright drawings toward text strokes.
            if abs(angle) <= 15:
                angles.append(float(angle))

    deskew_angle = float(np.median(angles)) if angles else 0.0
    if abs(deskew_angle) > 0.3:
        center = (width // 2, height // 2)
        matrix = cv2.getRotationMatrix2D(center, deskew_angle, 1.0)
        denoised = cv2.warpAffine(
            denoised,
            matrix,
            (width, height),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    cleaned = cv2.morphologyEx(denoised, cv2.MORPH_CLOSE, kernel)
    binary = cv2.adaptiveThreshold(
        cleaned,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11,
        2,
    )

    if np.mean(cleaned) < 127:
        binary = cv2.bitwise_not(binary)

    return PreprocessingResult(
        processed=Image.fromarray(binary),
        deskew_angle=deskew_angle,
        lines_detected=0 if lines is None else len(lines),
        mean_intensity=float(np.mean(cleaned)),
    )
