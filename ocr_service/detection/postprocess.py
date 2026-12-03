"""Shared postprocessing: probability map -> text regions (reading order)."""
from dataclasses import dataclass
from typing import List

import numpy as np
from PIL import Image


@dataclass
class Region:
    bbox: List[int]  # [x1, y1, x2, y2] in original image coordinates
    source: str = "detector"  # "detector" | "fullpage"


def prob_map_to_regions(prob: np.ndarray, orig_w: int, orig_h: int,
                        threshold: float = 0.35) -> List[Region]:
    """Threshold the probability map, extract boxes, sort in reading order.

    Accepts (H, W), (H, W, 1) or batched (1, H, W[, 1]) float arrays.
    """
    import cv2  # lazy: heavy import, not needed for fallback mode

    prob = np.asarray(prob, dtype=np.float32)
    if prob.ndim == 4:
        prob = prob[0]
    if prob.ndim == 3:
        prob = prob[..., 0] if prob.shape[-1] == 1 else prob[0]
    binary = (prob > threshold).astype(np.uint8) * 255
    binary = cv2.resize(binary, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in contours:
        x, y, bw, bh = cv2.boundingRect(c)
        if bw < 5 or bh < 5:  # noise
            continue
        boxes.append([int(x), int(y), int(x + bw), int(y + bh)])
    boxes.sort(key=lambda b: (b[1] // max(1, (b[3] - b[1])), b[0]))
    return [Region(bbox=b, source="detector") for b in boxes]


def dequantize(tensor: np.ndarray, details: dict) -> np.ndarray:
    """Dequantize an int8/uint8 output tensor to float32 [0..1] if needed."""
    if np.issubdtype(tensor.dtype, np.floating):
        return np.asarray(tensor, dtype=np.float32)
    scale, zero = details.get("quantization", (None, None))
    if scale:
        arr = (tensor.astype(np.float32) - float(zero)) * float(scale)
        lo, hi = float(details.get("quantization_parameters", {}).get("min", 0.0)), \
                float(details.get("quantization_parameters", {}).get("max", 1.0))
        np.clip(arr, lo, hi, out=arr)
        return arr
    return np.asarray(tensor, dtype=np.float32) / 255.0
