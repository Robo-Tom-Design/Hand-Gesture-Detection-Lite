"""
Live webcam demo: segmentation + ROI crop + gesture classification.

Pipeline per frame:
  1) Capture webcam frame (BGR, OpenCV).
  2) Resize/letterbox to 480x640.
  3) Convert to RGB, normalise to [0,1], make fake depth, run segmenter.
  4) Post-process mask (threshold + largest connected component), get bbox.
  5) Expand bbox to square with some context, crop RGB + mask, resize to 224x224.
  6) Stack to RGBM, run cropped classifier, overlay predicted gesture + bbox.
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
import sys
import time


# --------------------------- CONFIG ---------------------------------

TARGET_WIDTH = 640
TARGET_HEIGHT = 480
CROP_SIZE = 224
CROP_SCALE = 1.2  # how much extra context around the bbox

# Segmenter checkpoint (overnight RGB segmentation)
SEGMENTER_CKPT = "Weights/best_rgb_seg.pt"

# Mask-only classifier checkpoint (overnight)
CLASSIFIER_CKPT = "Weights/best_m_clf.pt"

# If you want label names:
GESTURE_LABELS = {
    0: "call",
    1: "dislike",
    2: "like",
    3: "ok",
    4: "one",
    5: "palm",
    6: "peace",
    7: "rock",
    8: "stop",
    9: "three",
}


# --------------------------- IMPORT MODELS ---------------------------

PROJECT_ROOT = Path(__file__).resolve().parent

from Models.segmentation import HandAnalysisSegmenterModel  # noqa
from Models.classifier import (  # noqa
    GestureClassificationMasksOnlyROICropModel,
)


# --------------------------- GEOMETRY HELPERS ------------------------


def resize_with_letterbox(frame_bgr, target_w=TARGET_WIDTH, target_h=TARGET_HEIGHT):
    """
    Resize a BGR frame to (target_h, target_w) with preserved aspect ratio
    and letterboxing (black bars) if needed.
    """
    h, w = frame_bgr.shape[:2]
    scale = min(target_w / w, target_h / h)
    new_w = int(w * scale)
    new_h = int(h * scale)

    resized = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    canvas = np.zeros((target_h, target_w, 3), dtype=frame_bgr.dtype)
    x_offset = (target_w - new_w) // 2
    y_offset = (target_h - new_h) // 2
    canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w, :] = resized

    return canvas


def largest_component_mask(binary_mask: np.ndarray) -> np.ndarray:
    """
    Keep only the largest connected component in a binary mask.
    """
    from scipy import ndimage

    if binary_mask.sum() == 0:
        return binary_mask

    labeled, num_features = ndimage.label(binary_mask)
    if num_features <= 1:
        return binary_mask

    sizes = ndimage.sum(binary_mask, labeled, index=range(1, num_features + 1))
    largest_label = int(np.argmax(sizes)) + 1
    return (labeled == largest_label).astype(np.uint8)


def mask_to_bbox_pixels(mask_binary: np.ndarray):
    """
    Derive tight XYXY pixel bounding box from a binary mask.
    Returns (x1, y1, x2, y2) or None if no foreground.
    """
    ys, xs = np.where(mask_binary > 0)
    if ys.size == 0 or xs.size == 0:
        return None
    x1 = int(xs.min())
    y1 = int(ys.min())
    x2 = int(xs.max())
    y2 = int(ys.max())
    return (x1, y1, x2, y2)


def compute_square_crop(x1, y1, x2, y2, H, W, scale: float = CROP_SCALE):
    """
    Given a bbox and image size, compute a square crop with some extra context.
    """
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    w_box = max(1.0, float(x2 - x1))
    h_box = max(1.0, float(y2 - y1))
    side = max(w_box, h_box) * float(scale)
    half = 0.5 * side

    x1_sq = int(max(0, round(cx - half)))
    y1_sq = int(max(0, round(cy - half)))
    x2_sq = int(min(W, round(cx + half)))
    y2_sq = int(min(H, round(cy + half)))

    if x2_sq <= x1_sq or y2_sq <= y1_sq:
        x1_sq, y1_sq, x2_sq, y2_sq = 0, 0, W, H

    return x1_sq, y1_sq, x2_sq, y2_sq


# --------------------------- MODEL LOADING ---------------------------


def load_models(device):
    # Segmenter
    seg = HandAnalysisSegmenterModel().to(device)
    seg_ckpt = torch.load(PROJECT_ROOT / SEGMENTER_CKPT, map_location=device)
    seg_state = seg_ckpt.get("model_state_dict", seg_ckpt)
    seg.load_state_dict(seg_state, strict=True)
    seg.eval()

    # Mask-only classifier
    clf = GestureClassificationMasksOnlyROICropModel(
        num_classes=len(GESTURE_LABELS)
    ).to(device)
    clf_ckpt = torch.load(PROJECT_ROOT / CLASSIFIER_CKPT, map_location=device)
    clf_state = clf_ckpt.get("model_state_dict", clf_ckpt)
    clf.load_state_dict(clf_state, strict=True)
    clf.eval()

    return seg, clf


# --------------------------- MAIN PIPELINE ---------------------------


def process_frame(frame_bgr, seg_model, clf_model, device):
    """
    Full pipeline on a single BGR frame:
      - resize/letterbox
      - segment (with fake depth)
      - post-process mask
      - bbox + square crop
      - build cropped RGBM
      - classify
      - overlay bbox + label
    Returns the annotated frame for display.
    """
    # Resize for consistent input
    frame_resized = resize_with_letterbox(frame_bgr, TARGET_WIDTH, TARGET_HEIGHT)
    H, W = frame_resized.shape[:2]

    # BGR -> RGB, [0,1]
    frame_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
    frame_rgb_f = frame_rgb.astype(np.float32) / 255.0
    rgb_tensor = torch.from_numpy(frame_rgb_f).permute(2, 0, 1).unsqueeze(0).to(device)  # [1,3,H,W]

    # Fake depth (zeros)
    depth_fake = torch.zeros((1, 1, H, W), device=device)
    rgbd = torch.cat([rgb_tensor, depth_fake], dim=1)  # [1,4,H,W]

    # ---- Segmentation ----
    with torch.no_grad():
        pred_mask = seg_model(rgbd)  # [1,1,h',w']

    # Resize to input size if needed
    if pred_mask.shape[2:] != (H, W):
        pred_mask = F.interpolate(pred_mask, size=(H, W), mode="bilinear", align_corners=False)

    mask_np = pred_mask[0, 0].cpu().numpy()
    mask_bin = (mask_np > 0.5).astype(np.uint8)
    mask_pp = largest_component_mask(mask_bin)

    # ---- Bbox + crop ----
    bbox = mask_to_bbox_pixels(mask_pp)
    if bbox is None:
        x1, y1, x2, y2 = 0, 0, W, H
    else:
        x1, y1, x2, y2 = bbox

    x1_sq, y1_sq, x2_sq, y2_sq = compute_square_crop(x1, y1, x2, y2, H, W, scale=CROP_SCALE)

    # Crop mask region
    mask_crop = mask_pp[y1_sq:y2_sq, x1_sq:x2_sq]          # (h,w) uint8 {0,1}

    if mask_crop.size == 0:
        # Degenerate crop; just return original frame
        return frame_resized

    # Resize mask crop to CROP_SIZE x CROP_SIZE
    mask_crop_img = cv2.resize(
        (mask_crop * 255).astype(np.uint8),
        (CROP_SIZE, CROP_SIZE),
        interpolation=cv2.INTER_NEAREST,
    )

    mask_crop_f = (mask_crop_img.astype(np.float32) / 255.0)  # [0,1]

    # Build mask-only tensor (B,1,H,W)
    mask_tensor = (
        torch.from_numpy(mask_crop_f).unsqueeze(0).unsqueeze(0).to(device)
    )  # [1,1,H,W]

    # ---- Classification ----
    with torch.no_grad():
        logits = clf_model(mask_tensor)  # [1, num_classes]
        probs = torch.softmax(logits, dim=1)
        pred_idx = int(probs.argmax(dim=1).item())
        pred_conf = float(probs[0, pred_idx].item())

    label_name = GESTURE_LABELS.get(pred_idx, str(pred_idx))
    text = f"{label_name} ({pred_conf:.2f})"

    # ---- Build a segmentation overlay for visualization ----
    # Colorize mask (green) and alpha-blend onto the resized frame
    out = frame_resized.copy()
    seg_color = np.zeros_like(out)
    seg_color[:, :, 1] = (mask_pp * 255).astype(out.dtype)  # green channel
    alpha = 0.4
    out = cv2.addWeighted(seg_color, alpha, out, 1 - alpha, 0)

    # Draw bbox + label on top
    cv2.rectangle(out, (x1_sq, y1_sq), (x2_sq, y2_sq), (0, 255, 0), 2)
    cv2.putText(
        out,
        text,
        (x1_sq + 5, max(20, y1_sq - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )

    return out


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    print("Loading models...")
    seg_model, clf_model = load_models(device)
    print("Models loaded.")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Could not open webcam.")
        return

    print("Press 'q' to quit.")

    prev_time = time.time()
    fps = 0.0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("WARNING: Failed to read frame from webcam.")
                break

            # Mirror to behave like a selfie view
            frame = cv2.flip(frame, 1)

            frame_start = time.time()

            processed = process_frame(frame, seg_model, clf_model, device)

            # Update FPS estimate
            dt = time.time() - frame_start
            if dt > 0:
                inst_fps = 1.0 / dt
                fps = 0.9 * fps + 0.1 * inst_fps if fps > 0 else inst_fps

            cv2.putText(
                processed,
                f"FPS: {fps:.1f}",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow("Hand Demo - Segmentation + Gesture", processed)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()