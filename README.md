## Hand Gesture Detection Lite

Minimal real-time hand gesture demo built with Python, OpenCV, and PyTorch.

- **Input**: laptop webcam (BGR frames).
- **Segmentation**: RGBD segmenter (`Models/segmentation.py`) that takes RGB (depth is muted to zeros), using `Weights/best_rgb_seg.pt`.
- **Classification**: mask-only ROI classifier (`Models/classifier.py`) using `Weights/best_m_clf.pt`.
- **Output**: live window with mirrored view, green hand mask overlay, bounding box, gesture label, and FPS.
- **Model size**: ~6.7M params (segmenter) + ~1.6M params (classifier), ≈ 8.3M total.

### Project layout

- `hand_gesture_detector_lite.py` – main entry point (run this file).
- `Models/segmentation.py` – `HandAnalysisSegmenterModel` for hand masks.
- `Models/classifier.py` – `GestureClassificationMasksOnlyROICropModel` for 10 gestures.
- `Weights/best_rgb_seg.pt` – best segmentation checkpoint.
- `Weights/best_m_clf.pt` – best mask-only classifier checkpoint.

### Setup

```bash
pip install -r requirements.txt
python hand_gesture_detector_lite.py
```

Press `q` to quit the demo window.

