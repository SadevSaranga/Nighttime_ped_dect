# SATEF: Virtual pedestrian bounding boxes during headlight glare

## What this version demonstrates

A pedestrian is first observed by an image detector. If the next video frames do not provide a matching observation, the system continues drawing an **amber dashed VIRTUAL box** near the extrapolated position. The position is updated from the last measured centre displacement (constant-velocity model). A **reliability percentage** appears above **every** box, including currently observed green boxes.

- **Green / OBSERVED**: a detection was produced in the current detector update.
- **Amber / VIRTUAL**: a historical detection extrapolated forward; this is **not** a confirmed sighting or a new YOLO detection.
- Virtual boxes are displayed for at most `--virtual-seconds` (default 4.2 s), even when their confidence is low; they then expire. The score decreases as time since observation and motion uncertainty increase.
- The confidence shown for an OBSERVED box is a detector confidence. The percentage shown for VIRTUAL is a **heuristic reliability score**; it has **not** been statistically calibrated, so do not call it probability or accuracy.
- **The preview MP4 in this folder was processed with the OpenCV HOG detector, not YOLO**, since YOLO weights were not available in this local environment. Use the Colab notebook to run the same algorithm with pretrained YOLO on Google hardware. The HOG preview has false positives in the glare and some vehicles; it is a demonstration of the box-persistence logic, not validated pedestrian detection.

## Run on Google Colab with YOLO

Upload `SATEF_YOLO_Virtual_Boxes_Colab.ipynb` to https://colab.research.google.com and run each cell. You will be asked to upload an MP4; the result downloads automatically.

## Run locally

Install: `pip install opencv-python numpy` for HOG, or `pip install ultralytics opencv-python numpy` for YOLO.

```
python satef_virtual_boxes.py --source input.mp4 --output demo.mp4 --detector yolo
python satef_virtual_boxes.py --source input.mp4 --output demo.mp4 --detector hog --detect-every 4
python satef_virtual_boxes.py --source 0 --detector yolo --display
```

A source can also be an OpenCV-supported RTSP URL. The system accepts these input types, **but accuracy and real-time frame rate are not guaranteed**. GPU inference and calibration are required for safety-related application.

## Reliability formula used in this demonstration

`R = C0 * exp(-k * t * (1 + 0.6 * min(1, |v| / 75))) * (1 - 0.2 * g)`

`C0`: detector confidence at last real observation; `t`: seconds since last observation; `v`: estimated image-plane velocity in pixels/s; `g`: fraction of pixels flagged as bright within the extrapolated box; `k`: decay parameter (`0.34` by default).

This hand-designed formula must be validated against annotated data. It is not based on a trained reliability model.

## How to demonstrate

Pause the video during the strong headlight bloom. On the left, the detection-only baseline may lose boxes. On the right, amber dashed boxes persist and have percentages displayed. Advance the video until the glare clears: the reliability value declines over time; a new observed detection updates it.

**Important:** Camera movement and bad initial detections can misplace boxes. To improve: camera-motion compensation, actual track IDs (ByteTrack/DeepSORT), Kalman filter covariance, occlusion-aware matching, learned reliability calibration, and annotated experiments with real footage.
