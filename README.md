# SATEF: Virtual pedestrian bounding boxes during headlight glare

## Run in Google Colab

1. Open [Google Colab](https://colab.research.google.com/) and choose **File → Upload notebook**. Select **[SATEF_Studio.ipynb](SATEF_Studio.ipynb)**. This single file includes the application. The older launcher and ZIP are unnecessary.
2. Select **Runtime → Change runtime type → T4 GPU** if available. Choose **Runtime → Run all** and wait for the player below the last cell.
3. Drop in the original video or click **Choose video**. Choose **Tracking** for a single annotated view or **Side by side** for observed tracks on the left and all tracks on the right. Select **Analyse video**.
4. Play the result in the same panel. Save the **MP4** and **CSV** before starting another analysis or disconnecting. The next upload replaces the previous job in the runtime.

**Fast** uses YOLO11n at 640. **Detail** uses YOLO11s at 960. Both use the detection notebook's Kalman tracker with two confirmations, up to four seconds of prediction during glare and one second otherwise. Each frame is processed. Green percentages show detector confidence. Amber dashed boxes carry an uncalibrated retention score. The two frame counts can overlap when different people have different tracking states.

The player uses Colab's runtime iframe. Keep the notebook connected. If a source codec cannot be previewed, you can still try analysis. The result uses H.264 at the source's nominal frame rate with AAC audio when present. CSV coordinates refer to one original frame. A side-by-side video has twice the original width.

### Accuracy, precision, recall and F1

**Video summary** appears after every analysis. It shows mean detector confidence across observed boxes, mean virtual score across predicted boxes, the percentage of frames with any track, and the total number of boxes across all frames. These figures describe tracker output, not detection accuracy.

**Estimated scores** appear automatically without labels. SATEF compares observed and virtual boxes against a second detector on up to 48 original frames sampled with a fixed seed. Torchvision SSDLite320 MobileNet V3 Large is the default reference. If it fails, the notebook tries YOLOv8n. Both use a 0.50 confidence threshold for people. The first run needs internet access for model weights. If neither detector is available, the video and manual evaluation remain accessible.

These four numbers measure model agreement. Both detectors can miss the same pedestrian, especially in glare. Matching empty frames increase frame accuracy. Do not report automatic estimates as validated research accuracy.

**Scores on reviewed frames** replace estimates when you supply labels. Choose **Add labels CSV** before analysis for automatic scoring, or **Load labels CSV** afterwards. Choose **Review frames** after analysis to open the original frame at the playback position. Drag a box around every pedestrian, then select **Save frame**. Use **No pedestrians** for verified empty frames. Skip uncertain frames and use **Exclude frame** to remove a saved frame. Scores update after each save. Download your annotations with **Save labels** before running another analysis.

Use a UTF-8 CSV up to 3 MB, one row per person, with zero-based frame numbers and top-left and bottom-right corners in original video pixels. An empty frame has four blank coordinates. For example,

```csv
frame,x1,y1,x2,y2
0,32,50,83,180
0,144,40,198,186
1,,,,
```

Reviewed scores use only labelled frames. Automatic scores use the reference detector in place of labels on sampled frames. Both observed and virtual boxes are evaluated once, even in side-by-side mode. Each prediction can match one ground-truth box at an intersection over union of at least 0.50. A match is a true positive (TP), an unmatched prediction is a false positive (FP), and a missed pedestrian is a false negative (FN).

- **Frame accuracy** is the share of reviewed frames with zero false positives and zero false negatives, including correctly empty frames.
- **Precision** is TP / (TP + FP).
- **Recall** is TP / (TP + FN).
- **F1** is 2 TP / (2 TP + FP + FN).

The last three scores pool boxes across reviewed frames. The UI displays undefined ratios as 0% with a note. Ground truth must come from independent observations. The tracking CSV and reliability percentages cannot establish correctness. For research, select representative frames in advance and label them independently of the predictions.

The Colab runtime retains the source video for frame review until you start the next job in that player or delete the runtime.

For an offline smoke test, run `python test_studio.py` with NumPy, SciPy, OpenCV, Flask and FFmpeg available. The test uses simulated detections and checks tracking, scoring and file handling independently of YOLO.

## Original command-line demo

A pedestrian is first observed by an image detector. If the next video frames do not provide a matching observation, the system continues drawing an **amber dashed VIRTUAL box** near the extrapolated position. The position is updated from the last measured centre displacement (constant-velocity model). A **reliability percentage** appears above **every** box, including currently observed green boxes.

- **Green / OBSERVED**: a detection was produced in the current detector update.
- **Amber / VIRTUAL**: a historical detection extrapolated forward; this is **not** a confirmed sighting or a new YOLO detection.
- Virtual boxes are displayed for at most `--virtual-seconds` (default 4.2 s), even when their confidence is low; they then expire. The score decreases as time since observation and motion uncertainty increase.
- The confidence shown for an OBSERVED box is a detector confidence. The percentage shown for VIRTUAL is a **heuristic reliability score**; it has **not** been statistically calibrated, so do not call it probability or accuracy.
- The included preview frames illustrate the original HOG demonstration. They can include false positives in glare and on vehicles.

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
