# YOLOv8 + Deep SORT Object Tracking

A Python project for detecting and tracking objects in video using **YOLOv8** for detection, **Deep SORT** for persistent object IDs, and **OpenCV** for video input, visualization, and output.

## Features

- Detects selected object classes in each video frame.
- Assigns and displays tracking IDs for confirmed tracks.
- Draws bounding boxes, class IDs, and a processing-FPS overlay.
- Opens a live preview and saves the annotated result to `output.mp4`.
- Supports configurable detection and tracking parameters.

## Project structure

```text
project/
├── main.py             # Video processing and visualization
├── tracker.py          # Deep SORT wrapper
├── requirements.txt    # Python dependencies
└── data/
    └── sample.mp4      # Input video (provide this file)
```

`output.mp4` is created in the project root when the program runs. The `data/sample.mp4` file is the configured input path; make sure the file exists before running.

## Requirements

- Python 3.9+ is a suggested environment (the project does not enforce a specific Python version).
- A video file accessible at the configured path.
- A graphical desktop session for the OpenCV preview window (`cv2.imshow`).

Dependencies listed in `requirements.txt`:

```text
ultralytics>=8.1.0
deep-sort-realtime>=1.3.2
opencv-python>=4.8.0.74
numpy>=1.24.0
```

## Installation

1. Clone or download the project and open a terminal in its root directory.
2. (Recommended) Create and activate a virtual environment:

   **Windows (PowerShell):**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   **macOS / Linux:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. Install dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

4. Create the `data` directory and put an input video named `sample.mp4` inside it, or edit `VIDEO_PATH` in `main.py` to point to your video.

The `yolov8n.pt` model weights may be downloaded automatically by Ultralytics on first use, so an internet connection may be required for the initial run.

## Run

```bash
python main.py
```

The script reads frames from `data/sample.mp4`, detects the configured classes, updates Deep SORT tracks, displays a preview, and writes the annotated video to `output.mp4`. Press **q** in the preview window to stop early. Processing also ends when the input video ends.

## Configuration

Edit the constants near the top of `main.py`:

| Setting | Default | Purpose |
| --- | --- | --- |
| `MODEL_NAME` | `"yolov8n.pt"` | Ultralytics YOLO model weights |
| `VIDEO_PATH` | `"data/sample.mp4"` | Input video file |
| `CONFIDENCE_THRESHOLD` | `0.4` | Minimum detection confidence |
| `TRACKED_CLASSES` | `[0, 2]` | COCO class IDs: person (`0`) and car (`2`) |

In `main.py`, the tracker is initialized with `ObjectTracker(max_age=30, n_init=3)`. The `ObjectTracker` class in `tracker.py` also exposes these constructor defaults:

| Parameter | Default | Meaning |
| --- | --- | --- |
| `max_age` | `30` | Maximum missed frames before a track is deleted |
| `n_init` | `3` | Number of consecutive detections required to confirm a track |
| `nms_max_overlap` | `1.0` | Non-maximum suppression overlap threshold |
| `max_cosine_distance` | `0.2` | Maximum appearance-feature distance for association |

Deep SORT uses the `mobilenet` embedder in this implementation.

## How it works

1. Open the video with OpenCV.
2. Run YOLOv8 inference on each frame.
3. Keep detections whose confidence passes the threshold and whose class is selected.
4. Convert bounding boxes from `(xmin, ymin, xmax, ymax)` to `(xmin, ymin, width, height)` for Deep SORT.
5. Update Deep SORT tracks and draw confirmed tracks with green boxes and labels such as `ID 1 (Class 0)`.
6. Overlay processing FPS, show a preview, and save the results.

## Output

- **Preview:** OpenCV window titled `YOLOv8 + Deep SORT Real-time Tracker`.
- **Saved video:** `output.mp4` in the project root, encoded with `mp4v` at the input video's dimensions and reported FPS (falling back to 30 FPS if unavailable).
- **Annotations:** green bounding boxes, track IDs, class numbers, and a red FPS text overlay.

## Troubleshooting

- **Could not open video source:** Check that `data/sample.mp4` exists and `VIDEO_PATH` is correct.
- **Preview window does not appear:** Run in an environment that supports desktop windows; headless servers cannot normally use `cv2.imshow` without changes.
- **Model load fails:** Confirm that dependencies are installed and the weights are available; first-time download may need internet access.
- **Slow performance:** Try shorter or lower-resolution video, or use a machine with suitable acceleration.

## Notes

This is a video-file processing example, not a webcam pipeline by default. To use a different source, update `VIDEO_PATH` and check that the OpenCV capture and output handling are appropriate for that source.
