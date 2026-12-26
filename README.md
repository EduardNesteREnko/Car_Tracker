# CarTracker

CarTracker follows cars, motorcycles, buses and trucks in a recorded video. It uses **YOLO11n** to detect vehicles, **ByteTrack** to match them across frames and **OpenCV** to display their paths and count crossings.

The **Vehicles** counter increases the first time the center of a tracked vehicle crosses the yellow line in either direction. A car that stops on the line and reverses still counts only once as long as it keeps the same ID.

## Quick start

Use a desktop environment with Python and a display for the OpenCV window. Run the commands from the project root, where `main.py` lives.

### 1. Install the dependencies

On Windows, open PowerShell and run these commands. Skip the first command if you already have a virtual environment.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install ultralytics opencv-python numpy lap
```

On macOS or Linux, create the environment with `python3 -m venv .venv`, activate it with `source .venv/bin/activate`, then run the same pip command.

### 2. Add a video

Save a traffic recording as `videos/traffic.mp4`. A fixed camera with vehicles moving toward or away from it works well. Choose a clip where vehicles pass through the lower part of the frame.

| Path | Purpose |
| --- | --- |
| `main.py` | Runs detection, tracking, counting and visualization |
| `videos/traffic.mp4` | Input video supplied by the user |
| `yolo11n.pt` | Pretrained model weights. Ultralytics downloads them on first use if missing |
| `.venv/` | Local Python environment |

### 3. Run the tracker

```bash
python main.py
```

The terminal prints the video's original frame rate, dimensions and frame count. The **Car Tracking** window displays the annotated video at 1280 × 720. Press **q** with the window focused or close it to stop playback. The program also stops at the end of the video.

## Reading the display

| Overlay | Meaning |
| --- | --- |
| Colored box and label | Vehicle class and track ID. Each ID keeps its assigned color during the run. |
| Dot and trail | The bounding box center and its last 60 recorded positions. |
| Arrow | Recent direction of motion in the image. All arrows have the same length, regardless of speed. |
| Yellow line | The horizontal boundary used to count crossings. |
| Vehicles | Total number of distinct track IDs that have crossed the line since startup. |

An arrow appears after the track has at least 20 recorded positions. The script compares the latest position with the one nine observations earlier and draws a 50-pixel arrow when the displacement exceeds 5 pixels. This helps suppress small movements caused by detection jitter.

## Adjusting the counter for a new camera

Edit `line_y` in `main.py`. The value is measured from the top of the **resized** frame, so increasing it moves the line down.

```python
line_y = 550
```

For example, change the value to `620` to move the line 70 pixels lower. Watch the colored dots when choosing a position. The counter needs to see a dot move across the line, even if the front of the vehicle has already passed it.

### Other settings in main.py

| Setting | Default | Purpose |
| --- | --- | --- |
| `classes` | `[2, 3, 5, 7]` | COCO classes for car, motorcycle, bus and truck |
| `conf` | `0.4` | Minimum detection confidence |
| `persist` | `True` | Preserves tracking state between consecutive frames |
| `deque(maxlen=60)` | 60 positions | Controls trail length |
| `arrow_length` | 50 pixels | Controls arrow size |

## Troubleshooting

- **Video not found** — Check that the working directory contains `main.py` and that OpenCV can open `videos/traffic.mp4`.
- **The count stays at zero** — Check whether the center dots cross the line. A vehicle first detected beyond the line has no recorded crossing.
- **A vehicle gets counted twice** — After an obstruction, ByteTrack may assign a new ID to the same vehicle. The counter treats each ID independently.

Playback speed depends on hardware and processing time. The FPS printed at startup describes the source video. The script displays results in the window and does not save an annotated video or export statistics.
