# Vehicle Detection, Tracking and Counting

A computer vision pipeline that detects vehicles in traffic video, tracks them across frames, and counts each vehicle once when it crosses a virtual line.

**Status: in progress.** The counting pipeline runs end to end. A formal evaluation against hand-annotated ground truth is still to be done.

## How it works
1. **Detection:** a pretrained YOLOv8 model (`yolov8n.pt`) finds cars, motorcycles, buses and trucks in each frame.
2. **Tracking:** ByteTrack (via Ultralytics) gives each vehicle a persistent ID across frames.
3. **Counting:** for each tracked vehicle, the script checks which side of the line its center is on. When the side changes, the vehicle is counted once (its ID is stored so it is not counted again) and the crossing direction is recorded.
4. **Logging:** each counted crossing is written to a CSV with its timestamp, track ID and direction.

## Files
| File | Purpose |
|---|---|
| `count_vehicles.py` | Main pipeline: detection, tracking, line-crossing count, CSV log, annotated output video |
| `traffic.py`, `traffic_sample.py` | Earlier experiments (traffic.py detects vehicles without counts, traffic_sample.py saves the first frame from the video) |
| `crossings.csv` | Sample output from one run (`time_sec, track_id, direction`) |

## Setup and run
```bash
pip install -r requirements.txt
```
1. Put a traffic video in the project folder and set `VIDEO_IN` at the top of `count_vehicles.py`.
2. Adjust `LINE_START` / `LINE_END` so the line crosses the road where vehicles are clearly visible.
3. Run `python count_vehicles.py`. The model weights download automatically on the first run.
4. Outputs: `output_counted.mp4` (video with boxes, IDs, line and counters) and `crossings.csv`.

Test videos are not included in this repo because of their size and licensing.

## Known limitations
- **Camera shake or movement** causes missed counts, because the tracker can assign a new ID to a vehicle and the crossing is lost.
- **Occlusion** (poles, large vehicles) can split a vehicle into two detections or change its ID.
- The counting line is fixed in pixel coordinates, so it assumes a mostly stable camera.

## Planned work
- Evaluate against hand-annotated ground truth (event-level precision and recall).
- Try BoT-SORT (camera-motion compensation) and a larger model, and compare results.
- Per-class and per-lane counts.

## Tech
Python, YOLOv8 (Ultralytics), ByteTrack, OpenCV