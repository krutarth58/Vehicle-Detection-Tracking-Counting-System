"""
Phase 1 + 2 starter: detect and track vehicles in a video.

Setup:
    pip install ultralytics opencv-python
Put a short traffic clip next to this file as "traffic.mp4", then run:
    python detect_and_track.py
The first run downloads the small pretrained model (yolov8n.pt) automatically.
"""
import cv2
from ultralytics import YOLO
import csv

VIDEO_IN = "traffic.mp4"
VIDEO_OUT = "output.mp4"

# COCO class IDs for vehicles: 2=car, 3=motorcycle, 5=bus, 7=truck
VEHICLE_CLASSES = [2, 3, 5, 7]

# "n" = nano, the smallest and fastest model. Later, try yolov8s.pt or yolov8m.pt
# and compare accuracy vs speed.
model = YOLO("yolov8n.pt")

# --- Open the input video and read its properties -------------------------
cap = cv2.VideoCapture(VIDEO_IN)
if not cap.isOpened():
    raise SystemExit(f"Could not open {VIDEO_IN}. Is it in the same folder?")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

# --- Prepare the output video writer --------------------------------------
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
writer = cv2.VideoWriter(VIDEO_OUT, fourcc, fps, (width, height))



# --- Process the video frame by frame --------------------------------------
frame_no = 0
while True:
    ok, frame = cap.read()
    if not ok:          # no more frames
        break

    # Detection + tracking in one call.
    # persist=True tells the tracker to remember objects from previous frames,
    # which is what keeps each vehicle's ID stable over time.
    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        classes=VEHICLE_CLASSES,
        conf=0.3,        # ignore detections below 30% confidence; experiment with this
        verbose=False,
    )
    boxes = results[0].boxes

    # boxes.id is None when the tracker has no confirmed tracks yet
    if boxes.id is not None:
        xyxy = boxes.xyxy.cpu().numpy().astype(int)   # [x1, y1, x2, y2] per box
        ids = boxes.id.cpu().numpy().astype(int)       # track ID per box
        classes = boxes.cls.cpu().numpy().astype(int)  # class ID per box
        log_file = open("crossings.csv", "w", newline="")


        for (x1, y1, x2, y2), track_id, cls in zip(xyxy, ids, classes):
            label = f"{model.names[cls]} #{track_id}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.putText(frame, label, (x1, max(y1 - 6, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    writer.write(frame)

    frame_no += 1
    if frame_no % 30 == 0:
        print(f"Processed {frame_no}/{total} frames")

cap.release()
writer.release()
print(f"Done. Saved {VIDEO_OUT}")