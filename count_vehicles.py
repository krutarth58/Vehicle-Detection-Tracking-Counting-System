"""
Phase 3 scaffold: count vehicles crossing a virtual line.
Your job: fill in the TODO block inside the loop. Until then the count stays 0.
"""
import csv

import cv2
from ultralytics import YOLO

VIDEO_IN = "traffic4.mp4"
VIDEO_OUT = "output_counted1.mp4"
VEHICLE_CLASSES = [2, 3, 5, 7]  # car, motorcycle, bus, truck

model = YOLO("yolov8n.pt")
cap = cv2.VideoCapture(VIDEO_IN)
if not cap.isOpened():
    raise SystemExit(f"Could not open {VIDEO_IN}")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
writer = cv2.VideoWriter(VIDEO_OUT, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

# The counting line, as fractions of the frame so it works for any resolution.
# This is a horizontal line 60% of the way down. Adjust after looking at your
# first_frame.jpg: it should cut across the road where vehicles are clearly visible.
LINE_START = (0, int(0.4 * height))
LINE_END = (width, int(0.4 * height))


def side_of_line(point, a, b):
    """Positive on one side of the line a->b, negative on the other, 0 on it."""
    return (b[0] - a[0]) * (point[1] - a[1]) - (b[1] - a[1]) * (point[0] - a[0])


# State that persists across frames
last_side = {}        # track_id -> sign of side_of_line on the previous frame
counted_ids = set()   # track IDs already counted, so nobody is counted twice
count_down = 0        # vehicles moving down the image
count_up = 0          # vehicles moving up the image

log_file = open("crossings.csv", "w", newline="")        
log = csv.writer(log_file)
log.writerow(["time_sec", "track_id", "direction"])
frame_no = 0
# log.writerow([round(frame_no / fps, 2), int(track_id), "down"])

while True:
    ok, frame = cap.read()
    if not ok:
        break

    results = model.track(frame, persist=True, tracker="bytetrack.yaml",
                          classes=VEHICLE_CLASSES, conf=0.3, verbose=False)
    boxes = results[0].boxes

    if boxes.id is not None:
        xyxy = boxes.xyxy.cpu().numpy().astype(int)
        ids = boxes.id.cpu().numpy().astype(int)
        clss = boxes.cls.cpu().numpy().astype(int)

        for (x1, y1, x2, y2), track_id, cls in zip(xyxy, ids, clss):
            center = ((x1 + x2) // 2, (y1 + y2) // 2)

            # ---------------- TODO: your code here ----------------
            side = side_of_line(center, LINE_START, LINE_END)
            prev_side = last_side.get(track_id)
            if prev_side is not None and prev_side * side < 0 and track_id not in counted_ids:
                counted_ids.add(track_id)
                if side < 0:
                    count_up += 1
                    print(f"Vehicle {track_id} crossed down at time {round(frame_no / fps, 2)} sec")
                    log.writerow([round(frame_no / fps, 2), int(track_id), "up"])
                else:
                    count_down += 1
                    print(f"Vehicle {track_id} crossed up at time {round(frame_no / fps, 2)} sec")
                    log.writerow([round(frame_no / fps, 2), int(track_id), "up"])
            last_side[track_id] = side
            # 3. If there is a previous side AND the sign flipped
            #    (hint: prev * side < 0) AND track_id not in counted_ids:
            #       add it to counted_ids and increase count_down or count_up
            #       depending on which direction it moved.
            # 4. Save the current side into last_side[track_id].
            # -------------------------------------------------------
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.circle(frame, center, 4, (0, 0, 255), -1)
            cv2.putText(frame, f"{model.names[cls]} #{track_id}", (x1, max(y1 - 6, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # Draw the line and the counters
    cv2.line(frame, LINE_START, LINE_END, (0, 0, 255), 2)
    cv2.putText(frame, f"Down: {count_down}  Up: {count_up}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 3)
    writer.write(frame)
    frame_no += 1
log_file.close()
cap.release()
writer.release()
print(f"Done. Down: {count_down}, Up: {count_up}. Saved {VIDEO_OUT}")