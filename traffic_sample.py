import cv2

cap = cv2.VideoCapture("traffic3    .mp4")
print("FPS:", cap.get(cv2.CAP_PROP_FPS))
ok, frame = cap.read()          # ok=False means no more frames
print("Frame shape:", frame.shape)
cv2.imwrite("first_frame.jpg", frame)