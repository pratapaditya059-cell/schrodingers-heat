import time

import cv2
import numpy as np
from ultralytics import YOLO

model = YOLO("yolo11n-seg.pt")

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if not cap.isOpened():
    print("camera did not open")
    raise SystemExit

print("segmentation test - green overlay should cover you, q quits")
fps = 0.0
last = time.time()

while True:
    ok, frame = cap.read()
    if not ok:
        print("failed to read a frame")
        break

    frame = cv2.flip(frame, 1)

    results = model.predict(frame, classes=[0], conf=0.5, verbose=False)
    masks = results[0].masks

    if masks is not None:
        for mask in masks.data:
            m = mask.cpu().numpy()
            m = cv2.resize(m, (frame.shape[1], frame.shape[0]))
            person = m > 0.5
            frame[person] = (0.5 * frame[person] + 0.5 * np.array([0, 255, 0])).astype(np.uint8)

    now = time.time()
    fps = 0.9 * fps + 0.1 * (1.0 / max(now - last, 1e-6))
    last = now
    cv2.putText(frame, f"{fps:.1f} fps", (12, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

    cv2.imshow("Schrodinger's Heat - person mask test", frame)

    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
        break

cap.release()
cv2.destroyAllWindows()
print("done")