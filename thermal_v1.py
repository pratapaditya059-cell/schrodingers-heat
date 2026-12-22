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

print("Schrodinger's Heat v1 - person hot, background cold, q quits")
fps = 0.0
last = time.time()

while True:
    ok, frame = cap.read()
    if not ok:
        print("failed to read a frame")
        break

    frame = cv2.flip(frame, 1)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)

    results = model.predict(frame, classes=[0], conf=0.5, verbose=False, imgsz=640, half=True)
    masks = results[0].masks

    person_mask = np.zeros(gray.shape, dtype=np.float32)
    if masks is not None:
        for mask in masks.data:
            m = mask.cpu().numpy()
            m = cv2.resize(m, (frame.shape[1], frame.shape[0]))
            person_mask = np.maximum(person_mask, m)

    person_mask = cv2.GaussianBlur(person_mask, (0, 0), sigmaX=3)

    bright = cv2.convertScaleAbs(frame, alpha=1.8, beta=30)
    ycrcb = cv2.cvtColor(bright, cv2.COLOR_BGR2YCrCb)
    skin = cv2.inRange(ycrcb, np.array([40, 134, 75]), np.array([255, 175, 145]))
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    skin = cv2.GaussianBlur(skin.astype(np.float32) / 255.0, (0, 0), sigmaX=4)
    skin = skin * person_mask

    background_heat = gray * 0.35
    detail = gray - cv2.GaussianBlur(gray, (0, 0), sigmaX=8)
    person_heat = 85 + gray * 0.35 + detail * 0.5 + skin * 85
    heat = background_heat * (1 - person_mask) + person_heat * person_mask
    heat = cv2.GaussianBlur(heat, (0, 0), sigmaX=1.2)
    heat = np.clip(heat, 0, 255).astype(np.uint8)

    thermal = cv2.applyColorMap(heat, cv2.COLORMAP_INFERNO)

    small_frame = cv2.resize(frame, (640, 360))
    small_thermal = cv2.resize(thermal, (640, 360))

    now = time.time()
    fps = 0.9 * fps + 0.1 * (1.0 / max(now - last, 1e-6))
    last = now
    cv2.putText(small_thermal, f"ironbow  {fps:.1f} fps", (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    view = cv2.hconcat([small_frame, small_thermal])
    cv2.imshow("Schrodinger's Heat v1", view)

    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
        break

cap.release()
cv2.destroyAllWindows()
print("done")