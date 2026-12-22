import time

import cv2
import numpy as np

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if not cap.isOpened():
    print("camera did not open")
    raise SystemExit

print("put your FACE in the green box, wait for a print,")
print("then move so your SHIRT fills the box, wait for another print")
print("press q to quit")
last_print = 0.0

while True:
    ok, frame = cap.read()
    if not ok:
        break

    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]
    cx, cy, half = w // 2, h // 2, 60
    box = frame[cy - half:cy + half, cx - half:cx + half]

    if time.time() - last_print > 2.0:
        last_print = time.time()
        bright = cv2.convertScaleAbs(box, alpha=1.8, beta=30)
        ycrcb = cv2.cvtColor(bright, cv2.COLOR_BGR2YCrCb)
        mean = ycrcb.reshape(-1, 3).mean(axis=0)
        gray = cv2.cvtColor(box, cv2.COLOR_BGR2GRAY).mean()
        print(f"gray={gray:.0f}  brightened YCrCb: Y={mean[0]:.0f} Cr={mean[1]:.0f} Cb={mean[2]:.0f}")

    cv2.rectangle(frame, (cx - half, cy - half), (cx + half, cy + half), (0, 255, 0), 2)
    cv2.imshow("probe - face then shirt in the box", frame)

    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
        break

cap.release()
cv2.destroyAllWindows()
print("done")