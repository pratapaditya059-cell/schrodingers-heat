import cv2

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if not cap.isOpened():
    print("camera did not open")
    raise SystemExit

print("camera opened")
print("resolution:", int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "x", int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
print("fps:", cap.get(cv2.CAP_PROP_FPS))
print("press q in the window to quit")

while True:
    ok, frame = cap.read()
    if not ok:
        print("failed to read a frame")
        break

    frame = cv2.flip(frame, 1)
    cv2.imshow("Schrodinger's Heat - camera test", frame)

    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
        break

cap.release()
cv2.destroyAllWindows()
print("done")