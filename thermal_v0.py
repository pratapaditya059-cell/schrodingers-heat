import cv2

PALETTES = {
    ord("1"): ("ironbow", cv2.COLORMAP_INFERNO),
    ord("2"): ("rainbow", cv2.COLORMAP_TURBO),
    ord("3"): ("hot metal", cv2.COLORMAP_HOT),
    ord("4"): ("white hot", None),
    ord("5"): ("black hot", "invert"),
}

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if not cap.isOpened():
    print("camera did not open")
    raise SystemExit

palette_name, palette = PALETTES[ord("1")]
print("Schrodinger's Heat v0 - keys 1-5 switch palette, q quits")

while True:
    ok, frame = cap.read()
    if not ok:
        print("failed to read a frame")
        break

    frame = cv2.flip(frame, 1)

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    heat = cv2.GaussianBlur(gray, (0, 0), sigmaX=2)

    if palette is None:
        thermal = cv2.cvtColor(heat, cv2.COLOR_GRAY2BGR)
    elif palette == "invert":
        thermal = cv2.cvtColor(255 - heat, cv2.COLOR_GRAY2BGR)
    else:
        thermal = cv2.applyColorMap(heat, palette)

    small_frame = cv2.resize(frame, (640, 360))
    small_thermal = cv2.resize(thermal, (640, 360))
    cv2.putText(small_thermal, palette_name, (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    view = cv2.hconcat([small_frame, small_thermal])

    cv2.imshow("Schrodinger's Heat v0", view)

    key = cv2.waitKey(1) & 0xFF
    if key in (ord("q"), 27):
        break
    if key in PALETTES:
        palette_name, palette = PALETTES[key]
        print("palette:", palette_name)

cap.release()
cv2.destroyAllWindows()
print("done")