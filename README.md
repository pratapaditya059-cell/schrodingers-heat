# Schrödinger's Heat

**Real-time synthetic thermal-style video from an ordinary RGB webcam.**

> The cat is both hot and cold until observed.

What is this?

Schrödinger's Heat turns a normal webcam feed into something that looks
like it came from a thermal (infrared) camera: people glow hot, exposed
skin glows hotter than clothing, and the room behind you stays cold
purple-black. It runs in real time and shows the original feed and the
thermal view side by side.

The honest disclaimer

An RGB camera cannot measure temperature, and neither can this.

A webcam sees visible light. It has no idea whether the box in front of
it contains ice or boiling water if both boxes look the same. Real
thermal cameras measure long-wave infrared radiation; this project
simulates the look by predicting what a thermal camera would
probably show, using person segmentation and skin detection as
stand-ins for "things that are usually warm".

Built for fun and learning — not for thermography, medicine, or finding
ghosts.

How it works
webcam frame
    │
    ├─► YOLO11n-seg ──────────────► person mask
    │
    ├─► brighten ─► YCrCb skin ───► skin mask (inside person only)
    │      detection
    │
    └─► grayscale ─► detail term
                          │
                          ▼
              single-channel heat map
              background: gray × 0.35        (cold)
              clothing:   85 + gray × 0.35   (mid)
              skin:       clothing + 85      (hot)
                          │
                          ▼
              ironbow palette (COLORMAP_INFERNO)
                          │
                          ▼
              side-by-side display + fps counter

The key design choice: the model predicts one channel — a heat map —
and colour is applied afterwards as a lookup table. That means palettes
(ironbow, rainbow, white hot, black hot, predator) are free to switch
at runtime, and it is also the exact output format a future trained
model will predict.

Why skin detection needs tuning

Textbook YCrCb skin ranges assume a decent camera in decent light.
This project was tuned on a poor-quality webcam in a dim room, where
the textbook range silently rejected the face entirely. probe.py
measures your actual face vs clothing colour values so the range can be
set from data instead of folklore. On the development setup:

Region	Cr	Cb
Face	138–141	136–137
Black tee	127–128	134–140

Cb barely separates them; Cr does (face ≥ 138, shirt ≤ 128). The
skin range in thermal_v1.py is built around that gap. If your face
does not read hot, run probe.py and adjust — your camera will have
its own numbers.

Skin detection also runs on a digitally brightened copy of the frame
(alpha=1.8, beta=30), because in a dim room the raw values are too
dark for any fixed range to catch.

Features
- Real-time person segmentation with YOLO11n-seg (GPU accelerated)
- Skin-vs-clothing heat separation, tuned for dim rooms
- Ironbow thermal palette with side-by-side original/thermal view
- Live fps counter
- Five switchable palettes in the v0 prototype (keys 1–5):
ironbow, rainbow, hot metal, white hot, black hot
- No dataset, no training, no API keys — runs fully offline
Requirements
- Python 3.10+ (developed on 3.14)
- A webcam
- NVIDIA GPU recommended (developed on an RTX 4050 Laptop, 6 GB VRAM);
CPU works but slower
- Windows for now — the capture code uses cv2.CAP_DSHOW. On
Linux/macOS, remove that flag in the VideoCapture calls.
Install and run
powershell
git clone https://github.com/pratapaditya059-cell/schrodingers-heat.git
cd schrodingers-heat
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python thermal_v1.py


For CUDA-accelerated PyTorch, install it from the official index
before the requirements file:

powershell
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt


First run downloads the YOLO11n-seg weights (~6 MB) automatically.
Press q or Esc to quit.

Project files
File	What it does
thermal_v1.py	The main app: YOLO mask + skin boost + ironbow
thermal_v0.py	Brightness-only prototype, 5 palettes on keys 1–5
seg_test.py	YOLO person-mask test with fps readout
cam_test.py	Webcam sanity check (resolution, mirroring, quit key)
probe.py	Measures face vs clothing YCrCb values for skin tuning
Performance notes

On the development laptop (i5-13450HX, RTX 4050 Laptop) the app runs at
about 15–16 fps at 1280×720 in a dim room. Most of that cap is the
webcam itself: in low light it lengthens each frame's exposure, so it
only delivers ~15 frames per second no matter how fast the processing
is. In brighter light the same pipeline runs faster.

Troubleshooting
- Face does not glow / shirt glows instead — your camera's colour
values differ from the development setup. Run probe.py, put your
face in the box, then your shirt, and set the inRange bounds in
thermal_v1.py between the two Cr values.
- Everything looks flat yellow — the person heat range is
saturating. Lower the base value in the person_heat formula.
- Background looks hot — that is the v0 brightness prototype doing
exactly what it says on the tin. Use thermal_v1.py.
- Low fps — add light before optimising code; see Performance
notes. imgsz=416 in the model.predict call also helps.
- Activate.ps1 is blocked — run
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned once, or use
Command Prompt with .venv\Scripts\activate.bat.
Roadmap
 - Thermal HUD: crosshair, temperature scale bar, mode label
 - Predator palette (custom lookup table)
 - Snapshot key and demo recording
 - v2 — deep learning: train a U-Net to predict the heat map
directly from RGB, using paired RGB-thermal datasets
(LLVIP / FLIR ADAS / KAIST), then compare it against v1 on the
same recorded webcam footage
 - Animal heat simulation
The interesting problem in v2

Public RGB-thermal datasets are mostly outdoor driving and street
surveillance footage: distant people, night scenes, car-mounted
cameras. This app's input is a close-up face indoors in dim light. A
model can ace its validation set and still look wrong on a webcam —
that domain mismatch is the real experiment, and v1 exists so v2 has
an honest baseline to beat.

Tech stack

Python · OpenCV · NumPy · Ultralytics YOLO11 · PyTorch (CUDA)

License

No license yet — all rights reserved by default. Ask before reusing.


then commit and push it:

```powershell
git add README.md
git commit -m "docs: big README"
git push
```

paste the push output and i'll verify it live on the repo page.