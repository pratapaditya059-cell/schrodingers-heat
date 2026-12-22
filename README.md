# Schrödinger's Heat

Real-time synthetic thermal-style video from an ordinary RGB webcam.
The cat is both hot and cold until observed.

An RGB camera cannot measure temperature, so this does not either.
It predicts what a thermal camera *would probably show*: people read
hot, exposed skin reads hotter than clothing, and the background
stays cold. Built for fun and learning, not thermography.

## How it works (v1)

1. YOLO11n-seg finds and masks the person in each frame.
2. YCrCb skin detection (on a digitally brightened copy, for dim
   rooms) finds exposed skin inside the person mask.
3. A single-channel heat map is built: background scaled cold,
   clothing mid, skin boosted hot, local detail preserved.
4. The heat map is coloured with an ironbow palette (OpenCV
   `COLORMAP_INFERNO`) and shown side by side with the webcam feed.

## Run it

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python thermal_v1.py