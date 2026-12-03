# Stereo Cam Viewer

Local web interface for viewing an external USB stereoscopic camera (`/dev/video*` via V4L2).

## Preview

![Stereo Cam Viewer](images/preview.jpg)

## Setup & Run

```bash
cd /home/zbq/Desktop/stereo-cam-viewer
uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python server.py --port 8765
```

Then open http://127.0.0.1:8765 in your browser.

## Features

- Auto-detects external USB stereoscopic cameras via V4L2/sysfs (e.g. Sunplus `1bcf:0b15`)
- Live MJPEG streaming with Side-by-Side (`L | R`), Left Eye, Right Eye, Anaglyph 3D (Red/Cyan), Parallax Overlay, and Alignment Diff (`|L - R|`) modes
- Resolution switcher (`3840x1520`, `3840x1080`, `2560x720`, `1280x480`, etc.), `Swap L/R`, `Flip H` / `Flip V`, epipolar alignment grid, `Pause`/`Resume`, and JPEG snapshot download
