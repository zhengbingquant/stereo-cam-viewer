#!/usr/bin/env python3
"""Local HTTP server for viewing an external USB stereoscopic camera."""

from __future__ import annotations

import argparse
import fcntl
import json
import mimetypes
import os
import re
import struct
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"

VIDIOC_QUERYCAP = 0x80685600
VIDIOC_ENUM_FMT = 0xC0405602
VIDIOC_ENUM_FRAMESIZES = 0xC02C564A
V4L2_BUF_TYPE_VIDEO_CAPTURE = 1
V4L2_CAP_VIDEO_CAPTURE = 0x00000001
MJPG_FOURCC = int.from_bytes(b"MJPG", "little")


def _read_sysfs_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""


def _find_usb_ids(device_path: Path) -> tuple[str, str, str]:
    """Walk sysfs parent chain from a video device to find USB vendor/product/product name."""
    try:
        cur = device_path.resolve()
    except OSError:
        return "", "", ""
    for parent in [cur, *cur.parents]:
        id_vendor = parent / "idVendor"
        id_product = parent / "idProduct"
        if id_vendor.exists() and id_product.exists():
            vid = _read_sysfs_text(id_vendor)
            pid = _read_sysfs_text(id_product)
            prod = _read_sysfs_text(parent / "product")
            return vid, pid, prod
        if parent.name == "devices":
            break
    return "", "", ""


def _query_v4l2_device(dev_node: str) -> dict[str, Any] | None:
    """Query V4L2 capabilities and MJPG discrete resolutions for a /dev/video* node."""
    try:
        fd = os.open(dev_node, os.O_RDWR)
    except OSError:
        return None

    try:
        cap_buf = bytearray(104)
        fcntl.ioctl(fd, VIDIOC_QUERYCAP, cap_buf)
        driver, card, bus_info, _ver, _caps, dev_caps = struct.unpack(
            "16s32s32sIII12x", cap_buf
        )
        if not (dev_caps & V4L2_CAP_VIDEO_CAPTURE):
            return None

        resolutions_mjpg: list[tuple[int, int]] = []
        resolutions_any: list[tuple[int, int]] = []

        for fmt_idx in range(24):
            fmt_buf = bytearray(64)
            struct.pack_into("II", fmt_buf, 0, fmt_idx, V4L2_BUF_TYPE_VIDEO_CAPTURE)
            try:
                fcntl.ioctl(fd, VIDIOC_ENUM_FMT, fmt_buf)
            except OSError:
                break
            _, _, _, _, pixfmt = struct.unpack_from("III32sI", fmt_buf, 0)
            for size_idx in range(40):
                fs_buf = bytearray(44)
                struct.pack_into("II", fs_buf, 0, size_idx, pixfmt)
                try:
                    fcntl.ioctl(fd, VIDIOC_ENUM_FRAMESIZES, fs_buf)
                except OSError:
                    break
                _, _, ftype, w, h = struct.unpack_from("IIIII", fs_buf, 0)
                if ftype == 1 and w > 0 and h > 0:
                    pair = (w, h)
                    if pixfmt == MJPG_FOURCC and pair not in resolutions_mjpg:
                        resolutions_mjpg.append(pair)
                    if pair not in resolutions_any:
                        resolutions_any.append(pair)

        resolutions = resolutions_mjpg or resolutions_any
        # Stereo side-by-side modes usually have aspect ratio >= 2.0 (e.g., 2560x720, 3840x1080, 1280x480)
        has_stereo_aspect = any((w / h) >= 2.0 for w, h in resolutions if h > 0)

        sys_name = Path(dev_node).name
        vid, pid, usb_product = _find_usb_ids(Path("/sys/class/video4linux") / sys_name / "device")
        card_str = card.split(b"\x00", 1)[0].decode("utf-8", "replace").strip()
        driver_str = driver.split(b"\x00", 1)[0].decode("utf-8", "replace").strip()
        bus_str = bus_info.split(b"\x00", 1)[0].decode("utf-8", "replace").strip()

        # Heuristic score to prefer external stereo USB cameras over built-in laptop webcams
        score = 0
        if has_stereo_aspect:
            score += 100
        if "integrated" not in card_str.lower() and "true vision" not in card_str.lower() and "facetime" not in card_str.lower():
            score += 20
        if vid == "1bcf":  # Sunplus Innovation Technology (common stereo UVC module)
            score += 30

        resolutions_sorted = sorted(
            resolutions,
            key=lambda r: (0 if (r[0] / r[1]) >= 2.0 else 1, -(r[0] * r[1])),
        )

        return {
            "device": dev_node,
            "index": int(re.search(r"\d+$", dev_node).group(0)),
            "card": card_str,
            "driver": driver_str,
            "bus_info": bus_str,
            "usb_id": f"{vid}:{pid}" if vid and pid else "",
            "usb_product": usb_product,
            "has_stereo_aspect": has_stereo_aspect,
            "resolutions": [f"{w}x{h}" for w, h in resolutions_sorted],
            "score": score,
        }
    except OSError:
        return None
    finally:
        os.close(fd)


def detect_cameras() -> list[dict[str, Any]]:
    """Return all V4L2 video capture devices sorted by stereo likelihood."""
    nodes = sorted(
        Path("/dev").glob("video*"),
        key=lambda p: int(re.search(r"\d+$", p.name).group(0))
        if re.search(r"\d+$", p.name)
        else 999,
    )
    devices: list[dict[str, Any]] = []
    for node in nodes:
        info = _query_v4l2_device(str(node))
        if info is not None:
            devices.append(info)
    devices.sort(key=lambda d: (-d["score"], d["index"]))
    return devices


def parse_resolution(res_str: str) -> tuple[int, int]:
    m = re.fullmatch(r"(\d+)x(\d+)", res_str.strip())
    if not m:
        raise ValueError(f"Invalid resolution: {res_str}")
    return int(m.group(1)), int(m.group(2))


def choose_default_resolution(resolutions: list[str]) -> str:
    """Prefer 2560x720 for responsive stereo HD streaming, then 1280x480, then 3840x1080."""
    for preferred in ("2560x720", "1280x480", "3840x1080", "2160x1080"):
        if preferred in resolutions:
            return preferred
    return resolutions[0] if resolutions else "1280x480"


class StereoCameraManager:
    """Thread-safe V4L2 capture loop and stereo frame processor."""

    def __init__(self, initial_device: str | None = None, initial_resolution: str | None = None) -> None:
        self._lock = threading.Lock()
        self._frame_cond = threading.Condition(self._lock)
        self._stop_event = threading.Event()
        self._reopen_event = threading.Event()

        self._devices = detect_cameras()
        if initial_device:
            selected = next((d for d in self._devices if d["device"] == initial_device), None)
        else:
            selected = self._devices[0] if self._devices else None

        self._device: str = selected["device"] if selected else (initial_device or "/dev/video2")
        avail_res = selected["resolutions"] if selected else ["2560x720", "1280x480", "3840x1080"]
        self._resolution: str = (
            initial_resolution
            if initial_resolution and initial_resolution in avail_res
            else choose_default_resolution(avail_res)
        )
        self._swap_lr = False
        self._flip_h = False
        self._flip_v = False
        self._quality = 82

        self._latest_frame: np.ndarray | None = None
        self._frame_seq = 0
        self._actual_width = 0
        self._actual_height = 0
        self._fps = 0.0
        self._last_error: str | None = None
        self._connected = False

        self._thread = threading.Thread(target=self._capture_loop, name="stereo-capture", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._reopen_event.set()
        with self._frame_cond:
            self._frame_cond.notify_all()
        self._thread.join(timeout=2.0)

    def refresh_devices(self) -> list[dict[str, Any]]:
        devices = detect_cameras()
        with self._lock:
            self._devices = devices
        return devices

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            current_dev = next((d for d in self._devices if d["device"] == self._device), None)
            return {
                "device": self._device,
                "device_info": current_dev,
                "devices": self._devices,
                "resolution": self._resolution,
                "actual_resolution": f"{self._actual_width}x{self._actual_height}"
                if self._actual_width and self._actual_height
                else None,
                "swap_lr": self._swap_lr,
                "flip_h": self._flip_h,
                "flip_v": self._flip_v,
                "quality": self._quality,
                "fps": round(self._fps, 1),
                "connected": self._connected,
                "frame_seq": self._frame_seq,
                "error": self._last_error,
            }

    def update_config(self, payload: dict[str, Any]) -> dict[str, Any]:
        reopen = False
        with self._lock:
            if "device" in payload and isinstance(payload["device"], str):
                new_dev = payload["device"]
                if new_dev != self._device:
                    self._device = new_dev
                    dev_info = next((d for d in self._devices if d["device"] == new_dev), None)
                    if dev_info and dev_info["resolutions"]:
                        if self._resolution not in dev_info["resolutions"]:
                            self._resolution = choose_default_resolution(dev_info["resolutions"])
                    reopen = True

            if "resolution" in payload and isinstance(payload["resolution"], str):
                parse_resolution(payload["resolution"])
                if payload["resolution"] != self._resolution:
                    self._resolution = payload["resolution"]
                    reopen = True

            if "swap_lr" in payload:
                self._swap_lr = bool(payload["swap_lr"])
            if "flip_h" in payload:
                self._flip_h = bool(payload["flip_h"])
            if "flip_v" in payload:
                self._flip_v = bool(payload["flip_v"])
            if "quality" in payload:
                self._quality = max(40, min(98, int(payload["quality"])))

        if reopen:
            self._reopen_event.set()
        return self.get_status()

    def _open_capture(self, device: str, resolution: str) -> cv2.VideoCapture | None:
        match = re.search(r"(\d+)$", device)
        target: int | str = int(match.group(1)) if match else device
        cap = cv2.VideoCapture(target, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            return None

        w, h = parse_resolution(resolution)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _capture_loop(self) -> None:
        cap: cv2.VideoCapture | None = None
        fps_count = 0
        fps_t0 = time.monotonic()

        while not self._stop_event.is_set():
            with self._lock:
                device = self._device
                resolution = self._resolution

            if cap is None or self._reopen_event.is_set():
                self._reopen_event.clear()
                if cap is not None:
                    cap.release()
                    cap = None
                cap = self._open_capture(device, resolution)
                if cap is None:
                    with self._frame_cond:
                        self._connected = False
                        self._last_error = f"Unable to open {device}"
                        self._frame_cond.notify_all()
                    time.sleep(0.75)
                    continue

                with self._lock:
                    self._connected = True
                    self._last_error = None
                fps_count = 0
                fps_t0 = time.monotonic()

            ret, frame = cap.read()
            if not ret or frame is None:
                with self._frame_cond:
                    self._connected = False
                    self._last_error = f"Frame read failed on {device}"
                    self._frame_cond.notify_all()
                cap.release()
                cap = None
                time.sleep(0.4)
                continue

            fps_count += 1
            now = time.monotonic()
            dt = now - fps_t0

            with self._frame_cond:
                self._latest_frame = frame
                self._actual_height, self._actual_width = frame.shape[:2]
                self._frame_seq += 1
                self._connected = True
                self._last_error = None
                if dt >= 0.75:
                    self._fps = fps_count / dt
                    fps_count = 0
                    fps_t0 = now
                self._frame_cond.notify_all()

        if cap is not None:
            cap.release()

    def _render_mode(self, frame: np.ndarray, mode: str, swap_lr: bool, flip_h: bool, flip_v: bool) -> np.ndarray:
        if flip_h and flip_v:
            frame = cv2.flip(frame, -1)
        elif flip_h:
            frame = cv2.flip(frame, 1)
        elif flip_v:
            frame = cv2.flip(frame, 0)

        h, w = frame.shape[:2]
        mid = w // 2
        if mid == 0:
            return frame

        left = frame[:, :mid]
        right = frame[:, mid : mid * 2]
        if swap_lr:
            left, right = right, left

        if mode == "left":
            return left
        if mode == "right":
            return right
        if mode == "anaglyph":
            # OpenCV channels are BGR: B,G from right eye; R from left eye.
            anaglyph = np.empty_like(left)
            anaglyph[:, :, 0] = right[:, :, 0]
            anaglyph[:, :, 1] = right[:, :, 1]
            anaglyph[:, :, 2] = left[:, :, 2]
            return anaglyph
        if mode == "overlay":
            return cv2.addWeighted(left, 0.5, right, 0.5, 0)
        if mode == "diff":
            diff = cv2.absdiff(left, right)
            return cv2.convertScaleAbs(diff, alpha=2.2)

        # Default: side-by-side ("sbs")
        if swap_lr:
            return np.hstack((left, right))
        return frame

    def get_jpeg_frame(self, mode: str, last_seq: int = -1, timeout: float = 1.5) -> tuple[int, bytes] | None:
        with self._frame_cond:
            if self._frame_seq == last_seq or self._latest_frame is None:
                self._frame_cond.wait_for(
                    lambda: self._stop_event.is_set()
                    or (self._latest_frame is not None and self._frame_seq != last_seq),
                    timeout=timeout,
                )
            if self._stop_event.is_set() or self._latest_frame is None:
                return None
            frame = self._latest_frame.copy()
            seq = self._frame_seq
            swap_lr = self._swap_lr
            flip_h = self._flip_h
            flip_v = self._flip_v
            quality = self._quality

        rendered = self._render_mode(frame, mode, swap_lr, flip_h, flip_v)
        ok, encoded = cv2.imencode(".jpg", rendered, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok:
            return None
        return seq, encoded.tobytes()


class StereoRequestHandler(BaseHTTPRequestHandler):
    server_version = "StereoCamViewer/1.0"

    @property
    def camera(self) -> StereoCameraManager:
        return self.server.camera  # type: ignore[attr-defined]

    def log_message(self, format: str, *args: Any) -> None:
        # Suppress noisy per-request access logs; startup and errors still log to stderr.
        return

    def _send_json(self, data: Any, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _serve_static(self, rel_path: str) -> None:
        clean = rel_path.lstrip("/") or "index.html"
        target = (STATIC_DIR / clean).resolve()
        if not target.is_file() or STATIC_DIR.resolve() not in target.parents:
            self.send_error(HTTPStatus.NOT_FOUND, "Not found")
            return
        mime, _ = mimetypes.guess_type(str(target))
        data = target.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", f"{mime or 'application/octet-stream'}; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _stream_mjpeg(self, mode: str) -> None:
        boundary = b"stereoframe"
        self.send_response(HTTPStatus.OK)
        self.send_header("Age", "0")
        self.send_header("Cache-Control", "no-cache, private")
        self.send_header("Pragma", "no-cache")
        self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={boundary.decode()}")
        self.end_headers()

        last_seq = -1
        while True:
            result = self.camera.get_jpeg_frame(mode=mode, last_seq=last_seq, timeout=2.0)
            if result is None:
                # Keep connection alive check or bail if server stopped
                if self.camera._stop_event.is_set():
                    break
                continue
            seq, jpg = result
            last_seq = seq
            try:
                header = (
                    b"--"
                    + boundary
                    + b"\r\nContent-Type: image/jpeg\r\nContent-Length: "
                    + str(len(jpg)).encode("ascii")
                    + b"\r\n\r\n"
                )
                self.wfile.write(header)
                self.wfile.write(jpg)
                self.wfile.write(b"\r\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                break

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        if path == "/" or path.startswith("/static/"):
            rel = "index.html" if path == "/" else path.removeprefix("/static/")
            self._serve_static(rel)
            return

        if path == "/api/status":
            self._send_json(self.camera.get_status())
            return

        if path == "/api/devices":
            self._send_json({"devices": self.camera.refresh_devices()})
            return

        if path == "/api/snapshot":
            mode = qs.get("mode", ["sbs"])[0]
            result = self.camera.get_jpeg_frame(mode=mode, last_seq=-1, timeout=2.0)
            if result is None:
                self.send_error(HTTPStatus.SERVICE_UNAVAILABLE, "Camera frame unavailable")
                return
            _, jpg = result
            filename = f"stereo-{mode}-{int(time.time())}.jpg"
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(jpg)))
            self.end_headers()
            self.wfile.write(jpg)
            return

        if path == "/stream" or path.startswith("/stream/"):
            mode = qs.get("mode", ["sbs"])[0]
            if path.startswith("/stream/"):
                mode = path.removeprefix("/stream/").strip("/") or mode
            if mode not in {"sbs", "left", "right", "anaglyph", "overlay", "diff"}:
                mode = "sbs"
            self._stream_mjpeg(mode)
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Unknown endpoint")

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/api/config":
            self.send_error(HTTPStatus.NOT_FOUND, "Unknown endpoint")
            return

        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("JSON body must be an object")
            status = self.camera.update_config(payload)
            self._send_json(status)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)


def main() -> None:
    parser = argparse.ArgumentParser(description="Local stereoscopic USB camera viewer")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument("--device", default=None, help="Initial V4L2 device path (e.g. /dev/video2)")
    parser.add_argument("--resolution", default=None, help="Initial resolution WxH (e.g. 2560x720)")
    args = parser.parse_args()

    camera = StereoCameraManager(initial_device=args.device, initial_resolution=args.resolution)
    httpd = ThreadingHTTPServer((args.host, args.port), StereoRequestHandler)
    httpd.camera = camera  # type: ignore[attr-defined]
    httpd.daemon_threads = True

    print(f"Stereo Cam Viewer running at http://{args.host}:{args.port}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        camera.stop()
        httpd.server_close()


if __name__ == "__main__":
    main()
