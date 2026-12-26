from __future__ import annotations

import collections
import csv
import json
import math
import os
import signal
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from pymavlink import mavutil
import torch
from ultralytics import YOLO


# =============================================================================
# CONFIGURATION -- EDIT THESE VALUES FOR YOUR AIRCRAFT
# =============================================================================

# --- Safety switches ---
ENABLE_FLIGHT_CONTROL = False
ENABLE_PAYLOAD_RELEASE = False

ALLOW_AUTO_RESUME = True
GCS_DECISION_TIMEOUT_S = 30.0
GCS_TIMEOUT_ACTION = "ABORT"
ALLOWED_GCS_TIMEOUT_ACTIONS = {"ABORT", "NOT_EGYPT"}

# --- Altitude / AGL source ---
USE_RANGEFINDER_AGL = False
ALLOW_RELATIVE_ALT_FALLBACK = True
RANGEFINDER_STALE_S = 0.5

# --- Camera ---
VIDEO_SOURCE = os.getenv("VIDEO_SOURCE", "/dev/video0")
CAMERA_BACKEND = "auto"       # "auto", "v4l2", or "gstreamer"
CAMERA_REQUEST_WIDTH = 1920
CAMERA_REQUEST_HEIGHT = 1080
CAMERA_REQUEST_FPS = 30
CAMERA_WARMUP_S = 2.0
CAMERA_RECONNECT_S = 1.0
CAMERA_LATENCY_S = 0.10
SHOW_PREVIEW = False

# Positive angle means clockwise toward aircraft right.
CAMERA_IMAGE_TOP_ANGLE_DEG = 0.0

theta = np.radians(CAMERA_IMAGE_TOP_ANGLE_DEG)

# Camera coordinates: [x_right, y_down, z_forward]
# Body coordinates: [forward, right, down]
R_BODY_FROM_CAMERA = np.array([
    [-np.sin(theta), -np.cos(theta), 0.0],
    [ np.cos(theta), -np.sin(theta), 0.0],
    [ 0.0,            0.0,           1.0],
], dtype=np.float64)

# --- Camera calibration ---
CALIBRATION_IMAGE_SIZE = (1920, 1080)  # (width, height)

FX = None
FY = None
CX = None
CY = None
DIST_COEFFS = None

# Camera optical center relative to Pixhawk/body origin.
# Body FRD metres: [forward, right, down]
CAMERA_OFFSET_BODY_M = np.array([
    0.0,
    0.0,
    0.0
], dtype=np.float64)

# --- Vision model ---
YOLO_WEIGHTS = os.getenv("YOLO_WEIGHTS", "fourth_detection.pt")
YOLO_CONFIDENCE = 0.60
YOLO_IOU = 0.50
YOLO_IMAGE_SIZE = 640
YOLO_DEVICE = "0" if torch.cuda.is_available() else "cpu"
YOLO_FLAG_CLASS_IDS = None
MIN_FLAG_CROP_SIZE = 24
MAX_DETECTIONS_PER_FRAME = 8

# --- MAVLink / Pixhawk ---
MAVLINK_DEVICE = os.getenv("MAVLINK_DEVICE", "/dev/ttyACM0")
MAVLINK_BAUD = int(os.getenv("MAVLINK_BAUD", "57600"))
MAVLINK_SOURCE_SYSTEM = 255

HEARTBEAT_TIMEOUT_S = 15.0
TELEMETRY_STALE_S = 0.5
POSE_HISTORY_SECONDS = 3.0
ATTITUDE_RATE_HZ = 30
POSITION_RATE_HZ = 20

# --- State machine / tracking ---
SURVEY_MODE = "AUTO"
GUIDED_MODE = "GUIDED"

LOCK_FRAMES = 5
LOST_TIMEOUT_S = 4.0
MAX_DETECTION_AGE_S = 0.5
MIN_LOCK_CONFIDENCE = 0.70
TARGET_CLASS_STABILITY_FRAMES = 4
POST_REJECTION_COOLDOWN_S = 3.0

VISITED_RADIUS_M = 4.0
SAME_FLAG_RADIUS_M = 3.0
LOCK_GATE_FRAC = 0.35
GUIDED_GRACE_S = 2.0

# --- PID (UNCHANGED) ---
KP = 0.35
KI = 0.00
KD = 0.08

MAX_VEL_MPS = 1.0
CENTER_TOL_M = 0.70
CENTER_HOLD_S = 1.0

PID_OUTPUT_LIMIT = MAX_VEL_MPS
PID_INTEGRAL_LIMIT = 1.0

# --- Altitude ---
DESCEND = False
CENTERING_ALT_M = 20.0
MIN_ALT_M = 12.0
DESCENT_RATE_MPS = 0.3
DESCEND_ONLY_IF_ERR_M = 3.0

# --- Payload servo ---
DROP_SERVO_CH = 7
PWM_CLOSED = 1100
PWM_OPEN = 1900
SERVO_OPEN_DURATION_S = 1.0

# --- Runtime / logging ---
CONTROL_HZ = 10.0
TIMEOUT_S = 1800.0

CSV_FILE = "real_visual_servo_log.csv"
LOG_DIRECTORY = "flight_logs"

STOP_ON_CAMERA_FAILURE = True


# =============================================================================
# UTILITIES
# =============================================================================

running = True


def stop_handler(_sig, _frame):
    global running
    running = False


signal.signal(signal.SIGINT, stop_handler)
signal.signal(signal.SIGTERM, stop_handler)


def calibration_is_valid():
    if any(v is None for v in (FX, FY, CX, CY, DIST_COEFFS)):
        return False

    values = [FX, FY, CX, CY]

    try:
        if not all(math.isfinite(float(v)) for v in values):
            return False

        if FX <= 0 or FY <= 0:
            return False

        distortion = np.asarray(DIST_COEFFS, dtype=np.float64)

        if distortion.size not in (4, 5, 8, 12, 14):
            return False

        if not np.all(np.isfinite(distortion)):
            return False

    except (TypeError, ValueError):
        return False

    return True


def validate_config():
    if not Path(YOLO_WEIGHTS).is_file():
        raise FileNotFoundError(
            f"YOLO weights not found: {YOLO_WEIGHTS}. "
            "Set YOLO_WEIGHTS to the correct model path."
        )

    # Calibration is required even in dry-run mode because target
    # ground projection depends on it.
    if not calibration_is_valid():
        raise RuntimeError(
            "Camera calibration is incomplete or invalid. "
            "Configure FX, FY, CX, CY and DIST_COEFFS before running."
        )

    if ENABLE_PAYLOAD_RELEASE and not ENABLE_FLIGHT_CONTROL:
        raise RuntimeError(
            "Payload release cannot be enabled while flight control is disabled."
        )

    if GCS_TIMEOUT_ACTION not in ALLOWED_GCS_TIMEOUT_ACTIONS:
        raise ValueError(
            f"Invalid GCS_TIMEOUT_ACTION={GCS_TIMEOUT_ACTION!r}. "
            f"Must be one of {sorted(ALLOWED_GCS_TIMEOUT_ACTIONS)}."
        )

    if CAMERA_REQUEST_WIDTH <= 0 or CAMERA_REQUEST_HEIGHT <= 0:
        raise ValueError("Camera resolution must be positive.")

    if CAMERA_REQUEST_FPS <= 0:
        raise ValueError("Camera FPS must be positive.")

    if CONTROL_HZ <= 0:
        raise ValueError("CONTROL_HZ must be positive.")

    if not np.all(np.isfinite(CAMERA_OFFSET_BODY_M)):
        raise ValueError("CAMERA_OFFSET_BODY_M contains invalid values.")

    if not np.allclose(
        R_BODY_FROM_CAMERA.T @ R_BODY_FROM_CAMERA,
        np.eye(3),
        atol=1e-3
    ):
        raise ValueError(
            "R_BODY_FROM_CAMERA must be an orthonormal rotation matrix."
        )

    if not np.isclose(np.linalg.det(R_BODY_FROM_CAMERA), 1.0, atol=1e-3):
        raise ValueError(
            "R_BODY_FROM_CAMERA must be a proper rotation matrix."
        )

    if CALIBRATION_IMAGE_SIZE[0] <= 0 or CALIBRATION_IMAGE_SIZE[1] <= 0:
        raise ValueError("CALIBRATION_IMAGE_SIZE must be positive.")

    if USE_RANGEFINDER_AGL is False and ALLOW_RELATIVE_ALT_FALLBACK is False:
        raise RuntimeError(
            "No altitude source is enabled. Enable rangefinder AGL "
            "or explicitly allow relative-altitude fallback."
        )


def interpolate_angle(a0, a1, alpha):
    delta = (a1 - a0 + math.pi) % (2.0 * math.pi) - math.pi
    return a0 + alpha * delta


def rot_body_to_ned(roll, pitch, yaw):
    """Rotation from aircraft body FRD to NED."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)

    return np.array([
        [cp * cy, sr * sp * cy - cr * sy, cr * sp * cy + sr * sy],
        [cp * sy, sr * sp * sy + cr * cy, cr * sp * sy - sr * cy],
        [-sp,     sr * cp,                cr * cp],
    ], dtype=np.float64)


def ned_to_heading(north, east, yaw):
    """Convert NED displacement into current forward/right axes."""
    forward = north * math.cos(yaw) + east * math.sin(yaw)
    right = -north * math.sin(yaw) + east * math.cos(yaw)
    return forward, right


# =============================================================================
# CAMERA THREAD
# =============================================================================

class CameraWorker:
    def __init__(self, source):
        self.source = source
        self.cap = None

        self.lock = threading.Lock()
        self.latest = None
        self.latest_timestamp = None
        self.error = None

        self.thread = None
        self.stop_event = threading.Event()

    def _open(self):
        if isinstance(self.source, str) and self.source.startswith("gst:"):
            pipeline = self.source[4:]
            cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)

        elif CAMERA_BACKEND == "gstreamer":
            cap = cv2.VideoCapture(
                str(self.source),
                cv2.CAP_GSTREAMER
            )

        elif CAMERA_BACKEND == "v4l2":
            cap = cv2.VideoCapture(
                self.source,
                cv2.CAP_V4L2
            )

        else:
            cap = cv2.VideoCapture(self.source)

        if not cap.isOpened():
            cap.release()
            raise RuntimeError(
                f"Could not open camera source: {self.source}"
            )

        cap.set(
            cv2.CAP_PROP_FOURCC,
            cv2.VideoWriter_fourcc(*"MJPG")
        )

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_REQUEST_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_REQUEST_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, CAMERA_REQUEST_FPS)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        return cap

    def start(self):
        self.thread = threading.Thread(
            target=self._run,
            daemon=True
        )
        self.thread.start()

        deadline = time.monotonic() + 15.0

        while time.monotonic() < deadline:
            with self.lock:
                ready = self.latest is not None
                error = self.error

            if ready:
                return

            if error:
                raise RuntimeError(error)

            time.sleep(0.05)

        raise RuntimeError(
            "Timed out waiting for the first camera frame."
        )

    def _run(self):
        while not self.stop_event.is_set():
            try:
                if self.cap is None or not self.cap.isOpened():
                    self.cap = self._open()
                    time.sleep(CAMERA_WARMUP_S)

                ok, frame = self.cap.read()

                if not ok or frame is None:
                    raise RuntimeError("Camera read failed.")

                received_time = time.monotonic() - CAMERA_LATENCY_S

                with self.lock:
                    self.latest = frame
                    self.latest_timestamp = received_time
                    self.error = None

            except Exception as exc:
                with self.lock:
                    self.error = str(exc)

                if self.cap is not None:
                    self.cap.release()
                    self.cap = None

                time.sleep(CAMERA_RECONNECT_S)

    def get_latest(self):
        with self.lock:
            if self.latest is None:
                return None, None, self.error

            return (
                self.latest.copy(),
                self.latest_timestamp,
                self.error
            )

    def stop(self):
        self.stop_event.set()

        if self.thread:
            self.thread.join(timeout=2.0)

        if self.cap is not None:
            self.cap.release()


# =============================================================================
# PIXHAWK TELEMETRY THREAD
# =============================================================================

@dataclass
class Pose:
    timestamp: float
    lat: float
    lon: float
    alt: float
    alt_agl: float | None
    roll: float
    pitch: float
    yaw: float

    @property
    def ground_height_m(self):
        if USE_RANGEFINDER_AGL and self.alt_agl is not None:
            return self.alt_agl

        if ALLOW_RELATIVE_ALT_FALLBACK:
            return self.alt

        return None


class PixhawkLink:
    def __init__(self):
        print(
            f"Connecting to Pixhawk: "
            f"{MAVLINK_DEVICE} @ {MAVLINK_BAUD}"
        )

        self.m = mavutil.mavlink_connection(
            MAVLINK_DEVICE,
            baud=MAVLINK_BAUD,
            source_system=MAVLINK_SOURCE_SYSTEM,
        )

        self.m.wait_heartbeat(timeout=HEARTBEAT_TIMEOUT_S)

        if self.m.target_system == 0:
            raise RuntimeError("No Pixhawk heartbeat received.")

        print(
            f"Pixhawk heartbeat received: "
            f"system={self.m.target_system}, "
            f"component={self.m.target_component}"
        )

        self.lock = threading.Lock()

        max_history = max(
            500,
            int(
                POSE_HISTORY_SECONDS
                * max(ATTITUDE_RATE_HZ, POSITION_RATE_HZ)
                * 2
            )
        )

        self.history = collections.deque(maxlen=max_history)

        self.latest = None

        self.rangefinder_m = None
        self.last_rangefinder_time = None

        self.last_attitude_time = None
        self.last_position_time = None
        self.last_heartbeat_time = time.monotonic()

        self.mode = None

        self.stop_event = threading.Event()
        self.thread = None

        self._request_message_rate(
            mavutil.mavlink.MAVLINK_MSG_ID_ATTITUDE,
            ATTITUDE_RATE_HZ
        )

        self._request_message_rate(
            mavutil.mavlink.MAVLINK_MSG_ID_GLOBAL_POSITION_INT,
            POSITION_RATE_HZ
        )

        if USE_RANGEFINDER_AGL:
            self._request_message_rate(
                mavutil.mavlink.MAVLINK_MSG_ID_RANGEFINDER,
                POSITION_RATE_HZ
            )

    def _request_message_rate(self, message_id, hz):
        self.m.mav.command_long_send(
            self.m.target_system,
            self.m.target_component,
            mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL,
            0,
            message_id,
            int(1_000_000 / hz),
            0, 0, 0, 0, 0,
        )

    def start(self):
        self.thread = threading.Thread(
            target=self._run,
            daemon=True
        )
        self.thread.start()

        deadline = time.monotonic() + HEARTBEAT_TIMEOUT_S

        while time.monotonic() < deadline:
            with self.lock:
                ready = self.latest is not None and bool(self.history)

            if ready:
                return

            time.sleep(0.05)

        raise RuntimeError(
            "Timed out waiting for valid ATTITUDE and GPS telemetry."
        )

    def _run(self):
        while not self.stop_event.is_set():
            msg = self.m.recv_match(
                blocking=True,
                timeout=0.2
            )

            now = time.monotonic()

            if msg is None:
                continue

            typ = msg.get_type()

            with self.lock:
                if typ == "HEARTBEAT":
                    self.last_heartbeat_time = now

                    try:
                        self.mode = mavutil.mode_string_v10(msg)
                    except Exception:
                        pass

                elif typ == "ATTITUDE":
                    self.last_attitude_time = now

                    if self.latest is None:
                        self.latest = {
                            "lat": None,
                            "lon": None,
                            "alt": None,
                            "roll": msg.roll,
                            "pitch": msg.pitch,
                            "yaw": msg.yaw,
                        }
                    else:
                        self.latest.update(
                            roll=msg.roll,
                            pitch=msg.pitch,
                            yaw=msg.yaw
                        )

                elif typ == "GLOBAL_POSITION_INT":
                    self.last_position_time = now

                    if self.latest is None:
                        self.latest = {
                            "lat": None,
                            "lon": None,
                            "alt": None,
                            "roll": None,
                            "pitch": None,
                            "yaw": None,
                        }

                    self.latest.update(
                        lat=msg.lat / 1e7,
                        lon=msg.lon / 1e7,
                        alt=msg.relative_alt / 1000.0,
                    )

                elif typ == "RANGEFINDER":
                    dist = float(msg.distance)

                    if math.isfinite(dist) and dist > 0.0:
                        self.rangefinder_m = dist
                        self.last_rangefinder_time = now

                if self.latest is not None:
                    p = self.latest

                    if all(
                        p[k] is not None
                        for k in (
                            "lat", "lon", "alt",
                            "roll", "pitch", "yaw"
                        )
                    ):
                        rf_fresh = (
                            self.rangefinder_m is not None
                            and self.last_rangefinder_time is not None
                            and now - self.last_rangefinder_time
                            <= RANGEFINDER_STALE_S
                        )

                        self.history.append(
                            Pose(
                                timestamp=now,
                                lat=p["lat"],
                                lon=p["lon"],
                                alt=p["alt"],
                                alt_agl=(
                                    self.rangefinder_m
                                    if rf_fresh else None
                                ),
                                roll=p["roll"],
                                pitch=p["pitch"],
                                yaw=p["yaw"],
                            )
                        )

    def has_fresh_rangefinder(self):
        now = time.monotonic()

        with self.lock:
            return (
                self.rangefinder_m is not None
                and self.last_rangefinder_time is not None
                and now - self.last_rangefinder_time
                <= RANGEFINDER_STALE_S
            )

    def get_mode(self):
        with self.lock:
            return self.mode

    def get_latest(self):
        with self.lock:
            if not self.history:
                return None

            return self.history[-1]

    def pose_at(self, timestamp):
        """Interpolate telemetry around the camera frame timestamp."""
        with self.lock:
            hist = list(self.history)

        if not hist:
            return None

        if timestamp <= hist[0].timestamp:
            return hist[0]

        if timestamp >= hist[-1].timestamp:
            if timestamp - hist[-1].timestamp > TELEMETRY_STALE_S:
                return None

            return hist[-1]

        for a, b in zip(hist[:-1], hist[1:]):
            if a.timestamp <= timestamp <= b.timestamp:
                span = max(b.timestamp - a.timestamp, 1e-6)
                alpha = (timestamp - a.timestamp) / span

                dlon = (b.lon - a.lon + 180.0) % 360.0 - 180.0
                lon = a.lon + alpha * dlon

                yaw = interpolate_angle(a.yaw, b.yaw, alpha)

                alt_agl = None

                if a.alt_agl is not None and b.alt_agl is not None:
                    alt_agl = (
                        a.alt_agl
                        + alpha * (b.alt_agl - a.alt_agl)
                    )
                else:
                    alt_agl = (
                        b.alt_agl if alpha >= 0.5 else a.alt_agl
                    )

                return Pose(
                    timestamp=timestamp,
                    lat=a.lat + alpha * (b.lat - a.lat),
                    lon=lon,
                    alt=a.alt + alpha * (b.alt - a.alt),
                    alt_agl=alt_agl,
                    roll=interpolate_angle(a.roll, b.roll, alpha),
                    pitch=interpolate_angle(a.pitch, b.pitch, alpha),
                    yaw=yaw,
                )

        return None

    def telemetry_is_healthy(self):
        now = time.monotonic()

        with self.lock:
            if self.latest is None:
                return False, "no complete telemetry"

            if (
                self.last_attitude_time is None
                or now - self.last_attitude_time > TELEMETRY_STALE_S
            ):
                return False, "ATTITUDE telemetry stale"

            if (
                self.last_position_time is None
                or now - self.last_position_time > TELEMETRY_STALE_S
            ):
                return False, "GPS telemetry stale"

            if now - self.last_heartbeat_time > HEARTBEAT_TIMEOUT_S:
                return False, "Pixhawk heartbeat lost"

        return True, "ok"

    def set_mode(self, mode):
        if not ENABLE_FLIGHT_CONTROL:
            print(f"[DRY RUN] Would change flight mode to {mode}")
            return False

        print(f"Requesting flight mode: {mode}")

        with self.lock:
            self.m.set_mode(mode)

        return True

    def send_body_velocity(self, vx, vy, vz=0.0):
        if not ENABLE_FLIGHT_CONTROL:
            return

        type_mask = (
            mavutil.mavlink.POSITION_TARGET_TYPEMASK_X_IGNORE |
            mavutil.mavlink.POSITION_TARGET_TYPEMASK_Y_IGNORE |
            mavutil.mavlink.POSITION_TARGET_TYPEMASK_Z_IGNORE |
            mavutil.mavlink.POSITION_TARGET_TYPEMASK_AX_IGNORE |
            mavutil.mavlink.POSITION_TARGET_TYPEMASK_AY_IGNORE |
            mavutil.mavlink.POSITION_TARGET_TYPEMASK_AZ_IGNORE |
            mavutil.mavlink.POSITION_TARGET_TYPEMASK_YAW_IGNORE
        )

        with self.lock:
            self.m.mav.set_position_target_local_ned_send(
                0,
                self.m.target_system,
                self.m.target_component,
                mavutil.mavlink.MAV_FRAME_BODY_OFFSET_NED,
                type_mask,
                0, 0, 0,
                float(vx), float(vy), float(vz),
                0, 0, 0,
                0, 0,
            )

    def stop_velocity(self):
        if ENABLE_FLIGHT_CONTROL:
            self.send_body_velocity(0.0, 0.0, 0.0)

    def servo(self, channel, pwm):
        if not ENABLE_PAYLOAD_RELEASE:
            print(
                f"[SAFE] Payload release disabled; "
                f"would set servo {channel} to {pwm}"
            )
            return False

        with self.lock:
            self.m.mav.command_long_send(
                self.m.target_system,
                self.m.target_component,
                mavutil.mavlink.MAV_CMD_DO_SET_SERVO,
                0,
                channel, pwm, 0, 0, 0, 0, 0,
            )

        return True

    def stop(self):
        self.stop_event.set()

        if self.thread:
            self.thread.join(timeout=2.0)


# =============================================================================
# YOLO FLAG DETECTION
# =============================================================================

class FlagVision:
    def __init__(self):
        print(f"Loading YOLO detector: {YOLO_WEIGHTS}")
        self.detector = YOLO(YOLO_WEIGHTS)

        dummy = np.zeros(
            (CAMERA_REQUEST_HEIGHT, CAMERA_REQUEST_WIDTH, 3), dtype=np.uint8
        )
        for _ in range(3):
            self.detector.predict(
                source=dummy, imgsz=YOLO_IMAGE_SIZE,
                device=YOLO_DEVICE, verbose=False
            )

    def process(self, frame):
        results = self.detector.predict(
            source=frame,
            imgsz=YOLO_IMAGE_SIZE,
            conf=YOLO_CONFIDENCE,
            iou=YOLO_IOU,
            device=YOLO_DEVICE,
            verbose=False,
            max_det=MAX_DETECTIONS_PER_FRAME,
        )

        detections = []

        if not results or results[0].boxes is None:
            return detections

        h, w = frame.shape[:2]

        for box in results[0].boxes:
            cls_id = int(box.cls.item())
            det_conf = float(box.conf.item())

            if (
                YOLO_FLAG_CLASS_IDS is not None
                and cls_id not in YOLO_FLAG_CLASS_IDS
            ):
                continue

            x1, y1, x2, y2 = [
                int(v) for v in box.xyxy[0].tolist()
            ]

            x1 = max(0, min(w - 1, x1))
            x2 = max(0, min(w, x2))
            y1 = max(0, min(h - 1, y1))
            y2 = max(0, min(h, y2))

            if (
                x2 - x1 < MIN_FLAG_CROP_SIZE
                or y2 - y1 < MIN_FLAG_CROP_SIZE
            ):
                continue

            detections.append({
                "label": "FLAG",
                "det_conf": det_conf,
                "confidence": det_conf,
                "bbox": (x1, y1, x2, y2),
                "pixel": (
                    0.5 * (x1 + x2),
                    0.5 * (y1 + y2)
                ),
                "area": (x2 - x1) * (y2 - y1),
                "yolo_class_id": cls_id,
            })

        detections.sort(
            key=lambda d: d["confidence"],
            reverse=True
        )

        return detections


# =============================================================================
# IMAGE PIXEL -> GROUND OFFSET
# =============================================================================

def pixel_to_ground_ned(pixel_x, pixel_y, frame_pose, image_size):
    """
    Project a pixel ray onto a locally flat ground plane.

    Returns north/east displacement relative to frame_pose.
    """
    if not calibration_is_valid():
        raise RuntimeError("Camera calibration is not configured.")

    ground_h = frame_pose.ground_height_m

    if (
        ground_h is None
        or not math.isfinite(ground_h)
        or ground_h <= 0.0
    ):
        raise RuntimeError(
            "No valid ground height reference (AGL/altitude) available."
        )

    actual_w, actual_h = image_size
    cal_w, cal_h = CALIBRATION_IMAGE_SIZE

    if (actual_w, actual_h) != (cal_w, cal_h):
        raise RuntimeError(
            f"Frame size {(actual_w, actual_h)} differs from calibration "
            f"size {(cal_w, cal_h)}. Calibrate at the actual video resolution."
        )

    camera_matrix = np.array([
        [FX, 0.0, CX],
        [0.0, FY, CY],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)

    dist = np.asarray(DIST_COEFFS, dtype=np.float64)

    point = np.array(
        [[[pixel_x, pixel_y]]],
        dtype=np.float64
    )

    normalized = cv2.undistortPoints(
        point,
        camera_matrix,
        dist
    )[0, 0]

    ray_camera = np.array([
        normalized[0],
        normalized[1],
        1.0
    ], dtype=np.float64)

    ray_body = R_BODY_FROM_CAMERA @ ray_camera

    body_to_ned = rot_body_to_ned(
        frame_pose.roll,
        frame_pose.pitch,
        frame_pose.yaw
    )

    ray_ned = body_to_ned @ ray_body

    if ray_ned[2] <= 1e-4:
        raise ValueError(
            "Camera ray does not intersect the ground below the UAV."
        )

    # Camera offset in body FRD.
    # Positive down means the camera is below the Pixhawk.
    camera_offset_ned = body_to_ned @ CAMERA_OFFSET_BODY_M

    camera_origin_down = float(camera_offset_ned[2])

    # The camera is lower than the Pixhawk when offset_down is positive.
    camera_height_to_ground = ground_h - camera_origin_down

    if camera_height_to_ground <= 0.0:
        raise ValueError(
            "Camera height above ground is non-positive."
        )

    scale = camera_height_to_ground / ray_ned[2]

    ground_ned = camera_offset_ned + scale * ray_ned

    north = float(ground_ned[0])
    east = float(ground_ned[1])

    return north, east


def pixel_to_ground_error(
    pixel_x,
    pixel_y,
    frame_pose,
    current_yaw,
    image_size
):
    north, east = pixel_to_ground_ned(
        pixel_x,
        pixel_y,
        frame_pose,
        image_size
    )

    return ned_to_heading(north, east, current_yaw)


def pixel_to_ground_ll(
    pixel_x,
    pixel_y,
    frame_pose,
    image_size
):
    north, east = pixel_to_ground_ned(
        pixel_x,
        pixel_y,
        frame_pose,
        image_size
    )

    lat = frame_pose.lat + north / 111320.0

    cos_lat = math.cos(math.radians(frame_pose.lat))

    if abs(cos_lat) < 1e-6:
        raise ValueError("Invalid latitude for longitude projection.")

    lon = frame_pose.lon + east / (111320.0 * cos_lat)

    return lat, lon


# =============================================================================
# TARGET CONSISTENCY / PID
# PID IMPLEMENTATION AND GAINS ARE UNCHANGED
# =============================================================================

def bbox_iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)

    inter = iw * ih

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)

    return inter / max(area_a + area_b - inter, 1)


def choose_detection(
    detections,
    target_label=None,
    previous_bbox=None
):
    candidates = [
        d for d in detections
        if d["confidence"] >= MIN_LOCK_CONFIDENCE
        and (
            target_label is None
            or d["label"] == target_label
        )
    ]

    if not candidates:
        return None

    if previous_bbox is not None:
        candidates.sort(
            key=lambda d: bbox_iou(
                d["bbox"],
                previous_bbox
            ),
            reverse=True
        )

        if bbox_iou(
            candidates[0]["bbox"],
            previous_bbox
        ) < 0.05:
            return None

        return candidates[0]

    candidates.sort(
        key=lambda d: (
            d["confidence"],
            d["area"]
        ),
        reverse=True
    )

    return candidates[0]


def ned_offset_m(lat1, lon1, lat2, lon2):
    return (
        (lat2 - lat1) * 111320.0,
        (lon2 - lon1)
        * 111320.0
        * math.cos(math.radians((lat1 + lat2) / 2))
    )


visited_pts = []


def is_visited(ll):
    return any(
        math.hypot(
            *ned_offset_m(
                ll[0], ll[1],
                la, lo
            )
        ) < VISITED_RADIUS_M
        for la, lo in visited_pts
    )


def pick_new_flag(detections, frame_pose, image_size):
    """Find the best new detection inside the lock gate."""
    w, h = image_size
    best = None

    for d in detections:
        if d["confidence"] < MIN_LOCK_CONFIDENCE:
            continue

        u, v = d["pixel"]

        if (
            abs(u - w / 2) > LOCK_GATE_FRAC * w
            or abs(v - h / 2) > LOCK_GATE_FRAC * h
        ):
            continue

        try:
            ll = pixel_to_ground_ll(
                u, v,
                frame_pose,
                image_size
            )
        except Exception:
            continue

        if is_visited(ll):
            continue

        dist = math.hypot(
            u - w / 2,
            v - h / 2
        )

        if best is None or dist < best[0]:
            best = (dist, d, ll)

    if best is None:
        return None, None

    return best[1], best[2]


def pick_target(
    detections,
    frame_pose,
    image_size,
    last_ground
):
    """Match the detection nearest the target's last ground position."""
    best = None

    for d in detections:
        if d["confidence"] < MIN_LOCK_CONFIDENCE:
            continue

        try:
            ll = pixel_to_ground_ll(
                d["pixel"][0],
                d["pixel"][1],
                frame_pose,
                image_size
            )
        except Exception:
            continue

        dist = math.hypot(
            *ned_offset_m(
                last_ground[0],
                last_ground[1],
                ll[0],
                ll[1]
            )
        )

        if (
            dist < SAME_FLAG_RADIUS_M
            and (best is None or dist < best[0])
        ):
            best = (dist, d, ll)

    if best is None:
        return None, None

    return best[1], best[2]


class PID:
    def __init__(
        self,
        kp,
        ki,
        kd,
        output_limit,
        integral_limit=1.0
    ):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.output_limit = output_limit
        self.integral_limit = integral_limit

        self.integral = 0.0
        self.previous_error = None
        self.previous_time = None
        self.derivative_filtered = 0.0

    def reset(self):
        self.integral = 0.0
        self.previous_error = None
        self.previous_time = None
        self.derivative_filtered = 0.0

    def update(self, error, timestamp):
        derivative = 0.0

        if self.previous_time is not None:
            dt = max(
                timestamp - self.previous_time,
                1e-3
            )

            raw_derivative = (
                error - self.previous_error
            ) / dt

            self.derivative_filtered = (
                0.7 * self.derivative_filtered
                + 0.3 * raw_derivative
            )

            derivative = self.derivative_filtered

            if abs(self.ki) > 1e-9:
                self.integral += error * dt

                integral_cap = (
                    self.integral_limit / abs(self.ki)
                )

                self.integral = float(
                    np.clip(
                        self.integral,
                        -integral_cap,
                        integral_cap
                    )
                )

        self.previous_error = error
        self.previous_time = timestamp

        output = (
            self.kp * error
            + self.ki * self.integral
            + self.kd * derivative
        )

        return float(
            np.clip(
                output,
                -self.output_limit,
                self.output_limit
            )
        )


# =============================================================================
# NON-BLOCKING GCS DECISION HELPER
# =============================================================================

class GCSPrompt:
    def __init__(self):
        self._lock = threading.Lock()
        self._thread = None
        self._active = False
        self._decision = None
        self._started_at = None

    def start(self):
        with self._lock:
            if self._active:
                return

            self._active = True
            self._decision = None
            self._started_at = time.monotonic()

            self._thread = threading.Thread(
                target=self._worker,
                daemon=True
            )

            self._thread.start()

    def _worker(self):
        while True:
            try:
                raw = input(
                    "\nGCS decision [EGYPT / NOT_EGYPT / ABORT]: "
                ).strip().upper()

            except (EOFError, KeyboardInterrupt):
                raw = "ABORT"

            if raw in {"EGYPT", "NOT_EGYPT", "ABORT"}:
                with self._lock:
                    self._decision = raw
                    self._active = False

                return

            print(
                "[GCS] Invalid response. "
                "Enter EGYPT, NOT_EGYPT, or ABORT."
            )

    def poll(self, now):
        with self._lock:
            if self._decision is not None:
                dec = self._decision
                self._decision = None
                self._active = False

                return dec, "OPERATOR"

            if (
                self._active
                and now - self._started_at >= GCS_DECISION_TIMEOUT_S
            ):
                self._active = False

                print(
                    f"[GCS] Decision timeout "
                    f"({GCS_DECISION_TIMEOUT_S:.1f}s) "
                    f"-> {GCS_TIMEOUT_ACTION}"
                )

                return GCS_TIMEOUT_ACTION, "TIMEOUT"

            return None, None


# =============================================================================
# MAIN STATE MACHINE
# =============================================================================

def main():
    global running

    validate_config()

    Path(LOG_DIRECTORY).mkdir(
        parents=True,
        exist_ok=True
    )

    camera = CameraWorker(VIDEO_SOURCE)

    pixhawk = None
    vision = None

    gcs_prompt = GCSPrompt()

    state = "STARTUP"
    result_status = "TIMEOUT"

    try:
        print("[startup] Starting camera...")

        camera.start()

        frame, _, _ = camera.get_latest()

        if frame is None:
            raise RuntimeError(
                "Camera started but returned no frame."
            )

        frame_h, frame_w = frame.shape[:2]

        print(
            f"[camera] Live frames: "
            f"{frame_w}x{frame_h}"
        )

        # The calibration must match the actual stream dimensions.
        if (frame_w, frame_h) != CALIBRATION_IMAGE_SIZE:
            raise RuntimeError(
                f"Actual camera frame size is {(frame_w, frame_h)}, "
                f"but calibration size is {CALIBRATION_IMAGE_SIZE}. "
                "Configure the correct resolution or recalibrate."
            )

        print("[startup] Connecting to Pixhawk...")

        pixhawk = PixhawkLink()
        pixhawk.start()

        if USE_RANGEFINDER_AGL and not pixhawk.has_fresh_rangefinder():
            print(
                "[warning] No fresh RANGEFINDER message received yet. "
                + (
                    "Using relative_alt fallback."
                    if ALLOW_RELATIVE_ALT_FALLBACK
                    else "Ground projection will be blocked until "
                         "rangefinder data arrives."
                )
            )

        print("[startup] Loading YOLO detector...")

        vision = FlagVision()

        pixhawk.servo(
            DROP_SERVO_CH,
            PWM_CLOSED
        )

        if ENABLE_FLIGHT_CONTROL:
            print(
                "[WARNING] FLIGHT CONTROL IS ENABLED."
            )
        else:
            print(
                "[SAFE MODE] Flight control is disabled; "
                "no movement commands will be sent."
            )

        if ENABLE_PAYLOAD_RELEASE:
            print(
                "[WARNING] PAYLOAD RELEASE IS ENABLED."
            )
        else:
            print(
                "[SAFE MODE] Payload release is disabled."
            )

        state = "SURVEY"

        target_label = None
        target_bbox = None
        stale_count = 0
        payload_dropped = False
        lock_count = 0
        stable_label = None
        stable_label_count = 0

        last_detection_time = 0.0
        hold_start = None
        cooldown_until = 0.0

        last_processed_frame_time = 0.0
        last_ground = None
        lock_ground = None
        lock_time = 0.0

        last_status_time = 0.0

        pending_flag_ll = None
        pending_flag_conf = 0.0

        pid_forward = PID(
            KP, KI, KD,
            PID_OUTPUT_LIMIT,
            PID_INTEGRAL_LIMIT
        )

        pid_right = PID(
            KP, KI, KD,
            PID_OUTPUT_LIMIT,
            PID_INTEGRAL_LIMIT
        )

        rows = []

        start_time = time.monotonic()
        period = 1.0 / CONTROL_HZ

        while (
            running
            and time.monotonic() - start_time < TIMEOUT_S
        ):
            loop_start = time.monotonic()
            now = loop_start

            # ---------------------------------------------------------
            # TELEMETRY HEALTH
            # ---------------------------------------------------------

            healthy, health_message = pixhawk.telemetry_is_healthy()

            if not healthy:
                print(
                    f"[FAILSAFE] {health_message}"
                )

                pixhawk.stop_velocity()
                result_status = "TELEMETRY_FAILURE"
                break

            current_pose = pixhawk.get_latest()

            if current_pose is None:
                pixhawk.stop_velocity()
                time.sleep(0.02)
                continue

            # ---------------------------------------------------------
            # CAMERA HEALTH
            # ---------------------------------------------------------

            frame, frame_timestamp, camera_error = camera.get_latest()

            if frame is None or frame_timestamp is None:
                if camera_error:
                    print(
                        f"[camera] {camera_error}"
                    )

                pixhawk.stop_velocity()

                if STOP_ON_CAMERA_FAILURE:
                    result_status = "CAMERA_FAILURE"
                    break

                time.sleep(0.05)
                continue

            frame_age = now - frame_timestamp

            # EDITED: Check frame age BEFORE duplicate-frame handling.
            # This prevents an old frame from silently bypassing the
            # camera-failure failsafe.
            if frame_age > MAX_DETECTION_AGE_S:
                print(
                    f"[FAILSAFE] Camera frame stale "
                    f"({frame_age:.3f}s)."
                )

                pixhawk.stop_velocity()

                if STOP_ON_CAMERA_FAILURE:
                    result_status = "CAMERA_FAILURE"
                    break

                time.sleep(0.05)
                continue

            if frame_timestamp <= last_processed_frame_time:
                time.sleep(
                    max(
                        0.0,
                        period - (
                            time.monotonic() - loop_start
                        )
                    )
                )
                continue

            last_processed_frame_time = frame_timestamp

            # ---------------------------------------------------------
            # FRAME / TELEMETRY SYNCHRONIZATION
            # ---------------------------------------------------------

            frame_pose = pixhawk.pose_at(frame_timestamp)

            if frame_pose is None:
                print(
                    "[sync] No telemetry pose for this frame; "
                    "stopping velocity and skipping."
                )

                pixhawk.stop_velocity()

                time.sleep(
                    max(
                        0.0,
                        period - (
                            time.monotonic() - loop_start
                        )
                    )
                )

                continue

            try:
                detections = vision.process(frame)

            except Exception as exc:
                print(
                    f"[vision] Inference failed: {exc}"
                )

                detections = []

            now = time.monotonic()
            frame_age = now - frame_timestamp

            healthy, health_message = pixhawk.telemetry_is_healthy()

            if not healthy:
                print(
                    f"[FAILSAFE] {health_message} "
                    "after vision inference."
                )

                pixhawk.stop_velocity()
                result_status = "TELEMETRY_FAILURE"
                break

            current_pose = pixhawk.get_latest()

            if current_pose is None or frame_age > MAX_DETECTION_AGE_S:
                print(
                    f"[sync] Detection result too old "
                    f"({frame_age:.3f}s); stopping velocity."
                )

                pixhawk.stop_velocity()

                stale_count += 1

                if stale_count >= 20:
                    result_status = "CAMERA_FAILURE"
                    break

                time.sleep(
                    max(
                        0.0,
                        period - (
                            time.monotonic() - loop_start
                        )
                    )
                )

                continue

            stale_count = 0

            current_mode = pixhawk.get_mode()

            # ---------------------------------------------------------
            # PREVIEW
            # ---------------------------------------------------------

            if SHOW_PREVIEW:
                preview = frame.copy()

                for det in detections:
                    x1, y1, x2, y2 = det["bbox"]

                    color = (
                        (0, 255, 0)
                        if det["confidence"] >= MIN_LOCK_CONFIDENCE
                        else (0, 165, 255)
                    )

                    cv2.rectangle(
                        preview,
                        (x1, y1),
                        (x2, y2),
                        color,
                        2
                    )

                    text_label = (
                        f'{det["label"]} '
                        f'{det["confidence"]:.2f}'
                    )

                    cv2.putText(
                        preview,
                        text_label,
                        (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        color,
                        2
                    )

                    px, py = map(
                        int,
                        det["pixel"]
                    )

                    cv2.circle(
                        preview,
                        (px, py),
                        6,
                        (0, 0, 255),
                        -1
                    )

                cv2.putText(
                    preview,
                    (
                        f"STATE: {state} | "
                        f"MODE: {current_mode} | "
                        f"AGE: {frame_age:.2f}s"
                    ),
                    (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 0),
                    2
                )

                cv2.imshow(
                    "Real UAV Flag Vision",
                    preview
                )

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    running = False
                    break

            # =========================================================
            # SURVEY
            # =========================================================

            if state == "SURVEY":
                selected, sel_ll = None, None

                if now >= cooldown_until:
                    selected, sel_ll = pick_new_flag(
                        detections,
                        frame_pose,
                        (frame_w, frame_h)
                    )

                if selected is None:
                    lock_count = 0
                    lock_ground = None

                else:
                    same = (
                        lock_ground is not None
                        and math.hypot(
                            *ned_offset_m(
                                lock_ground[0],
                                lock_ground[1],
                                sel_ll[0],
                                sel_ll[1]
                            )
                        ) < SAME_FLAG_RADIUS_M
                    )

                    lock_count = (
                        lock_count + 1
                        if same else 1
                    )

                    lock_ground = sel_ll

                    if lock_count >= LOCK_FRAMES:
                        target_label = selected["label"]
                        target_bbox = selected["bbox"]

                        last_ground = sel_ll

                        last_detection_time = now
                        lock_time = now

                        state = "CENTER"
                        hold_start = None

                        pid_forward.reset()
                        pid_right.reset()

                        lock_count = 0
                        lock_ground = None

                        print(
                            f"[LOCK] New flag at "
                            f"{sel_ll[0]:.7f}, {sel_ll[1]:.7f}, "
                            f"confidence={selected['confidence']:.2f}"
                        )

                        pixhawk.set_mode(GUIDED_MODE)

            # =========================================================
            # CENTER
            # =========================================================

            elif state == "CENTER":

                if (
                    ENABLE_FLIGHT_CONTROL
                    and now - lock_time > GUIDED_GRACE_S
                    and current_mode is not None
                    and current_mode != GUIDED_MODE
                ):
                    print(
                        f"[ABORT] Mode is {current_mode}, "
                        "not GUIDED: control released."
                    )

                    pixhawk.stop_velocity()

                    state = "SURVEY"

                    target_label = None
                    target_bbox = None
                    last_ground = None

                    hold_start = None

                    lock_count = 0
                    lock_ground = None

                    cooldown_until = (
                        now + POST_REJECTION_COOLDOWN_S
                    )

                    pid_forward.reset()
                    pid_right.reset()

                    continue

                selected, sel_ll = pick_target(
                    detections,
                    frame_pose,
                    (frame_w, frame_h),
                    last_ground
                )

                if selected is None:
                    hold_start = None

                    if last_ground is not None:
                        gn, ge = ned_offset_m(
                            current_pose.lat,
                            current_pose.lon,
                            last_ground[0],
                            last_ground[1]
                        )

                        ef, er = ned_to_heading(
                            gn,
                            ge,
                            current_pose.yaw
                        )

                        pixhawk.send_body_velocity(
                            pid_forward.update(ef, now),
                            pid_right.update(er, now),
                            0.0
                        )

                        print(
                            "[CENTER] No detection, heading to "
                            f"last estimate: fwd={ef:+.1f}m "
                            f"right={er:+.1f}m"
                        )

                    else:
                        pixhawk.stop_velocity()

                    if now - last_detection_time > LOST_TIMEOUT_S:
                        print(
                            "[CENTER] Target lost; returning to survey."
                        )

                        pixhawk.stop_velocity()

                        if ALLOW_AUTO_RESUME:
                            pixhawk.set_mode(SURVEY_MODE)

                        state = "SURVEY"

                        target_label = None
                        target_bbox = None
                        last_ground = None

                        lock_count = 0
                        stable_label = None
                        stable_label_count = 0

                        pid_forward.reset()
                        pid_right.reset()

                else:
                    target_bbox = selected["bbox"]
                    last_ground = sel_ll
                    last_detection_time = now

                    # Displacement from CURRENT aircraft position
                    # to the projected target location.
                    gn, ge = ned_offset_m(
                        current_pose.lat,
                        current_pose.lon,
                        sel_ll[0],
                        sel_ll[1]
                    )

                    err_forward, err_right = ned_to_heading(
                        gn,
                        ge,
                        current_pose.yaw
                    )

                    error_magnitude = math.hypot(
                        err_forward,
                        err_right
                    )

                    # PID logic unchanged.
                    vx = pid_forward.update(
                        err_forward,
                        now
                    )

                    vy = pid_right.update(
                        err_right,
                        now
                    )

                    active_alt = current_pose.ground_height_m

                    if active_alt is None:
                        active_alt = current_pose.alt

                    vz = 0.0

                    if (
                        DESCEND
                        and active_alt > CENTERING_ALT_M
                        and error_magnitude < DESCEND_ONLY_IF_ERR_M
                    ):
                        vz = DESCENT_RATE_MPS

                        if (
                            active_alt
                            - DESCENT_RATE_MPS / CONTROL_HZ
                            < MIN_ALT_M
                        ):
                            vz = 0.0

                    if ENABLE_FLIGHT_CONTROL:
                        pixhawk.send_body_velocity(
                            vx,
                            vy,
                            vz
                        )

                    else:
                        print(
                            f"[DRY RUN] Velocity command "
                            f"vx={vx:+.2f}, "
                            f"vy={vy:+.2f}, "
                            f"vz={vz:+.2f} m/s"
                        )

                    at_centering_altitude = (
                        not DESCEND
                        or active_alt <= CENTERING_ALT_M + 1.0
                    )

                    if (
                        error_magnitude < CENTER_TOL_M
                        and at_centering_altitude
                    ):
                        hold_start = hold_start or now

                    else:
                        hold_start = None

                    held = (
                        0.0
                        if hold_start is None
                        else now - hold_start
                    )

                    print(
                        f"[CENTER] {target_label} "
                        f"conf={selected['confidence']:.2f} "
                        f"pixel={selected['pixel']} "
                        f"error_fwd={err_forward:+.2f}m "
                        f"error_right={err_right:+.2f}m "
                        f"|e|={error_magnitude:.2f}m "
                        f"cmd=({vx:+.2f},{vy:+.2f},{vz:+.2f}) "
                        f"alt={active_alt:.1f}m "
                        f"hold={held:.1f}s"
                    )

                    rows.append([
                        now - start_time,
                        frame_timestamp,
                        frame_age,
                        state,
                        target_label,
                        selected["confidence"],
                        selected["pixel"][0],
                        selected["pixel"][1],
                        err_forward,
                        err_right,
                        error_magnitude,
                        vx,
                        vy,
                        vz,
                        active_alt,
                        math.degrees(current_pose.yaw),
                    ])

                    if held >= CENTER_HOLD_S:
                        pending_flag_ll = (
                            last_ground
                            or (current_pose.lat, current_pose.lon)
                        )

                        pending_flag_conf = selected["confidence"]

                        pixhawk.stop_velocity()

                        gcs_prompt.start()

                        state = "AWAIT_GCS"

                        print(
                            "\n[GCS] FLAG DETECTED AND CENTERED"
                        )

                        print(
                            f"[GCS] Detection confidence: "
                            f"{pending_flag_conf:.2f}"
                        )

                        print(
                            "[GCS] Holding position while awaiting "
                            "operator decision."
                        )

            # =========================================================
            # AWAIT GCS
            # =========================================================

            elif state == "AWAIT_GCS":
                pixhawk.stop_velocity()

                decision, decision_source = gcs_prompt.poll(now)

                if decision is not None:

                    if decision in {"EGYPT", "NOT_EGYPT"}:
                        flag_ll = (
                            pending_flag_ll
                            or (current_pose.lat, current_pose.lon)
                        )

                        visited_pts.append(flag_ll)

                        with open(
                            Path(LOG_DIRECTORY) / "flags_found.jsonl",
                            "a",
                            encoding="utf-8"
                        ) as f:
                            f.write(
                                json.dumps({
                                    "time": time.time(),
                                    "decision": decision,
                                    "source": decision_source,
                                    "confidence": pending_flag_conf,
                                    "flag_lat": flag_ll[0],
                                    "flag_lon": flag_ll[1],
                                    "drone_lat": current_pose.lat,
                                    "drone_lon": current_pose.lon,
                                    "alt": (
                                        current_pose.ground_height_m
                                        if current_pose.ground_height_m is not None
                                        else current_pose.alt
                                    ),
                                }) + "\n"
                            )

                        print(
                            f"[LOG] {len(visited_pts)} "
                            "flag(s) handled so far"
                        )

                    if decision == "EGYPT":
                        print(
                            f"[GCS] Confirmed EGYPT "
                            f"({decision_source})."
                        )

                        if ENABLE_PAYLOAD_RELEASE and not payload_dropped:
                            print(
                                "[PAYLOAD] Release switch is enabled; "
                                "commanding servo sequence."
                            )

                            opened = pixhawk.servo(
                                DROP_SERVO_CH,
                                PWM_OPEN
                            )

                            if opened:
                                payload_dropped = True
                                try:
                                    time.sleep(SERVO_OPEN_DURATION_S)

                                finally:
                                    # EDITED: Ensure the servo receives
                                    # the close command after opening.
                                    pixhawk.servo(
                                        DROP_SERVO_CH,
                                        PWM_CLOSED
                                    )

                                result_status = (
                                    "EGYPT_CONFIRMED_PAYLOAD_RELEASE_COMMAND_SENT"
                                )

                            else:
                                result_status = (
                                    "EGYPT_CONFIRMED_RELEASE_NOT_SENT"
                                )

                        else:
                            print(
                                "[SAFE] Payload release is DISABLED "
                                "or already completed. No servo command was sent."
                            )

                            result_status = (
                                "EGYPT_CONFIRMED_RELEASE_DISABLED"
                            )

                        target_label = None
                        target_bbox = None
                        last_ground = None

                        pending_flag_ll = None
                        hold_start = None

                        lock_count = 0
                        lock_ground = None

                        stable_label = None
                        stable_label_count = 0

                        cooldown_until = (
                            now + POST_REJECTION_COOLDOWN_S
                        )

                        pid_forward.reset()
                        pid_right.reset()

                        if ALLOW_AUTO_RESUME:
                            pixhawk.set_mode(SURVEY_MODE)

                        state = "SURVEY"

                    elif decision == "NOT_EGYPT":
                        print(
                            f"[GCS] Flag rejected as non-Egyptian "
                            f"({decision_source}); resuming search."
                        )

                        state = "SURVEY"

                        target_label = None
                        target_bbox = None
                        last_ground = None

                        pending_flag_ll = None
                        hold_start = None

                        lock_count = 0
                        stable_label = None
                        stable_label_count = 0

                        cooldown_until = (
                            now + POST_REJECTION_COOLDOWN_S
                        )

                        lock_ground = None

                        pid_forward.reset()
                        pid_right.reset()

                        if ALLOW_AUTO_RESUME:
                            pixhawk.set_mode(SURVEY_MODE)

                    else:
                        print(
                            f"[GCS] Aborted ({decision_source}). "
                            "No payload release."
                        )

                        result_status = (
                            "ABORTED_AT_GCS_CONFIRMATION"
                        )

                        if ALLOW_AUTO_RESUME:
                            pixhawk.set_mode(SURVEY_MODE)

                        state = "DONE"
                        break

            # ---------------------------------------------------------
            # STATUS
            # ---------------------------------------------------------

            if now - last_status_time > 2.0:
                last_status_time = now

                status_alt = current_pose.ground_height_m

                if status_alt is None:
                    status_alt = current_pose.alt

                print(
                    f"[STATUS] state={state}, "
                    f"mode={current_mode}, "
                    f"alt={status_alt:.1f}m, "
                    f"detections={len(detections)}"
                )

            if state == "DONE":
                break

            time.sleep(
                max(
                    0.0,
                    period - (
                        time.monotonic() - loop_start
                    )
                )
            )

        # -------------------------------------------------------------
        # FINISH
        # -------------------------------------------------------------

        if state != "DONE" and result_status == "TIMEOUT":
            if not running:
                result_status = "STOPPED_BY_OPERATOR"

            elif time.monotonic() - start_time >= TIMEOUT_S:
                result_status = "TIMEOUT"

        print(
            f"\nRESULT: {result_status}"
        )

        output_csv = Path(LOG_DIRECTORY) / CSV_FILE

        with open(
            output_csv,
            "w",
            newline="",
            encoding="utf-8"
        ) as f:
            writer = csv.writer(f)

            writer.writerow([
                "elapsed_s",
                "frame_timestamp_monotonic",
                "frame_age_s",
                "state",
                "label",
                "confidence",
                "pixel_x",
                "pixel_y",
                "error_forward_m",
                "error_right_m",
                "error_magnitude_m",
                "cmd_vx_mps",
                "cmd_vy_mps",
                "cmd_vz_mps",
                "altitude_m",
                "yaw_deg",
            ])

            writer.writerows(rows)

        print(
            f"Log saved: {output_csv}"
        )

    finally:
        if pixhawk is not None:
            try:
                pixhawk.stop_velocity()
            except Exception:
                pass

            # Ensure the payload servo is commanded closed on exit
            # if payload control was enabled.
            if ENABLE_PAYLOAD_RELEASE:
                try:
                    pixhawk.servo(
                        DROP_SERVO_CH,
                        PWM_CLOSED
                    )
                except Exception:
                    pass

            pixhawk.stop()

        camera.stop()

        if SHOW_PREVIEW:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
