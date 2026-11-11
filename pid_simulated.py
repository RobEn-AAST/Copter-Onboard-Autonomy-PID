"""
PID centering test against ArduCopter SITL with a VIRTUAL flag (no video).

Flow (same as the real mission):
  1. SURVEY : the drone flies its normal mission (AUTO). The script only WATCHES: each loop it asks
              "would a down-looking camera at the drone's current pose see the flag?" (flag_to_pixel).
  2. LOCK   : once the flag is inside the simulated image for LOCK_FRAMES frames in a row,
              the script switches AUTO -> GUIDED.
  3. CENTER : pixel -> error in metres -> PID -> real MAVLink velocity commands (heading held).
              If the flag is lost for LOST_TIMEOUT_S, go back to the survey mode and keep watching.
  4. DROP   : centered within tolerance for CENTER_HOLD_S -> assume Egypt -> servo release,
              then return to the survey mode.

Setup: load a mission in Mission Planner whose path passes within ~20 m of FLAG_LATLON, take off, start AUTO.
"""
import collections
import csv
import math
import random
import time

import numpy as np
from pymavlink import mavutil

# ----------------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------------
URL = "udpin:0.0.0.0:14553"

# Virtual flag position. Option A: fixed coordinates beside your mission path.
FLAGS = [                                   # (label, (lat, lon)): the label is what "classification" returns
    ("Egypt", (29.8192522, 30.8295317)),
    ("Yemen", (29.8195582, 30.8295760)),
    ("Syria", (29.8192289, 30.8289698)),
]
TARGET_LABEL = "Egypt"
visited = set()                             # indices of flags already handled

# Virtual camera (same focal length as your real one; principal point forced to the image centre)
FRAME_W, FRAME_H = 3840, 2160
FX, FY = 3325.0, 3325.0
CX, CY = FRAME_W / 2, FRAME_H / 2

# Realism knobs
PIXEL_NOISE_PX = 3.0
LATENCY_S = 0.15
DETECT_DROP_PROB = 0.05

# Lock / lost
LOCK_FRAMES = 5
LOST_TIMEOUT_S = 5.0

# PID
KP, KI, KD = 0.6, 0.02, 0.25
MAX_VEL = 2.0
CENTER_TOL_M = 0.7
CENTER_HOLD_S = 1.0

# Altitude behaviour
DESCEND = False
CLASSIFY_ALT_M = 20.0
MIN_ALT_M = 12.0
DESCENT_RATE = 1.0
DESCEND_ONLY_IF_ERR_M = 3.0

SURVEY_MODE = "AUTO"               # mode that flies the survey ("LOITER" if you have no mission)
DROP_SERVO_CH, PWM_CLOSED, PWM_OPEN = 7, 1100, 1900
LOOP_HZ = 20.0
TIMEOUT_S = 600.0
CSV_FILE = "pid_test_log.csv"


# ----------------------------------------------------------------------------
class PID:
    def __init__(self, kp, ki, kd, out_limit, i_limit=1.0):
        self.kp, self.ki, self.kd, self.out_limit, self.i_limit = kp, ki, kd, out_limit, i_limit
        self.i = 0.0
        self.prev_err = self.prev_t = None
        self.d_filt = 0.0
        self.p = self.i_term = self.d = 0.0

    def update(self, err, t):
        d = 0.0
        if self.prev_t is not None:
            dt = max(t - self.prev_t, 1e-3)
            self.d_filt = 0.7 * self.d_filt + 0.3 * (err - self.prev_err) / dt
            d = self.d_filt
            lim = self.i_limit / max(self.ki, 1e-6)
            self.i = float(np.clip(self.i + err * dt, -lim, lim))
        self.prev_err, self.prev_t = err, t
        self.p, self.i_term, self.d = self.kp * err, self.ki * self.i, self.kd * d
        return float(np.clip(self.p + self.i_term + self.d, -self.out_limit, self.out_limit))


def rot_body_to_ned(roll, pitch, yaw):
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array([
        [cp * cy, sr * sp * cy - cr * sy, cr * sp * cy + sr * sy],
        [cp * sy, sr * sp * sy + cr * cy, cr * sp * sy - sr * cy],
        [-sp,     sr * cp,                cr * cp],
    ])


def ned_offset(lat1, lon1, lat2, lon2):
    return ((lat2 - lat1) * 111320.0,
            (lon2 - lon1) * 111320.0 * math.cos(math.radians((lat1 + lat2) / 2)))


def flag_to_pixel(flag_ll, pose):
    """Where does the virtual camera see the flag? (u, v) or None if outside the image."""
    dn, de = ned_offset(pose["lat"], pose["lon"], flag_ll[0], flag_ll[1])
    fwd, right, down = rot_body_to_ned(pose["roll"], pose["pitch"], pose["yaw"]).T @ np.array([dn, de, pose["alt"]])
    if down <= 1e-3:
        return None
    u = CX + FX * right / down
    v = CY - FY * fwd / down
    if not (0 <= u < FRAME_W and 0 <= v < FRAME_H):
        return None
    return u, v


def pixel_to_err(u, v, img_pose, cur_yaw):
    """Pixel -> ground error (fwd, right) in the CURRENT heading frame, with the tilt at image time removed."""
    ray = np.array([(u - CX) / FX, (v - CY) / FY, 1.0])
    ray_body = np.array([-ray[1], ray[0], ray[2]])
    ned = rot_body_to_ned(img_pose["roll"], img_pose["pitch"], img_pose["yaw"]) @ ray_body
    t = img_pose["alt"] / ned[2]
    n, e = t * ned[0], t * ned[1]
    return (n * math.cos(cur_yaw) + e * math.sin(cur_yaw),
            -n * math.sin(cur_yaw) + e * math.cos(cur_yaw))


# ----------------------------------------------------------------------------
class Link:
    def __init__(self):
        self.m = mavutil.mavlink_connection(URL, source_system=255)
        self.m.wait_heartbeat()
        print(f"heartbeat ok (sys={self.m.target_system})")
        for mid, hz in ((mavutil.mavlink.MAVLINK_MSG_ID_ATTITUDE, 20),
                        (mavutil.mavlink.MAVLINK_MSG_ID_GLOBAL_POSITION_INT, 10)):
            self.m.mav.command_long_send(self.m.target_system, self.m.target_component,
                                         mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL, 0,
                                         mid, int(1e6 / hz), 0, 0, 0, 0, 0)
        self.m.mav.request_data_stream_send(self.m.target_system, self.m.target_component,
                                            mavutil.mavlink.MAV_DATA_STREAM_ALL, 10, 1)
        self.pose = dict(lat=0.0, lon=0.0, alt=0.0, roll=0.0, pitch=0.0, yaw=0.0)
        self.have_pos = self.have_att = False

    def poll(self):
        while True:
            msg = self.m.recv_match(blocking=False)
            if msg is None:
                return
            ty = msg.get_type()
            if ty == "ATTITUDE":
                self.pose.update(roll=msg.roll, pitch=msg.pitch, yaw=msg.yaw)
                self.have_att = True
            elif ty == "GLOBAL_POSITION_INT":
                self.pose.update(lat=msg.lat / 1e7, lon=msg.lon / 1e7, alt=msg.relative_alt / 1000.0)
                self.have_pos = True

    def wait_ready(self):
        t = time.time()
        while not (self.have_pos and self.have_att):
            self.poll()
            time.sleep(0.05)
            if time.time() - t > 15:
                raise RuntimeError("no ATTITUDE/GLOBAL_POSITION_INT (check stream rates / port)")

    def set_mode(self, mode):
        print(f">>> mode -> {mode}")
        self.m.set_mode(mode)

    def vel(self, vx, vy, vz=0.0):

        TYPE_MASK = (
            1 | 2 | 4 |       # Ignore position
            64 | 128 | 256 |  # Ignore acceleration
            1024              # Ignore yaw, use yaw rate
        )

        self.m.mav.set_position_target_local_ned_send(
            0,
            self.m.target_system,
            self.m.target_component,
            mavutil.mavlink.MAV_FRAME_BODY_OFFSET_NED,
            TYPE_MASK,
            0, 0, 0,          # Position ignored
            vx, vy, vz,       # Velocity controlled
            0, 0, 0,          # Acceleration ignored
            0, 0               # Yaw ignored, yaw rate = 0
        )

    def servo(self, ch, pwm):
        self.m.mav.command_long_send(self.m.target_system, self.m.target_component,
                                     mavutil.mavlink.MAV_CMD_DO_SET_SERVO, 0, ch, pwm, 0, 0, 0, 0, 0)

def best_visible(pose):
    best = None
    for i, (label, ll) in enumerate(FLAGS):
        if i in visited:
            continue
        p = flag_to_pixel(ll, pose)
        if p is None:
            continue
        if abs(p[0]-CX) > 0.45*FRAME_W or abs(p[1]-CY) > 0.45*FRAME_H: continue
        d = math.hypot(p[0] - CX, p[1] - CY)
        if best is None or d < best[2]:
            best = (i, p, d)
    return None if best is None else (best[0], best[1])

# ----------------------------------------------------------------------------
def main():
    link = Link()
    link.wait_ready()
    start = dict(link.pose)
    if start["alt"] < 5.0:
        raise RuntimeError(f"drone is at {start['alt']:.1f} m: take off and start the survey first")

    for i, (lab, ll) in enumerate(FLAGS):
        dn, de = ned_offset(start["lat"], start["lon"], ll[0], ll[1])
        print(f"flag {i} {lab}: {dn:+.1f} m N, {de:+.1f} m E ({math.hypot(dn, de):.1f} m from the drone)")
    target, seen_idx, found = None, None, []

    state = "SURVEY"
    pid_f = pid_r = None
    history = collections.deque()
    rows, hold_start, seen, last_seen_t = [], None, 0, 0.0
    t0 = last_status = time.time()
    period = 1.0 / LOOP_HZ
    result = "TIMEOUT"

    while time.time() - t0 < TIMEOUT_S:
        tl = time.time()
        link.poll()
        now = time.time()
        pose = dict(link.pose)
        history.append((now, pose))
        while history and now - history[0][0] > LATENCY_S + 1.0:
            history.popleft()
        delayed = next((p for (t, p) in reversed(history) if now - t >= LATENCY_S), history[0][1])
        unv = [i for i in range(len(FLAGS)) if i not in visited]
        if not unv:
            result = "ALL_VISITED"
            break
        ref = target if target is not None else min(
            unv, key=lambda i: math.hypot(*ned_offset(pose["lat"], pose["lon"], *FLAGS[i][1])))
        flag_ll = FLAGS[ref][1]                    # used only for the TRUE error and status prints
        tn, te = ned_offset(pose["lat"], pose["lon"], flag_ll[0], flag_ll[1])
        t_fwd = tn * math.cos(pose["yaw"]) + te * math.sin(pose["yaw"])
        t_right = -tn * math.sin(pose["yaw"]) + te * math.cos(pose["yaw"])
        t_err = math.hypot(t_fwd, t_right)

        cand = best_visible(delayed) if state == "SURVEY" else None
        if state == "SURVEY":
            px = None if (cand is None or random.random() < DETECT_DROP_PROB) else cand[1]
        else:
            raw = flag_to_pixel(FLAGS[target][1], delayed)
            px = None if (raw is None or random.random() < DETECT_DROP_PROB) else raw
            
        # ------------------------------------------------------------ SURVEY: watch only
        if state == "SURVEY":
            if now - last_status > 2.0:
                last_status = now
                print(f"[survey] flag {t_err:5.1f} m away | rel. to heading fwd={t_fwd:+6.1f} right={t_right:+6.1f} "
                      f"(visible limits fwd +-{FRAME_H / 2 / FY * pose['alt']:.0f}, right +-{FRAME_W / 2 / FX * pose['alt']:.0f}) "
                      f"| seen {seen}/{LOCK_FRAMES}")
            if px is None:
                seen, seen_idx = 0, None
            else:
                seen = seen + 1 if cand[0] == seen_idx else 1
                seen_idx = cand[0]
                if seen >= LOCK_FRAMES:
                    target = cand[0]
                    print(f"locked on flag {target} ({FLAGS[target][0]})")
                    link.set_mode("GUIDED")
                    pid_f, pid_r = PID(KP, KI, KD, MAX_VEL), PID(KP, KI, KD, MAX_VEL)
                    hold_start, last_seen_t, state = None, now, "CENTER"
                    print(f"flag seen for {LOCK_FRAMES} frames -> GUIDED, PID on")
            time.sleep(max(0, period - (time.time() - tl)))
            continue

        # ------------------------------------------------------------ CENTER: PID
        if px is None:
            link.vel(0, 0, 0)                                   
            hold_start = None
            print(f"t={now - t0:6.1f}  (no detection) true_err={t_err:5.2f} m")
            if now - last_seen_t > LOST_TIMEOUT_S:
                print(f"flag lost for {LOST_TIMEOUT_S}s -> back to {SURVEY_MODE}")
                link.set_mode(SURVEY_MODE)
                state, seen, seen_idx, target = "SURVEY", 0, None, None
            time.sleep(max(0, period - (time.time() - tl)))
            continue

        last_seen_t = now
        u = px[0] + random.gauss(0, PIXEL_NOISE_PX)
        v = px[1] + random.gauss(0, PIXEL_NOISE_PX)
        err_fwd, err_right = pixel_to_err(u, v, delayed, pose["yaw"])
        err = math.hypot(err_fwd, err_right)

        vx = pid_f.update(err_fwd, now)
        vy = pid_r.update(err_right, now)
        vz = 0.0
        if DESCEND and pose["alt"] > CLASSIFY_ALT_M and err < DESCEND_ONLY_IF_ERR_M:
            vz = DESCENT_RATE
            if pose["alt"] - DESCENT_RATE * 0.1 < MIN_ALT_M:
                vz = 0.0
        link.vel(vx, vy, vz)

        at_alt = (not DESCEND) or pose["alt"] <= CLASSIFY_ALT_M + 1.0
        if err < CENTER_TOL_M and at_alt:
            hold_start = hold_start or now
        else:
            hold_start = None
        held = 0.0 if hold_start is None else now - hold_start

        print(f"t={now - t0:6.1f}  px=({u:5.0f},{v:5.0f})  meas fwd={err_fwd:+6.2f} right={err_right:+6.2f} |e|={err:5.2f}"
              f" | TRUE fwd={t_fwd:+6.2f} right={t_right:+6.2f} |e|={t_err:5.2f}"
              f" | cmd vx={vx:+5.2f} vy={vy:+5.2f} vz={vz:+4.1f} | alt={pose['alt']:5.1f}"
              f" yaw={math.degrees(pose['yaw']):+6.1f} roll={math.degrees(pose['roll']):+5.1f}"
              f" pitch={math.degrees(pose['pitch']):+5.1f} | hold={held:.1f}")
        rows.append([now - t0, err_fwd, err_right, t_fwd, t_right, t_err, vx, vy, vz, pose["alt"],
                     math.degrees(pose["yaw"])])

        if held >= CENTER_HOLD_S:
            label = FLAGS[target][0]                 # stands in for the classifier's answer
            visited.add(target)
            found.append((label, round(pose["lat"], 7), round(pose["lon"], 7), round(t_err, 2)))
            print(f"CLASSIFIED: {label} at ({pose['lat']:.7f}, {pose['lon']:.7f}), true offset {t_err:.2f} m")
            link.vel(0, 0, 0)
            if label == TARGET_LABEL:
                print("EGYPT: releasing payload, then LAND")
                link.servo(DROP_SERVO_CH, PWM_OPEN)
                time.sleep(1.0)
                link.servo(DROP_SERVO_CH, PWM_CLOSED)
                link.set_mode("LAND")
                result = "EGYPT_DROPPED"
                break
            print(f"not Egypt: logged, back to {SURVEY_MODE}")

            link.vel(0, 0, 0)
            link.set_mode(SURVEY_MODE)

            state = "SURVEY"
            target = None
            seen = 0
            seen_idx = None
            hold_start = None
            last_seen_t = 0.0
            pid_f = pid_r = None
        time.sleep(max(0, period - (time.time() - tl)))

    link.vel(0, 0, 0)
    link.poll()
    p = dict(link.pose)
    tn, te = ned_offset(p["lat"], p["lon"], flag_ll[0], flag_ll[1])
    print("\n" + "=" * 70)
    print(f"RESULT: {result}   final true distance to flag = {math.hypot(tn, te):.2f} m   alt={p['alt']:.1f} m")
    print("found flags (label, lat, lon, final offset m):")
    for f_ in found:
        print("  ", f_)
    if result not in ("EGYPT_DROPPED", "ALL_VISITED") and state == "CENTER":
        link.set_mode(SURVEY_MODE)

    with open(CSV_FILE, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "meas_fwd", "meas_right", "true_fwd", "true_right", "true_err", "vx", "vy", "vz", "alt", "yaw_deg"])
        w.writerows(rows)
    print(f"log saved to {CSV_FILE}")
    try:
        import matplotlib.pyplot as plt
        a = np.array(rows)
        fig, ax = plt.subplots(3, 1, sharex=True)
        ax[0].plot(a[:, 0], a[:, 3], label="true fwd")
        ax[0].plot(a[:, 0], a[:, 4], label="true right")
        ax[0].plot(a[:, 0], a[:, 5], "k--", label="|err|")
        ax[0].axhline(CENTER_TOL_M, color="r", ls=":")
        ax[0].set_ylabel("m")
        ax[0].legend()
        ax[1].plot(a[:, 0], a[:, 6], label="vx")
        ax[1].plot(a[:, 0], a[:, 7], label="vy")
        ax[1].set_ylabel("m/s")
        ax[1].legend()
        ax[2].plot(a[:, 0], a[:, 10])
        ax[2].set_ylabel("yaw deg")
        ax[2].set_xlabel("s")
        plt.show()
    except Exception:
        pass


if __name__ == "__main__":
    main()