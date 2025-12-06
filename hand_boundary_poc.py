# hand_boundary_poc.py
# Usage: python hand_boundary_poc.py
# Requires: opencv-python, numpy
# pip install opencv-python numpy

import cv2
import numpy as np
import time
from collections import deque

# ---------- Parameters (tune if needed) ----------
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# Virtual boundary (rectangle) - center box
BOX_W = 220
BOX_H = 160

# Distance thresholds in pixels (adjustable)
WARNING_DIST = 140  # <= this -> WARNING
DANGER_DIST = 50    # <= this -> DANGER (or inside box -> DANGER)

# Smoothing: how many past fingertip positions to average for stability
SMOOTHING_WINDOW = 5

# Morphology
KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7,7))

# Whether to show HSV calibration trackbars
SHOW_TRACKBARS = True

# Initial HSV skin-range (good starting point for many webcams)
h_lower, s_lower, v_lower = 0, 30, 60
h_upper, s_upper, v_upper = 25, 200, 255

# ---------- Helper functions ----------
def nothing(x): pass

def create_trackbars(win_name="HSV"):
    cv2.namedWindow(win_name)
    cv2.createTrackbar("H_low", win_name, h_lower, 180, nothing)
    cv2.createTrackbar("S_low", win_name, s_lower, 255, nothing)
    cv2.createTrackbar("V_low", win_name, v_lower, 255, nothing)
    cv2.createTrackbar("H_high", win_name, h_upper, 180, nothing)
    cv2.createTrackbar("S_high", win_name, s_upper, 255, nothing)
    cv2.createTrackbar("V_high", win_name, v_upper, 255, nothing)

def read_trackbar_values(win_name="HSV"):
    hl = cv2.getTrackbarPos("H_low", win_name)
    sl = cv2.getTrackbarPos("S_low", win_name)
    vl = cv2.getTrackbarPos("V_low", win_name)
    hh = cv2.getTrackbarPos("H_high", win_name)
    sh = cv2.getTrackbarPos("S_high", win_name)
    vh = cv2.getTrackbarPos("V_high", win_name)
    return (hl, sl, vl), (hh, sh, vh)

def largest_contour(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    if cv2.contourArea(c) < 2000:
        # too small to be a hand
        return None
    return c

def fingertip_from_contour(cnt):
    # centroid
    M = cv2.moments(cnt)
    if M["m00"] == 0:
        return None
    cx = int(M["m10"]/M["m00"])
    cy = int(M["m01"]/M["m00"])
    # find contour point farthest from centroid
    pts = cnt.reshape(-1, 2)
    dists = np.linalg.norm(pts - np.array([cx, cy]), axis=1)
    idx = np.argmax(dists)
    fx, fy = pts[idx]
    return (int(fx), int(fy)), (cx, cy)

def point_rect_distance(px, py, rx, ry, rw, rh):
    # rectangle defined by top-left (rx,ry) and width/height
    left, top, right, bottom = rx, ry, rx+rw, ry+rh
    # if inside rect -> distance 0
    if left <= px <= right and top <= py <= bottom:
        return 0
    # compute shortest distance to rectangle
    dx = max(left - px, 0, px - right)
    dy = max(top - py, 0, py - bottom)
    return int(np.hypot(dx, dy))

# ---------- Main ----------
def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    if not cap.isOpened():
        print("Could not open camera. Exiting.")
        return

    if SHOW_TRACKBARS:
        create_trackbars("HSV")

    fingertip_history = deque(maxlen=SMOOTHING_WINDOW)

    fps_time = time.time()
    fps_frames = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)  # mirror for natural interaction
        vis = frame.copy()

        # Read HSV params from trackbars if enabled
        if SHOW_TRACKBARS:
            (hl, sl, vl), (hh, sh, vh) = read_trackbar_values("HSV")
            lower = np.array([hl, sl, vl], dtype=np.uint8)
            upper = np.array([hh, sh, vh], dtype=np.uint8)
        else:
            lower = np.array([h_lower, s_lower, v_lower], dtype=np.uint8)
            upper = np.array([h_upper, s_upper, v_upper], dtype=np.uint8)

        # Convert to HSV and threshold
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, lower, upper)

        # Morphology: open then close to clean up
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, KERNEL, iterations=2)
        mask = cv2.GaussianBlur(mask, (7,7), 0)

        # Find largest contour (assumed hand)
        cnt = largest_contour(mask)
        fingertip_pt = None
        centroid = None

        if cnt is not None:
            # draw contour and convex hull for debugging/visual
            cv2.drawContours(vis, [cnt], -1, (0,255,0), 2)
            hull = cv2.convexHull(cnt)
            cv2.drawContours(vis, [hull], -1, (0,128,255), 2)

            res = fingertip_from_contour(cnt)
            if res is not None:
                (fx, fy), (cx, cy) = res
                centroid = (cx, cy)
                fingertip_pt = (fx, fy)
                # smoothing
                fingertip_history.append(fingertip_pt)
                avg_x = int(np.mean([p[0] for p in fingertip_history]))
                avg_y = int(np.mean([p[1] for p in fingertip_history]))
                fingertip_smoothed = (avg_x, avg_y)
                # visualize centroid and fingertip
                cv2.circle(vis, centroid, 5, (255, 0, 0), -1)
                cv2.circle(vis, fingertip_smoothed, 8, (0,0,255), -1)
                cv2.line(vis, centroid, fingertip_smoothed, (255, 0, 0), 1)
            else:
                fingertip_history.clear()
        else:
            fingertip_history.clear()

        # Virtual rectangle (centered)
        rx = int((FRAME_WIDTH - BOX_W) / 2)
        ry = int((FRAME_HEIGHT - BOX_H) / 2)
        rw = BOX_W
        rh = BOX_H

        # Default state
        state = "SAFE"
        box_color = (0, 200, 0)  # green

        # Compute distance and state
        if fingertip_history:
            fingertip_smoothed = (int(np.mean([p[0] for p in fingertip_history])),
                                  int(np.mean([p[1] for p in fingertip_history])))
            dist = point_rect_distance(fingertip_smoothed[0], fingertip_smoothed[1], rx, ry, rw, rh)

            if dist == 0 or dist <= DANGER_DIST:
                state = "DANGER"
                box_color = (0, 0, 255)
            elif dist <= WARNING_DIST:
                state = "WARNING"
                box_color = (0, 165, 255)
            else:
                state = "SAFE"
                box_color = (0, 200, 0)

            # small debug text: distance
            cv2.putText(vis, f"dist: {dist}px", (10,40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200,200,200), 2)
        else:
            cv2.putText(vis, "No hand detected", (10,40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200,200,200), 2)

        # Draw rectangle with state color
        thickness = 3
        alpha = 0.15
        overlay = vis.copy()
        cv2.rectangle(overlay, (rx, ry), (rx+rw, ry+rh), box_color, -1)
        # overlay with transparency
        cv2.addWeighted(overlay, alpha, vis, 1-alpha, 0, vis)
        cv2.rectangle(vis, (rx, ry), (rx+rw, ry+rh), box_color, thickness)

        # Show state text
        state_color = box_color
        cv2.putText(vis, state, (10,80), cv2.FONT_HERSHEY_DUPLEX, 1.4, state_color, 3)

        # DANGER DANGER flashing message when danger
        if state == "DANGER":
            # flashing effect
            if int(time.time() * 2) % 2 == 0:
                msg = "DANGER DANGER"
                (tw, th), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_DUPLEX, 2.0, 4)
                x = int((FRAME_WIDTH - tw) / 2)
                y = ry - 20 if ry - 20 > th else FRAME_HEIGHT - 30
                cv2.putText(vis, msg, (x, y), cv2.FONT_HERSHEY_DUPLEX, 2.0, (0,0,255), 5)

        # FPS counter
        fps_frames += 1
        if (time.time() - fps_time) >= 1.0:
            fps = fps_frames / (time.time() - fps_time)
            fps_time = time.time()
            fps_frames = 0
            fps_text = f"FPS: {fps:.1f}"
            cv2.putText(vis, fps_text, (10, FRAME_HEIGHT - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 2)
        else:
            # placeholder so layout stable
            cv2.putText(vis, "FPS: --", (10, FRAME_HEIGHT - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)

        # Show mask for debugging in a small window (optional)
        mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        small_mask = cv2.resize(mask_bgr, (int(FRAME_WIDTH/4), int(FRAME_HEIGHT/4)))
        vis[0:small_mask.shape[0], FRAME_WIDTH-small_mask.shape[1]:FRAME_WIDTH] = small_mask

        cv2.imshow("Hand Boundary POC", vis)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC to quit
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
