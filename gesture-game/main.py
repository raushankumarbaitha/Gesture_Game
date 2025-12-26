import time
import math
import cv2
import numpy as np
import pyautogui

# Prevent pyautogui fails from rapid key events
pyautogui.FAILSAFE = False

# -------------------------
# Gesture utilities
# -------------------------

def distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])

def is_fist(landmarks):
    """
    Simple fist: tips are near MCPs and curled towards palm.
    Uses distances between fingertip and MCP for 4 fingers (excluding thumb).
    """
    # Index(8,5), Middle(12,9), Ring(16,13), Pinky(20,17)
    pairs = [(8,5),(12,9),(16,13),(20,17)]
    dists = []
    for tip, mcp in pairs:
        tip_pt = landmarks[tip]
        mcp_pt = landmarks[mcp]
        dists.append(distance(tip_pt, mcp_pt))
    # Normalize distances by hand size (wrist to middle MCP)
    base = distance(landmarks[0], landmarks[9]) + 1e-6
    avg = sum(dists) / len(dists) / base
    return avg < 0.35  # threshold tuned empirically

def is_open_palm(landmarks):
    """
    Open palm: fingertips far from MCPs and spread.
    """
    pairs = [(8,5),(12,9),(16,13),(20,17)]
    dists = []
    for tip, mcp in pairs:
        tip_pt = landmarks[tip]
        mcp_pt = landmarks[mcp]
        dists.append(distance(tip_pt, mcp_pt))
    base = distance(landmarks[0], landmarks[9]) + 1e-6
    avg = sum(dists) / len(dists) / base
    # Also check finger spread (index-pinky base distance)
    spread = distance(landmarks[5], landmarks[17]) / base
    return (avg > 0.6) and (spread > 1.2)

def is_pinch(landmarks):
    """
    Pinch: thumb tip close to index tip.
    """
    thumb_tip = landmarks[4]
    index_tip = landmarks[8]
    base = distance(landmarks[0], landmarks[9]) + 1e-6
    d = distance(thumb_tip, index_tip) / base
    return d < 0.25

def hand_tilt(landmarks):
    """
    Returns signed tilt angle in degrees based on index MCP(5) to pinky MCP(17) line.
    Positive = right tilt, Negative = left tilt (from camera perspective).
    """
    p1 = landmarks[5]
    p2 = landmarks[17]
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    angle = math.degrees(math.atan2(dy, dx))
    # Normalize: when hand horizontal, angle ~0; tilt up/down shifts angle.
    return angle

def bbox_size(landmarks):
    xs = [p[0] for p in landmarks]
    ys = [p[1] for p in landmarks]
    return (max(xs) - min(xs)) * (max(ys) - min(ys))

# -------------------------
# MediaPipe Hands setup
# -------------------------
import mediapipe as mp
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

def to_xy(landmark, w, h):
    return (int(landmark.x * w), int(landmark.y * h))

# -------------------------
# Key control helpers
# -------------------------

class KeyController:
    def __init__(self):
        self.holding_right = False
        self.holding_left = False
        self.last_space_time = 0
        self.debounce_space = 0.7  # seconds

    def press_right_hold(self):
        if not self.holding_right:
            pyautogui.keyDown('right')
            self.holding_right = True

    def release_right(self):
        if self.holding_right:
            pyautogui.keyUp('right')
            self.holding_right = False

    def press_left_hold(self):
        if not self.holding_left:
            pyautogui.keyDown('left')
            self.holding_left = True

    def release_left(self):
        if self.holding_left:
            pyautogui.keyUp('left')
            self.holding_left = False

    def tap_left(self, duration=0.08):
        pyautogui.keyDown('left')
        time.sleep(duration)
        pyautogui.keyUp('left')

    def tap_right(self, duration=0.08):
        pyautogui.keyDown('right')
        time.sleep(duration)
        pyautogui.keyUp('right')

    def tap_space(self):
        now = time.time()
        if now - self.last_space_time >= self.debounce_space:
            pyautogui.press('space')
            self.last_space_time = now

    def release_all(self):
        self.release_left()
        self.release_right()

# -------------------------
# Main loop
# -------------------------

def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6
    )

    kc = KeyController()
    last_state = "idle"
    tilt_cooldown_time = 0
    tilt_cooldown = 0.25  # seconds between tilt taps
    visibility_timeout = 0.6
    last_seen_time = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Flip for more natural control (mirror)
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            # Process
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            gesture = "none"
            landmarks_px = None

            if results.multi_hand_landmarks and results.multi_handedness:
                hand_landmarks = results.multi_hand_landmarks[0]
                handedness = results.multi_handedness[0].classification[0].label  # 'Left' or 'Right'

                # Convert landmarks to pixel coordinates
                lm = [to_xy(hand_landmarks.landmark[i], w, h) for i in range(21)]
                landmarks_px = lm

                # Draw landmarks
                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_styles.get_default_hand_landmarks_style(),
                    mp_styles.get_default_hand_connections_style()
                )

                # Only use right hand for main controls by default (you can switch)
                if handedness == 'Right':
                    last_seen_time = time.time()
                    # Determine gesture
                    if is_pinch(lm):
                        gesture = "pinch"
                    elif is_fist(lm):
                        gesture = "fist"
                    elif is_open_palm(lm):
                        gesture = "open_palm"
                    else:
                        gesture = "idle"

                    # Tilt detect for nudges
                    angle = hand_tilt(lm)
                    # Show angle on screen
                    cv2.putText(frame, f"tilt:{angle:+.1f}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,0), 2)

                    now = time.time()
                    if now - tilt_cooldown_time > tilt_cooldown:
                        if angle > 20:
                            kc.tap_right(0.05)
                            tilt_cooldown_time = now
                        elif angle < -20:
                            kc.tap_left(0.05)
                            tilt_cooldown_time = now

                else:
                    gesture = "none"

            # Key mapping based on gesture
            if gesture == "open_palm":
                kc.press_right_hold()
                kc.release_left()
                last_state = "accelerate"
            elif gesture == "fist":
                kc.press_left_hold()
                kc.release_right()
                last_state = "brake"
            elif gesture == "pinch":
                kc.tap_space()
                # Keep previous holds to avoid abrupt stop unless hand disappears
            else:
                # If hand not seen for a moment, release keys
                if time.time() - last_seen_time > visibility_timeout:
                    kc.release_all()
                    last_state = "idle"

            # UI overlays
            cv2.putText(frame, f"gesture: {gesture}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
            cv2.putText(frame, f"state: {last_state}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,200,255), 2)
            if landmarks_px is not None:
                # Draw bounding box
                xs = [p[0] for p in landmarks_px]
                ys = [p[1] for p in landmarks_px]
                cv2.rectangle(frame, (min(xs)-10, min(ys)-10), (max(xs)+10, max(ys)+10), (100, 100, 255), 2)

            cv2.imshow("Gesture Controls - Hill Climb Racing", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

    finally:
        kc.release_all()
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()