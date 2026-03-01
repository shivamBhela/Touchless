"""
core.py  —  Shared utilities. Optimised for 30fps (no per-line frame copies).
"""
import os, math, json, joblib, urllib.request, threading
import numpy as np
import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker, HandLandmarkerOptions, HandLandmarkerResult, RunningMode
)

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
MODEL_FILE  = os.path.join(BASE_DIR, "hand_landmarker.task")
CLF_FILE    = os.path.join(BASE_DIR, "gesture_classifier.joblib")
META_FILE   = os.path.join(BASE_DIR, "gesture_meta.json")
SAMPLES_DIR = os.path.join(BASE_DIR, "samples")
MODEL_URL   = ("https://storage.googleapis.com/mediapipe-models/"
               "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")
os.makedirs(SAMPLES_DIR, exist_ok=True)

# ── Gestures ──────────────────────────────────────────────────────────────────
GESTURES = {
    "fist":      {"label":0,"action":"drag",   "color":(0,0,255),   "desc":"Fist — Grab/Drag"},
    "pinch":     {"label":1,"action":"volume", "color":(0,200,255), "desc":"Pinch — Volume"},
    "peace":     {"label":2,"action":"rclick", "color":(180,0,180), "desc":"Peace — Right Click"},
    "point":     {"label":3,"action":"cursor", "color":(255,120,0), "desc":"Point — Cursor"},
    "open_palm": {"label":4,"action":"release","color":(0,255,100), "desc":"Open Palm — Release"},
    "thumbs_up": {"label":5,"action":"custom", "color":(0,220,255), "desc":"Thumbs Up — Custom"},
}
LABEL_TO_NAME = {v["label"]: k for k,v in GESTURES.items()}
NUM_CLASSES   = len(GESTURES)

# ── Model download ────────────────────────────────────────────────────────────
def ensure_model():
    if os.path.exists(MODEL_FILE):
        return
    print("Downloading hand landmark model (~9 MB, one-time)...")
    def prog(c, bs, tot):
        print(f"\r  {min(c*bs*100//max(tot,1),100)}%", end="", flush=True)
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_FILE, prog)
        print("\nModel ready.")
    except Exception as e:
        print(f"\nDownload failed: {e}\nURL: {MODEL_URL}\nSave to: {MODEL_FILE}")
        raise SystemExit(1)

# ── Feature extraction ────────────────────────────────────────────────────────
def landmarks_to_feature(lm_list):
    if not lm_list or len(lm_list) < 21:
        return None
    coords = np.array([[lm.x, lm.y, lm.z] for lm in lm_list], dtype=np.float32)
    coords -= coords[0]                       # translate wrist to origin
    scale = np.linalg.norm(coords[9])
    if scale < 1e-6:
        return None
    coords /= scale                           # normalise by palm size
    return coords.flatten()                   # (63,)

# ── Thread-safe latest result ─────────────────────────────────────────────────
class LatestResult:
    def __init__(self): self._lock=threading.Lock(); self._val=None
    def set(self,v):
        with self._lock: self._val=v
    def get(self):
        with self._lock: return self._val

# ── MediaPipe detector ────────────────────────────────────────────────────────
def build_detector(callback):
    ensure_model()
    return HandLandmarker.create_from_options(HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_FILE),
        running_mode=RunningMode.LIVE_STREAM,
        num_hands=1,
        min_hand_detection_confidence=0.65,
        min_hand_presence_confidence=0.55,
        min_tracking_confidence=0.55,
        result_callback=callback,
    ))

# ── Classifier I/O ────────────────────────────────────────────────────────────
def save_classifier(clf, label_names):
    joblib.dump(clf, CLF_FILE)
    with open(META_FILE,"w") as f: json.dump({"label_names":label_names},f)
    print(f"Classifier saved → {CLF_FILE}")

def load_classifier():
    if not os.path.exists(CLF_FILE): return None, None
    clf = joblib.load(CLF_FILE)
    with open(META_FILE) as f: meta=json.load(f)
    return clf, meta["label_names"]

# ── Drawing — OPTIMISED (zero frame.copy() per line) ─────────────────────────
FINGER_COLORS = {
    "thumb":  (0,  0,  255), "index":  (255,80, 0  ),
    "middle": (0,  255,80 ), "ring":   (0,  220,255),
    "pinky":  (180,0,  180),
}
FINGER_IDS = {
    "thumb": [1,2,3,4],   "index": [5,6,7,8],
    "middle":[9,10,11,12],"ring":  [13,14,15,16],
    "pinky": [17,18,19,20],
}
PALM_IDS = [0,1,5,9,13,17]

def glow_line(frame, p1, p2, color, t=2):
    """Fast glow: thick dark line + thin bright line. No frame.copy()."""
    dark = (color[0]//4, color[1]//4, color[2]//4)
    cv2.line(frame, p1, p2, dark,  t+5, cv2.LINE_AA)
    cv2.line(frame, p1, p2, color, t,   cv2.LINE_AA)

def glow_circle(frame, c, r, color):
    """Fast glow circle. No frame.copy()."""
    dark = (color[0]//4, color[1]//4, color[2]//4)
    cv2.circle(frame, c, r+4, dark,  -1, cv2.LINE_AA)
    cv2.circle(frame, c, r,   color, -1, cv2.LINE_AA)

def hud_text(frame, text, pos, color=(0,230,200), scale=0.5, thickness=1):
    cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, (0,0,0), thickness+2, cv2.LINE_AA)
    cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color,   thickness,   cv2.LINE_AA)

def draw_skeleton(frame, lm_list, h, w):
    pts = {i:(int(lm_list[i].x*w), int(lm_list[i].y*h)) for i in range(21)}
    for i in range(len(PALM_IDS)-1):
        glow_line(frame, pts[PALM_IDS[i]], pts[PALM_IDS[i+1]], (80,200,200), 1)
    for fname, ids in FINGER_IDS.items():
        col = FINGER_COLORS[fname]
        for j in range(len(ids)-1):
            glow_line(frame, pts[ids[j]], pts[ids[j+1]], col, 2)
        for k,lid in enumerate(ids):
            glow_circle(frame, pts[lid], 6 if k==len(ids)-1 else 4, col)
    glow_circle(frame, pts[0], 7, (0,255,220))
    return pts

def hud_corners(frame, color=(0,220,180), L=40):
    h,w = frame.shape[:2]
    for (cx,cy),(dx,dy) in [((20,20),(1,1)),((w-20,20),(-1,1)),
                             ((20,h-20),(1,-1)),((w-20,h-20),(-1,-1))]:
        cv2.line(frame,(cx,cy),(cx+dx*L,cy),color,2)
        cv2.line(frame,(cx,cy),(cx,cy+dy*L),color,2)

def scanline_tint(frame):
    """Fast scanline: single in-place op. No np.zeros_like or addWeighted."""
    frame[::6] = (frame[::6] * 0.7).astype(np.uint8)

def draw_panel(frame, x1, y1, x2, y2, alpha=0.72):
    """Fast semi-transparent rectangle. Single slice op."""
    roi = frame[y1:y2, x1:x2]
    dark = np.full_like(roi, (8, 8, 18))
    frame[y1:y2, x1:x2] = cv2.addWeighted(dark, alpha, roi, 1-alpha, 0)