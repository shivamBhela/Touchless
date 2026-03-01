"""
╔══════════════════════════════════════════════════════════════════╗
║  GESTURE TRAINER  —  Step 1                                      ║
║                                                                  ║
║  1→6      Select gesture to record                               ║
║  SPACE    Hold to record live samples                            ║
║  I        Import photos from a folder                            ║
║  T        Train the model when done                              ║
║  D        Delete samples for current gesture                     ║
║  Q        Quit                                                   ║
╚══════════════════════════════════════════════════════════════════╝
"""
import cv2, numpy as np, os, sys, time, glob, math
from collections import deque
import mediapipe as mp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import (
    GESTURES, LABEL_TO_NAME, SAMPLES_DIR,
    build_detector, LatestResult, landmarks_to_feature,
    save_classifier, draw_skeleton, hud_text, hud_corners,
    scanline_tint, draw_panel, glow_circle
)

# ── Training ──────────────────────────────────────────────────────────────────
from sklearn.neural_network  import MLPClassifier
from sklearn.preprocessing   import StandardScaler
from sklearn.pipeline        import Pipeline
from sklearn.model_selection import cross_val_score

def load_all_samples():
    X, y = [], []
    for gname, ginfo in GESTURES.items():
        path = os.path.join(SAMPLES_DIR, f"{gname}.npy")
        if os.path.exists(path):
            data = np.load(path)
            X.append(data); y.extend([ginfo["label"]] * len(data))
            print(f"  {gname:12s}: {len(data):4d} samples")
    return (np.vstack(X), np.array(y)) if X else (None, None)

def train_model():
    print("\n── Training ──────────────────────────────────")
    X, y = load_all_samples()
    if X is None:      print("No samples found. Record first!"); return False
    if len(set(y))<2:  print("Need at least 2 gesture classes."); return False

    classes    = sorted(set(y))
    label_names= [LABEL_TO_NAME[i] for i in classes]
    print(f"  Samples: {len(X)}  |  Classes: {label_names}")

    clf = Pipeline([
        ("scaler", StandardScaler()),
        ("mlp",    MLPClassifier(
            hidden_layer_sizes=(128,64), activation="relu", max_iter=500,
            random_state=42, early_stopping=True,
            validation_fraction=0.15, n_iter_no_change=20,
        ))
    ])
    if len(X) >= 20:
        cv = min(5, len(classes)*2)
        scores = cross_val_score(clf, X, y, cv=cv, scoring="accuracy")
        print(f"  Cross-val: {scores.mean()*100:.1f}% ± {scores.std()*100:.1f}%")

    clf.fit(X, y)
    save_classifier(clf, label_names)
    print("  Done! Run gesture_controller.py\n")
    return True

# ── Photo import ──────────────────────────────────────────────────────────────
def import_from_folder(gesture_name, folder_path):
    from mediapipe.tasks.python.vision import (
        HandLandmarker as HL, HandLandmarkerOptions as HLO, RunningMode as RM)
    from mediapipe.tasks.python import BaseOptions
    from core import MODEL_FILE, ensure_model
    ensure_model()
    det = HL.create_from_options(HLO(
        base_options=BaseOptions(model_asset_path=MODEL_FILE),
        running_mode=RM.IMAGE, num_hands=1,
        min_hand_detection_confidence=0.5))
    feats = []
    paths = (glob.glob(os.path.join(folder_path,"*.jpg")) +
             glob.glob(os.path.join(folder_path,"*.jpeg")) +
             glob.glob(os.path.join(folder_path,"*.png")))
    for p in paths:
        bgr = cv2.imread(p)
        if bgr is None: continue
        res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                  data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        if res.hand_landmarks:
            fv = landmarks_to_feature(res.hand_landmarks[0])
            if fv is not None: feats.append(fv)
    det.close()
    print(f"  {len(feats)} features from {len(paths)} images")
    return feats

# ── HUD drawing ───────────────────────────────────────────────────────────────
def draw_menu(frame, current_g, sample_counts):
    h, w = frame.shape[:2]
    draw_panel(frame, 0, 0, 262, h, alpha=0.78)
    cv2.line(frame, (262,0),(262,h),(0,170,150),1)

    hud_text(frame, "GESTURE TRAINER", (10,30), (0,230,200), 0.62, 1)
    cv2.line(frame,(8,44),(254,44),(0,80,80),1)

    for i,(gname,ginfo) in enumerate(GESTURES.items()):
        y       = 72 + i*52
        count   = sample_counts.get(gname,0)
        sel     = (gname == current_g)
        col     = (0,255,180) if sel else (100,100,100)
        if sel:
            cv2.rectangle(frame,(5,y-17),(257,y+30),(0,35,28),-1)
            cv2.rectangle(frame,(5,y-17),(257,y+30),(0,170,140),1)
        hud_text(frame, f"[{i+1}] {ginfo['desc']}", (12,y), col, 0.44)
        quality = "READY ✓" if count>=60 else f"{count}/60"
        bar_col = (0,180,100) if count>=60 else (0,130,180)
        bar_w   = min(int(count/100*230), 230)
        cv2.rectangle(frame,(12,y+13),(242,y+22),(30,30,30),-1)
        if bar_w>0: cv2.rectangle(frame,(12,y+13),(12+bar_w,y+22),bar_col,-1)
        hud_text(frame, quality, (12,y+32), bar_col, 0.35)

    cy = h-130
    cv2.line(frame,(5,cy),(257,cy),(0,80,80),1)
    hud_text(frame,"CONTROLS:",(10,cy+18),(0,200,180),0.43)
    for j,(k,d) in enumerate([("SPACE","Hold to record"),("I","Import photos"),
                               ("T","Train model"),("D","Delete data"),("Q","Quit")]):
        hud_text(frame,f"  {k} — {d}",(10,cy+35+j*17),(110,190,150),0.37)

def draw_status(frame, current_g, sample_counts, recording, rec_count):
    h, w = frame.shape[:2]
    if current_g:
        gi    = GESTURES[current_g]
        count = sample_counts.get(current_g,0)
        hud_text(frame, f"GESTURE: {current_g.upper()}", (275,30), gi["color"], 0.6)
        hud_text(frame, f"SAMPLES: {count}", (275,54), (0,220,180), 0.48)
        bw = min(int(count/100*(w-295)),w-295)
        cv2.rectangle(frame,(275,62),(w-15,78),(30,30,30),-1)
        if bw>0:
            cv2.rectangle(frame,(275,62),(275+bw,78),
                          (0,200,100) if count>=60 else (0,150,200),-1)
        cv2.rectangle(frame,(275,62),(w-15,78),(0,130,120),1)
        hud_text(frame,"100 samples recommended",(275,94),(70,70,70),0.36)

    if recording:
        # Flash border — cheap: just draw 4 lines
        pulse = int(180 + 75*abs(math.sin(time.time()*8)))
        t = time.time()
        blink_col = (0, 0, pulse)
        for thickness, col in [(6,(0,0,pulse//3)),(2,(0,0,pulse))]:
            cv2.rectangle(frame,(2,2),(w-3,h-3),col,thickness)
        hud_text(frame, f"● REC  {rec_count} captured",
                 (275,130),(0,50,255),0.72,2)

# ── Trainer ───────────────────────────────────────────────────────────────────
class GestureTrainer:
    def __init__(self):
        self.latest  = LatestResult()
        self.detector= build_detector(lambda r,i,t: self.latest.set(r))
        self.cur     = None
        self.recording=False
        self.rec_buf = []
        self.counts  = self._load_counts()
        self.fps_buf = deque(maxlen=20)
        self.prev_t  = time.time()
        self.fts     = 0

    def _load_counts(self):
        c={}
        for g in GESTURES:
            p=os.path.join(SAMPLES_DIR,f"{g}.npy")
            c[g]=len(np.load(p)) if os.path.exists(p) else 0
        return c

    def _save(self, gname, feats):
        path=os.path.join(SAMPLES_DIR,f"{gname}.npy")
        new=np.array(feats,dtype=np.float32)
        if os.path.exists(path): new=np.vstack([np.load(path),new])
        np.save(path,new)
        self.counts[gname]=len(new)

    def run(self):
        cap=cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,960)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT,540)
        cap.set(cv2.CAP_PROP_FPS,30)
        # IMPORTANT: disable auto-exposure / auto-focus stutter on some cameras
        cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)

        print(__doc__)
        was_space = False

        while True:
            ret,frame=cap.read()
            if not ret: break

            now=time.time()
            self.fps_buf.append(1/max(now-self.prev_t,1e-5))
            fps=sum(self.fps_buf)/len(self.fps_buf)
            self.prev_t=now

            frame=cv2.flip(frame,1)
            h,w=frame.shape[:2]

            # ── Send to mediapipe (async, non-blocking) ─────────────────
            self.fts+=33
            self.detector.detect_async(
                mp.Image(image_format=mp.ImageFormat.SRGB,
                         data=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)), self.fts)

            result=self.latest.get()
            fv=None

            if result and result.hand_landmarks:
                lm=result.hand_landmarks[0]
                draw_skeleton(frame,lm,h,w)
                fv=landmarks_to_feature(lm)

                # Only append — never block
                if self.recording and fv is not None and self.cur:
                    self.rec_buf.append(fv)

            # ── HUD (all fast ops) ──────────────────────────────────────
            scanline_tint(frame)
            draw_menu(frame, self.cur, self.counts)
            draw_status(frame, self.cur, self.counts, self.recording, len(self.rec_buf))
            hud_corners(frame)
            hud_text(frame,f"FPS:{fps:.0f}",(275,h-12),(0,140,120),0.38)

            cv2.imshow("GESTURE TRAINER",frame)

            # ── Keys (non-blocking, 1ms wait) ───────────────────────────
            key=cv2.waitKey(1)&0xFF

            if ord('1')<=key<=ord('6'):
                self.cur=list(GESTURES.keys())[key-ord('1')]
                print(f"Selected: {self.cur}  ({self.counts.get(self.cur,0)} samples)")

            elif key==ord(' '):
                if self.cur and not self.recording:
                    self.recording=True
                was_space=True

            elif key==ord('i') or key==ord('I'):
                if self.cur:
                    folder=input(f"\nFolder path for '{self.cur}' photos: ").strip()
                    if os.path.isdir(folder):
                        feats=import_from_folder(self.cur,folder)
                        if feats: self._save(self.cur,feats); print(f"  Imported {len(feats)} samples")
                    else: print("  Folder not found.")

            elif key==ord('t') or key==ord('T'):
                # Flush buffer first
                if self.rec_buf and self.cur:
                    self._save(self.cur,self.rec_buf); self.rec_buf=[]
                self.recording=False
                cap.release(); cv2.destroyAllWindows()
                train_model(); break

            elif key==ord('d') or key==ord('D'):
                if self.cur:
                    p=os.path.join(SAMPLES_DIR,f"{self.cur}.npy")
                    if os.path.exists(p): os.remove(p); self.counts[self.cur]=0
                    print(f"Deleted samples for {self.cur}")

            elif key==ord('q') or key==27:
                break

            # Detect SPACE release: key != SPACE on this tick and we were recording
            if was_space and key!=ord(' '):
                was_space=False
                if self.recording:
                    self.recording=False
                    if self.rec_buf and self.cur:
                        self._save(self.cur,self.rec_buf)
                        print(f"  Saved {len(self.rec_buf)} samples for '{self.cur}'  "
                              f"(total: {self.counts[self.cur]})")
                    self.rec_buf=[]

        cap.release()
        cv2.destroyAllWindows()
        self.detector.close()

if __name__=="__main__":
    t=GestureTrainer(); t.run()
    