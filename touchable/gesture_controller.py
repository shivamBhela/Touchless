"""
╔══════════════════════════════════════════════════════════════════╗
║  GESTURE CONTROLLER  —  Step 2                                   ║
║  Run after gesture_trainer.py has built a model.                 ║
║  Press Q to quit.                                                ║
╚══════════════════════════════════════════════════════════════════╝
"""
import cv2, numpy as np, mediapipe as mp
import pyautogui, platform, time, math, sys, os
from collections import deque

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import (
    GESTURES, LABEL_TO_NAME, build_detector, LatestResult,
    landmarks_to_feature, load_classifier,
    draw_skeleton, hud_text, hud_corners, scanline_tint, draw_panel
)

THUMBS_UP_HOTKEY = ["win","d"]   # ← change to whatever you want

# ── Volume ────────────────────────────────────────────────────────────────────
SYSTEM=platform.system()
def set_volume(v):
    v=max(0.,min(1.,v))
    if SYSTEM=="Windows":
        try:
            from ctypes import cast,POINTER; from comtypes import CLSCTX_ALL
            from pycaw.pycaw import AudioUtilities,IAudioEndpointVolume
            d=AudioUtilities.GetSpeakers()
            cast(d.Activate(IAudioEndpointVolume._iid_,CLSCTX_ALL,None),
                 POINTER(IAudioEndpointVolume)).SetMasterVolumeLevelScalar(v,None)
        except: pass
    elif SYSTEM=="Darwin":
        import subprocess; subprocess.call(["osascript","-e",f"set volume output volume {int(v*100)}"])
    else:
        import subprocess
        subprocess.call(["amixer","-D","pulse","sset","Master",f"{int(v*100)}%"],
                        stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
def get_volume():
    if SYSTEM=="Windows":
        try:
            from ctypes import cast,POINTER; from comtypes import CLSCTX_ALL
            from pycaw.pycaw import AudioUtilities,IAudioEndpointVolume
            d=AudioUtilities.GetSpeakers()
            return cast(d.Activate(IAudioEndpointVolume._iid_,CLSCTX_ALL,None),
                        POINTER(IAudioEndpointVolume)).GetMasterVolumeLevelScalar()
        except: pass
    return 0.5

# ── Kalman + smoothing ────────────────────────────────────────────────────────
class Kalman2D:
    def __init__(self):
        self.kf=cv2.KalmanFilter(4,2)
        self.kf.measurementMatrix  =np.array([[1,0,0,0],[0,1,0,0]],np.float32)
        self.kf.transitionMatrix   =np.array([[1,0,1,0],[0,1,0,1],[0,0,1,0],[0,0,0,1]],np.float32)
        self.kf.processNoiseCov    =np.eye(4,dtype=np.float32)*1e-2
        self.kf.measurementNoiseCov=np.eye(2,dtype=np.float32)*5e-2
        self.kf.errorCovPost       =np.eye(4,dtype=np.float32)
        self.kf.statePost          =np.zeros((4,1),np.float32)
        self.ready=False
    def update(self,x,y):
        if not self.ready: self.kf.statePost[:]=[[x],[y],[0],[0]]; self.ready=True
        self.kf.correct(np.array([[x],[y]],np.float32))
        p=self.kf.predict(); return float(p[0][0]),float(p[1][0])

class Roll:
    def __init__(self,n): self.b=deque(maxlen=n)
    def update(self,v): self.b.append(v); return sum(self.b)/len(self.b)

# ── Gesture gate (confirmation buffer) ───────────────────────────────────────
class GestureGate:
    def __init__(self,frames=6,min_conf=0.70):
        self.n=frames; self.min_conf=min_conf
        self.hist=deque(maxlen=frames); self.active=None
    def update(self,pred,conf):
        self.hist.append(pred if conf>=self.min_conf else None)
        if len(self.hist)==self.n:
            c={}
            for g in self.hist:
                if g: c[g]=c.get(g,0)+1
            best=max(c,key=c.get) if c else None
            self.active=best if best and c[best]>=self.n-1 else None
        return self.active

# ── HUD ───────────────────────────────────────────────────────────────────────
def draw_vol_bar(frame,vol,h,w):
    bx,by,bw,bh=w-65,70,28,h//3
    cv2.rectangle(frame,(bx,by),(bx+bw,by+bh),(20,20,20),-1)
    cv2.rectangle(frame,(bx,by),(bx+bw,by+bh),(0,140,140),1)
    fh=int(bh*vol)
    cv2.rectangle(frame,(bx+2,by+bh-fh),(bx+bw-2,by+bh),
                  (int(255*(1-vol))//2,int(255*vol),150),-1)
    hud_text(frame,"VOL",(bx-3,by+bh+20),(0,190,190),0.4)
    hud_text(frame,f"{int(vol*100)}%",(bx-5,by+bh+37),(0,190,190),0.38)

def draw_gesture_panel(frame,active_g,confidence,trained,h,w):
    px=w-195
    draw_panel(frame,px,0,w,h,alpha=0.76)
    cv2.line(frame,(px,0),(px,h),(0,140,130),1)
    hud_text(frame,"GESTURES",(px+10,26),(0,210,190),0.52)
    cv2.line(frame,(px+5,38),(w-5,38),(0,70,70),1)
    for i,gname in enumerate(trained):
        gi=GESTURES.get(gname); 
        if not gi: continue
        y=56+i*40; sel=(gname==active_g)
        col=gi["color"] if sel else (55,55,55)
        if sel:
            cv2.rectangle(frame,(px+3,y-13),(w-3,y+22),(0,28,22),-1)
            cv2.rectangle(frame,(px+3,y-13),(w-3,y+22),gi["color"],1)
            bw2=int((w-px-14)*confidence)
            cv2.rectangle(frame,(px+7,y+8),(w-7,y+16),(28,28,28),-1)
            cv2.rectangle(frame,(px+7,y+8),(px+7+bw2,y+16),gi["color"],-1)
        hud_text(frame,f"{'▶ 'if sel else'  '}{gi['desc'][:19]}",(px+8,y),col,0.36)

def draw_hud(frame,active_g,confidence,trained,vol,fps,cpos):
    h,w=frame.shape[:2]
    scanline_tint(frame)
    hud_corners(frame)
    hud_text(frame,"[ STARK GESTURE INTERFACE v2 ]",(10,28),(0,230,200),0.58,1)
    hud_text(frame,f"FPS:{fps:.0f}",(10,h-12),(0,140,120),0.38)
    if cpos:
        sw,sh=pyautogui.size()
        cx=int(cpos[0]/sw*(w-195)); cy=int(cpos[1]/sh*h)
        cx=max(5,min(cx,w-200)); cy=max(5,min(cy,h-5))
        col=GESTURES.get(active_g,{}).get("color",(0,230,200)) if active_g else (0,230,200)
        cv2.drawMarker(frame,(cx,cy),col,cv2.MARKER_CROSS,16,1,cv2.LINE_AA)
    draw_vol_bar(frame,vol,h,w)
    draw_gesture_panel(frame,active_g,confidence,trained,h,w)

# ── Controller ────────────────────────────────────────────────────────────────
class GestureController:
    def __init__(self):
        clf,label_names=load_classifier()
        if clf is None:
            print("No model found. Run gesture_trainer.py first!"); raise SystemExit(1)
        self.clf=clf; self.label_names=label_names
        print(f"Loaded model  |  Gestures: {label_names}")
        self.latest=LatestResult()
        self.detector=build_detector(lambda r,i,t:self.latest.set(r))
        self.gate=GestureGate(frames=6,min_conf=0.70)
        pyautogui.FAILSAFE=False; pyautogui.PAUSE=0
        self.sw,self.sh=pyautogui.size()
        self.kal=Kalman2D(); self.sx=Roll(5); self.sy=Roll(5)
        self.vol=get_volume(); self.pinch_ref=None
        self.fist_down=False; self.drag_cool=0
        self.rclick_cool=0; self.custom_cool=0
        self.prev_g=None; self.cpos=(self.sw//2,self.sh//2)
        self.fps_buf=deque(maxlen=20); self.prev_t=time.time(); self.fts=0

    def _predict(self,lm):
        fv=landmarks_to_feature(lm)
        if fv is None: return None,0.
        proba=self.clf.predict_proba([fv])[0]
        idx=int(np.argmax(proba))
        return (self.label_names[idx] if idx<len(self.label_names) else None), float(proba[idx])

    def _handle(self,gesture,lm):
        now=time.time()
        if gesture=="open_palm":
            if self.fist_down: pyautogui.mouseUp(); self.fist_down=False; self.drag_cool=now+0.3
            self.pinch_ref=None; return

        # Cursor (index tip) for non-fist gestures
        if gesture in ("point","pinch","peace","thumbs_up","open_palm"):
            kx,ky=self.kal.update(lm[8].x*self.sw,lm[8].y*self.sh)
            cx,cy=self.sx.update(kx),self.sy.update(ky)
            self.cpos=(cx,cy); pyautogui.moveTo(cx,cy)

        if gesture=="fist":
            kx,ky=self.kal.update(lm[0].x*self.sw,lm[0].y*self.sh)
            cx,cy=self.sx.update(kx),self.sy.update(ky)
            self.cpos=(cx,cy); pyautogui.moveTo(cx,cy)
            if not self.fist_down and now>self.drag_cool:
                pyautogui.mouseDown(); self.fist_down=True
        else:
            if self.fist_down:
                pyautogui.mouseUp(); self.fist_down=False; self.drag_cool=now+0.25

        if gesture=="pinch":
            pd=math.hypot(lm[4].x-lm[8].x,lm[4].y-lm[8].y)
            if self.pinch_ref is None: self.pinch_ref=(pd,self.vol)
            else:
                self.vol=max(0.,min(1.,self.pinch_ref[1]+(pd-self.pinch_ref[0])*4.))
                set_volume(self.vol)
        else: self.pinch_ref=None

        if gesture=="peace" and self.prev_g!="peace" and now>self.rclick_cool:
            pyautogui.click(button="right"); self.rclick_cool=now+0.6

        if gesture=="thumbs_up" and self.prev_g!="thumbs_up" and now>self.custom_cool:
            pyautogui.hotkey(*THUMBS_UP_HOTKEY); self.custom_cool=now+1.0

    def run(self):
        cap=cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,960)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT,540)
        cap.set(cv2.CAP_PROP_FPS,30)
        cap.set(cv2.CAP_PROP_AUTOFOCUS,0)

        print("Controller running. Press Q to quit.")

        active_g=None; confidence=0.

        while True:
            ret,frame=cap.read()
            if not ret: break
            now=time.time()
            self.fps_buf.append(1/max(now-self.prev_t,1e-5))
            fps=sum(self.fps_buf)/len(self.fps_buf); self.prev_t=now

            frame=cv2.flip(frame,1); h,w=frame.shape[:2]

            self.fts+=33
            self.detector.detect_async(
                mp.Image(image_format=mp.ImageFormat.SRGB,
                         data=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)), self.fts)

            result=self.latest.get()

            if result and result.hand_landmarks:
                lm=result.hand_landmarks[0]
                draw_skeleton(frame,lm,h,w)
                name,conf=self._predict(lm)
                active_g=self.gate.update(name,conf); confidence=conf
                if active_g: self._handle(active_g,lm); self.prev_g=active_g
            else:
                if self.fist_down: pyautogui.mouseUp(); self.fist_down=False
                self.pinch_ref=None; self.prev_g=None; active_g=None
                self.gate.update(None,0.)

            draw_hud(frame,active_g,confidence,self.label_names,self.vol,fps,self.cpos)

            if active_g and result and result.hand_landmarks:
                lm=result.hand_landmarks[0]
                col=GESTURES.get(active_g,{}).get("color",(0,230,200))
                tx=int(lm[8].x*(w-195)); ty=max(int(lm[8].y*h)-22,18)
                hud_text(frame,f"{active_g}  {confidence*100:.0f}%",(max(tx-40,5),ty),col,0.52,1)

            cv2.imshow("STARK GESTURE CONTROLLER",frame)
            if cv2.waitKey(1)&0xFF==ord('q'): break

        if self.fist_down: pyautogui.mouseUp()
        self.detector.close(); cap.release(); cv2.destroyAllWindows()

if __name__=="__main__":
    GestureController().run()
