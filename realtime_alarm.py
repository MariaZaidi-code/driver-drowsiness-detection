"""
realtime_alarm.py — PyTorch + adaptive EAR filter
===================================================
Loads calibration.json for eye h/w thresholds, uses PyTorch model.
"""

import cv2
import numpy as np
import torch
import torch.nn as nn
import joblib
import os, sys, time, threading, json, collections

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH  = os.path.join(SCRIPT_DIR, "drowsiness_model.pth")
SCALER_PATH = os.path.join(SCRIPT_DIR, "scaler.pkl")
CALIB_PATH  = os.path.join(SCRIPT_DIR, "calibration.json")

for p in [MODEL_PATH, SCALER_PATH]:
    if not os.path.exists(p):
        sys.exit(f"ERROR: {p} not found. Run train_rf.py first.")

# ── Load calibration (eye h/w filter) ────────────────────────────────────────
if os.path.exists(CALIB_PATH):
    with open(CALIB_PATH) as f:
        calib = json.load(f)
    EAR_LO, EAR_HI = calib["ear_lo"], calib["ear_hi"]
    print(f"✅ Calibration loaded: eye h/w filter [{EAR_LO:.3f}, {EAR_HI:.3f}]")
else:
    EAR_LO, EAR_HI = 0.15, 0.90
    print("⚠️  No calibration.json found, using defaults [0.15, 0.90]")

# ── Model ─────────────────────────────────────────────────────────────────────
class DrowsinessNet(nn.Module):
    def __init__(self, n_in):
        super().__init__()
        def block(a, b, d=0.3):
            return nn.Sequential(nn.Linear(a,b), nn.BatchNorm1d(b), nn.ReLU(), nn.Dropout(d))
        self.net = nn.Sequential(
            block(n_in,128,0.3), block(128,256,0.4),
            block(256,128,0.4),  block(128,64,0.3),
            nn.Linear(64,2))
    def forward(self, x): return self.net(x)

ckpt   = torch.load(MODEL_PATH, map_location='cpu')
n_feat = ckpt['n_features']
model  = DrowsinessNet(n_feat)
model.load_state_dict(ckpt['model_state_dict'])
model.eval()
scaler = joblib.load(SCALER_PATH)
print(f"✅ PyTorch model loaded ({n_feat} features)\n")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# ── Cascades ──────────────────────────────────────────────────────────────────
face_cascade  = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade   = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
smile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_smile.xml')

# ── Alarm ─────────────────────────────────────────────────────────────────────
alarm_playing = False
alarm_lock    = threading.Lock()

def _beep_loop():
    try:
        import winsound
        while True:
            with alarm_lock:
                if not alarm_playing: break
            winsound.Beep(1000, 500); time.sleep(0.1)
    except ImportError:
        try:
            import subprocess
            while True:
                with alarm_lock:
                    if not alarm_playing: break
                subprocess.Popen(['paplay','/usr/share/sounds/freedesktop/stereo/alarm-clock-elapsed.oga'],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                time.sleep(0.6)
        except:
            while True:
                with alarm_lock:
                    if not alarm_playing: break
                print('\a', end='', flush=True); time.sleep(0.5)

def start_alarm():
    global alarm_playing
    with alarm_lock:
        if alarm_playing: return
        alarm_playing = True
    threading.Thread(target=_beep_loop, daemon=True).start()

def stop_alarm():
    global alarm_playing
    with alarm_lock: alarm_playing = False

# ── Rolling buffers ───────────────────────────────────────────────────────────
WINDOW = 90
ear_buf   = collections.deque(maxlen=WINDOW)
mar_buf   = collections.deque(maxlen=WINDOW)
blink_events = collections.deque(maxlen=50)
yawn_events  = collections.deque(maxlen=20)
blink_start = yawn_start = None

def entropy(arr):
    arr = np.array(arr); arr = arr[~np.isnan(arr)]
    if len(arr)<2: return 0.0
    c,_ = np.histogram(arr, bins=10); p=c/c.sum(); p=p[p>0]
    return float(-np.sum(p*np.log2(p)))

def zcr(arr):
    arr = np.array(arr); arr=arr[~np.isnan(arr)]
    if len(arr)<2: return 0.0
    return float(np.sum(np.diff(np.sign(arr-np.mean(arr)))!=0)/len(arr))

def build_features(frame_idx, fps, ear_blink_thresh):
    ears  = [e for e in ear_buf if not np.isnan(e)]
    mars  = [m for m in mar_buf if not np.isnan(m)]
    if not ears: return None

    ear_arr = np.array(ears)
    all_ear = np.array([0 if np.isnan(e) else e for e in ear_buf])
    now = time.time()
    rb  = [b for b in blink_events if now-b['t']<60]
    ry  = [y for y in yawn_events  if now-y['t']<60]

    mean_ear = float(np.mean(ear_arr))
    std_ear  = float(np.std(ear_arr))
    min_ear  = float(np.min(ear_arr))
    perclos  = float(np.sum(all_ear < ear_blink_thresh) / len(all_ear))
    bc       = len(rb)
    avg_bd   = float(np.mean([b['dur'] for b in rb])) if rb else 0.0
    bpm      = float(bc)
    ear_vel  = np.abs(np.diff(all_ear))
    mcs      = float(np.mean(ear_vel)) if len(ear_vel) else 0.0
    bs = [b['frame'] for b in rb]; be = [b['frame_end'] for b in rb]
    ivls = [bs[i+1]-be[i] for i in range(len(bs)-1)]
    bri  = float(np.std(ivls)/(np.mean(ivls)+1e-6)) if len(ivls)>1 else 0.0
    init = ear_arr[:30] if len(ear_arr)>=30 else ear_arr
    dp   = float(np.sum(ear_arr < 0.7*np.mean(init)) / len(ear_arr))
    ee   = entropy(list(ear_buf))
    ez   = zcr(list(ear_buf))
    mm   = float(np.mean(mars)) if mars else 0.0
    yc   = len(ry)
    ayd  = float(np.mean([y['dur'] for y in ry])) if ry else 0.0
    ypm  = float(yc)
    me   = entropy(list(mar_buf))
    cd   = float(np.clip(0.4*perclos+0.2*(bpm/30)+0.2*(ypm/5)+0.2*dp, 0,1))

    return [mean_ear,std_ear,min_ear,perclos,
            bc,avg_bd,bpm,mcs,bri,dp,ee,ez,
            mm,yc,ayd,ypm,me,cd]

# ── Drawing ───────────────────────────────────────────────────────────────────
def draw_bar(img, x, y, w, h, level, label, c_lo, c_hi):
    cv2.rectangle(img,(x,y),(x+w,y+h),(50,50,50),-1)
    fw2 = int(w*level)
    r = int(c_lo[0]+(c_hi[0]-c_lo[0])*level)
    g = int(c_lo[1]+(c_hi[1]-c_lo[1])*level)
    b = int(c_lo[2]+(c_hi[2]-c_lo[2])*level)
    if fw2>0: cv2.rectangle(img,(x,y),(x+fw2,y+h),(b,g,r),-1)
    cv2.rectangle(img,(x,y),(x+w,y+h),(180,180,180),1)
    cv2.putText(img,f"{label}: {int(level*100)}%",(x,y-6),
                cv2.FONT_HERSHEY_SIMPLEX,0.55,(220,220,220),1)

def draw_hud(img, drowsy_prob, is_drowsy, blinks, yawns, fps_d, ear, mar):
    H,W = img.shape[:2]
    ov = img.copy()
    cv2.rectangle(ov,(0,0),(330,280),(20,20,20),-1)
    cv2.addWeighted(ov,0.55,img,0.45,0,img)

    # Status badge
    txt,col = ("⚠  DROWSY",(0,0,200)) if is_drowsy else ("✔  ALERT",(0,170,0))
    cv2.rectangle(img,(10,10),(320,58),col,-1)
    cv2.putText(img,txt,(20,45),cv2.FONT_HERSHEY_DUPLEX,1.0,(255,255,255),2)

    # Drowsiness level
    draw_bar(img,10,80,310,22,drowsy_prob,"Drowsiness",(0,200,0),(0,0,255))

    # Attentiveness
    draw_bar(img,10,132,310,22,1-drowsy_prob,"Attentiveness",(0,0,220),(0,220,0))

    # Drowsiness level text category
    if   drowsy_prob < 0.30: lvl_txt,lvl_col = "Level: FULLY ALERT",  (0,220,0)
    elif drowsy_prob < 0.50: lvl_txt,lvl_col = "Level: SLIGHTLY TIRED",(0,200,180)
    elif drowsy_prob < 0.70: lvl_txt,lvl_col = "Level: MODERATELY DROWSY",(0,140,255)
    else:                    lvl_txt,lvl_col = "Level: SEVERELY DROWSY",(0,0,255)
    cv2.putText(img,lvl_txt,(10,178),cv2.FONT_HERSHEY_SIMPLEX,0.58,lvl_col,2)

    cv2.putText(img,f"Blinks/min: {blinks}",(10,210),cv2.FONT_HERSHEY_SIMPLEX,0.55,(200,200,200),1)
    cv2.putText(img,f"Yawns/min:  {yawns}", (10,232),cv2.FONT_HERSHEY_SIMPLEX,0.55,(200,200,200),1)
    cv2.putText(img,f"FPS: {fps_d:.1f}", (10,258),cv2.FONT_HERSHEY_SIMPLEX,0.50,(140,140,140),1)

    ear_s = f"{ear:.3f}" if not np.isnan(ear) else "N/A"
    mar_s = f"{mar:.3f}" if not np.isnan(mar) else "N/A"
    cv2.putText(img,f"EAR:{ear_s}  MAR:{mar_s}",(340,30),
                cv2.FONT_HERSHEY_SIMPLEX,0.55,(220,220,80),1)

    if is_drowsy:
        cv2.putText(img,"🔔 ALARM — press Q to quit",(10,H-15),
                    cv2.FONT_HERSHEY_SIMPLEX,0.58,(0,60,255),2)

# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    global blink_start, yawn_start

    cap = cv2.VideoCapture(0)
    if not cap.isOpened(): sys.exit("ERROR: Cannot open webcam.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,640); cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
    fps_cam = cap.get(cv2.CAP_PROP_FPS) or 30
    print("✅ Webcam open.  Press Q to quit.\n")

    # Dynamic blink threshold — will be set after seeing first 60 frames
    ear_blink_thresh = None
    initial_ears = []

    frame_idx    = 0
    drowsy_since = None
    is_alarming  = False
    pred_buf     = collections.deque(maxlen=15)
    fps_deque    = collections.deque(maxlen=30)
    prev_time    = time.time()
    drowsy_prob  = 0.0

    MAR_YAWN = 0.45
    ALARM_DELAY = 2.0

    while True:
        ret, frame = cap.read()
        if not ret: break

        now = time.time()
        fps_deque.append(1.0/max(now-prev_time,1e-6))
        prev_time = now

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)

        faces = face_cascade.detectMultiScale(gray,1.05,3,minSize=(30,30))
        ear, mar = np.nan, np.nan

        if len(faces):
            fx,fy,fw,fh = max(faces,key=lambda r:r[2]*r[3])
            cv2.rectangle(frame,(fx,fy),(fx+fw,fy+fh),(80,200,80),2)

            raw_eyes = []
            for frac in [0.55,0.60,0.65,0.70]:
                eye_roi = gray[fy:fy+int(fh*frac), fx:fx+fw]
                raw_eyes = eye_cascade.detectMultiScale(eye_roi,1.05,2,minSize=(5,5))
                if len(raw_eyes): break

            valid_eyes = [e for e in raw_eyes if EAR_LO <= (e[3]/e[2]) <= EAR_HI]
            if valid_eyes:
                valid_eyes = sorted(valid_eyes,key=lambda e:e[2]*e[3],reverse=True)[:2]
                ear = float(np.mean([e[3]/e[2] for e in valid_eyes]))
                for ex,ey,ew,eh in valid_eyes:
                    cv2.rectangle(frame,(fx+ex,fy+ey),(fx+ex+ew,fy+ey+eh),(255,200,0),1)

            mouth_roi = gray[fy+int(fh*0.55):fy+fh, fx:fx+fw]
            smiles = smile_cascade.detectMultiScale(mouth_roi,1.05,5,minSize=(20,15))
            if len(smiles):
                sx,sy,sw,sh = max(smiles,key=lambda r:r[2]*r[3])
                mar = float(sh/sw) if sw>0 else np.nan

        ear_buf.append(ear); mar_buf.append(mar)

        # Build dynamic blink threshold from first 60 valid frames
        if not np.isnan(ear):
            initial_ears.append(ear)
        if ear_blink_thresh is None and len(initial_ears) >= 60:
            ear_blink_thresh = 0.80 * float(np.mean(initial_ears))
            print(f"  🎯 Dynamic blink threshold set: {ear_blink_thresh:.3f}")

        EBT = ear_blink_thresh if ear_blink_thresh else (EAR_LO + EAR_HI) * 0.5

        # Blink detection
        if not np.isnan(ear):
            if ear < EBT and blink_start is None:
                blink_start = (frame_idx, now)
            elif ear >= EBT and blink_start is not None:
                dur = frame_idx - blink_start[0] + 1
                blink_events.append({'t':now,'frame':blink_start[0],'frame_end':frame_idx,'dur':dur})
                blink_start = None

        # Yawn detection
        if not np.isnan(mar):
            if mar > MAR_YAWN and yawn_start is None:
                yawn_start = (frame_idx, now)
            elif mar <= MAR_YAWN and yawn_start is not None:
                dur = frame_idx - yawn_start[0] + 1
                yawn_events.append({'t':now,'frame':yawn_start[0],'frame_end':frame_idx,'dur':dur})
                yawn_start = None

        # Predict every 5 frames
        if frame_idx % 5 == 0 and len(ear_buf) >= 30:
            feats = build_features(frame_idx, fps_cam, EBT)
            if feats is not None:
                Xs = scaler.transform([feats])
                Xt = torch.tensor(Xs, dtype=torch.float32).to(device)
                model.eval()
                with torch.no_grad():
                    prob = float(torch.softmax(model(Xt),dim=1)[0,1].item())
                pred_buf.append(prob)

        if pred_buf:
            drowsy_prob = float(np.mean(pred_buf))
            is_drowsy   = drowsy_prob >= 0.5
        else:
            is_drowsy = False

        # Alarm logic
        if is_drowsy:
            if drowsy_since is None: drowsy_since = now
            elif (now-drowsy_since) >= ALARM_DELAY and not is_alarming:
                start_alarm(); is_alarming = True
        else:
            drowsy_since = None
            if is_alarming: stop_alarm(); is_alarming = False

        rb = sum(1 for b in blink_events if now-b['t']<60)
        ry = sum(1 for y in yawn_events  if now-y['t']<60)

        draw_hud(frame, drowsy_prob, is_drowsy, rb, ry,
                 float(np.mean(fps_deque)) if fps_deque else 0, ear, mar)

        cv2.imshow("Drowsiness Detection (PyTorch)", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break
        frame_idx += 1

    stop_alarm(); cap.release(); cv2.destroyAllWindows()
    print("Exited.")

if __name__ == "__main__":
    main()