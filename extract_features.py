"""
extract_features.py  — adaptive filter version
================================================
Automatically finds the real h/w range of eye detections in your videos
instead of hardcoding 0.15–0.70. Extracts 18 mathematical features.
"""

import cv2
import numpy as np
import pandas as pd
import os, glob, sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MP4_DIR    = "mp4_clips"
OUTPUT_CSV = os.path.join(SCRIPT_DIR, "features.csv")

if not os.path.exists(MP4_DIR):
    sys.exit(f"ERROR: Folder '{MP4_DIR}' not found.")

face_cascade  = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade   = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
smile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_smile.xml')
for name, c in [("face",face_cascade),("eye",eye_cascade),("smile",smile_cascade)]:
    if c.empty(): sys.exit(f"ERROR: {name} cascade failed.")
print("✅ Cascades loaded.\n")

# ── Step 1: AUTO-CALIBRATE eye h/w range from all videos ─────────────────────
def calibrate_eye_ratio(video_files, sample_frames=3):
    """
    Scan a few frames from each video WITHOUT any h/w filter.
    Returns (lo, hi) — the actual range of eye detections in your data.
    """
    print("🔍 Auto-calibrating eye h/w ratio range from your videos...")
    all_ratios = []
    total_videos = len(video_files)

    for idx, vp in enumerate(video_files):
        if idx % 10 == 0:
            print(f"  Calibration: {idx+1}/{total_videos} videos processed...")

        cap = cv2.VideoCapture(vp)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        # sample evenly spaced frames
        sample_at = np.linspace(0, max(total-1,0), min(sample_frames, total), dtype=int)
        collected = 0

        for fidx in sample_at:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(fidx))
            ret, frame = cap.read()
            if not ret: continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.equalizeHist(gray)

            faces = face_cascade.detectMultiScale(gray, 1.05, 3, minSize=(30,30))
            if not len(faces): continue

            fx,fy,fw,fh = max(faces, key=lambda r:r[2]*r[3])
            # Try multiple ROI fractions
            for frac in [0.55, 0.60, 0.65, 0.70]:
                eye_roi = gray[fy:fy+int(fh*frac), fx:fx+fw]
                raw = eye_cascade.detectMultiScale(eye_roi, 1.05, 2, minSize=(5,5))
                if len(raw):
                    for e in raw:
                        if e[2] > 0:
                            all_ratios.append(e[3]/e[2])
                    collected += 1
                    break

        cap.release()

    if not all_ratios:
        print("  ⚠️  Could not find any eye detections during calibration.")
        print("  Using default range 0.15–0.90")
        return 0.15, 0.90

    # Use 5th–95th percentile to ignore outliers
    lo = max(0.0,  float(np.percentile(all_ratios, 5))  - 0.05)
    hi = min(3.0,  float(np.percentile(all_ratios, 95)) + 0.05)
    mean_r = np.mean(all_ratios)
    print(f"  Found {len(all_ratios)} eye detections across all videos")
    print(f"  h/w range (5th–95th pct): [{np.percentile(all_ratios,5):.3f}, {np.percentile(all_ratios,95):.3f}]")
    print(f"  Mean h/w = {mean_r:.3f}")
    print(f"  ✅ Using filter: [{lo:.3f}, {hi:.3f}]\n")
    return lo, hi

# ── Helpers ───────────────────────────────────────────────────────────────────
def entropy(signal):
    s = np.array(signal); s = s[~np.isnan(s)]
    if len(s) < 2: return 0.0
    counts, _ = np.histogram(s, bins=20)
    p = counts / counts.sum(); p = p[p>0]
    return float(-np.sum(p * np.log2(p)))

def zcr(signal):
    s = np.array(signal); s = s[~np.isnan(s)]
    if len(s) < 2: return 0.0
    return float(np.sum(np.diff(np.sign(s - np.mean(s))) != 0) / len(s))

# ── Per-video processing ──────────────────────────────────────────────────────
def process_video(video_path, ear_lo, ear_hi):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  ❌ Cannot open."); return None

    fps   = cap.get(cv2.CAP_PROP_FPS) or 30
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w_v   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h_v   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"  Info → frames={total}, fps={fps:.1f}, res={w_v}×{h_v}")

    ears, mars = [], []
    blinks, yawns = [], []
    blink_start = yawn_start = None
    frame_idx = face_hits = eye_hits = 0
    raw_eye_count = 0
    rejected_count = 0

    # EAR threshold — calibrated to data
    # If eyes are very square (ratio near 1), use 0.75×mean as "closed"
    # We set a dynamic blink threshold after collecting data
    EAR_BLINK = None   # set after first pass

    while True:
        ret, frame = cap.read()
        if not ret: break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)

        faces = face_cascade.detectMultiScale(gray, 1.05, 3, minSize=(30,30))
        if not len(faces):
            ears.append(np.nan); mars.append(np.nan)
            frame_idx += 1; continue

        face_hits += 1
        fx,fy,fw,fh = max(faces, key=lambda r:r[2]*r[3])

        # Try multiple ROI heights — stop at first that gives eyes
        raw_eyes = []
        for frac in [0.55, 0.60, 0.65, 0.70]:
            eye_roi = gray[fy:fy+int(fh*frac), fx:fx+fw]
            raw_eyes = eye_cascade.detectMultiScale(eye_roi, 1.05, 2, minSize=(5,5))
            if len(raw_eyes): break

        raw_eye_count += len(raw_eyes)
        valid_eyes = [e for e in raw_eyes if ear_lo <= (e[3]/e[2]) <= ear_hi]
        rejected_count += (len(raw_eyes) - len(valid_eyes))

        if valid_eyes:
            eye_hits += 1
            valid_eyes = sorted(valid_eyes, key=lambda e:e[2]*e[3], reverse=True)[:2]
            ear = float(np.mean([e[3]/e[2] for e in valid_eyes]))
        else:
            ear = np.nan
        ears.append(ear)

        # Mouth ROI — bottom 45%
        mouth_roi = gray[fy+int(fh*0.55):fy+fh, fx:fx+fw]
        smiles = smile_cascade.detectMultiScale(mouth_roi, 1.05, 5, minSize=(20,15))
        mar = np.nan
        if len(smiles):
            sx,sy,sw,sh = max(smiles, key=lambda r:r[2]*r[3])
            mar = float(sh/sw) if sw>0 else np.nan
        mars.append(mar)

        frame_idx += 1

    cap.release()

    valid_ears = [e for e in ears if not np.isnan(e)]
    valid_mars = [m for m in mars if not np.isnan(m)]

    print(f"  face={face_hits}/{frame_idx} | eyes={eye_hits}/{frame_idx}")
    print(f"  Raw eye detections={raw_eye_count}, rejected by filter={rejected_count}")

    if valid_ears:
        print(f"  EAR range=[{min(valid_ears):.3f}, {max(valid_ears):.3f}], mean={np.mean(valid_ears):.3f}")
    else:
        print(f"  ⚠️  Still no valid EAR frames after adaptive filter.")
        print(f"  ❌  Try running debug_video.py on this clip for diagnosis.")
        return None

    # Dynamic blink threshold = 80% of personal mean EAR
    mean_e = np.mean(valid_ears)
    EAR_BLINK = max(0.0, 0.80 * mean_e)
    MAR_YAWN  = 0.45

    # Re-detect blinks/yawns with dynamic threshold
    blinks, yawns = [], []
    blink_start = yawn_start = None
    for i, (ear, mar) in enumerate(zip(ears, mars)):
        if not np.isnan(ear):
            if ear < EAR_BLINK and blink_start is None:   blink_start = i
            elif ear >= EAR_BLINK and blink_start is not None:
                blinks.append((blink_start, i-1)); blink_start = None
        if not np.isnan(mar):
            if mar > MAR_YAWN and yawn_start is None:     yawn_start = i
            elif mar <= MAR_YAWN and yawn_start is not None:
                yawns.append((yawn_start, i-1)); yawn_start = None

    ear_arr = np.array(valid_ears)
    all_ear = np.array([0 if np.isnan(e) else e for e in ears])

    # ── 18 Features ──────────────────────────────────────────────────────────
    mean_ear = float(np.mean(ear_arr))
    std_ear  = float(np.std(ear_arr))
    min_ear  = float(np.min(ear_arr))
    perclos  = float(np.sum(all_ear < EAR_BLINK) / len(all_ear))

    bc = len(blinks)
    avg_blink_dur = float(np.mean([e-s+1 for s,e in blinks])) if bc else 0.0
    dur_min = frame_idx / ((fps or 30) * 60)
    blink_rate_pm = bc / max(dur_min, 1e-6)

    ear_vel = np.abs(np.diff(all_ear))
    speeds  = []
    for s,e in blinks:
        seg = ear_vel[s:(s+e)//2]
        if len(seg): speeds.append(float(np.mean(seg)))
    mean_cs = float(np.mean(speeds)) if speeds else 0.0

    ivls = [blinks[i+1][0]-blinks[i][1] for i in range(len(blinks)-1)]
    bri  = float(np.std(ivls)/(np.mean(ivls)+1e-6)) if len(ivls)>1 else 0.0

    init_ear        = ear_arr[:30] if len(ear_arr)>=30 else ear_arr
    dynamic_perclos = float(np.sum(ear_arr < 0.7*np.mean(init_ear)) / len(ear_arr))

    ear_ent = entropy(list(ear_buf := valid_ears))
    ear_zcr = zcr(valid_ears)

    mean_mar     = float(np.mean(valid_mars)) if valid_mars else 0.0
    yc = len(yawns)
    avg_yawn_dur = float(np.mean([e-s+1 for s,e in yawns])) if yc else 0.0
    yawn_rate_pm = yc / max(dur_min, 1e-6)
    mar_ent      = entropy(valid_mars) if valid_mars else 0.0

    cd_score = float(np.clip(
        0.4*perclos + 0.2*(blink_rate_pm/30) + 0.2*(yawn_rate_pm/5) + 0.2*dynamic_perclos,
        0, 1))

    return [mean_ear, std_ear, min_ear, perclos,
            bc, avg_blink_dur, blink_rate_pm,
            mean_cs, bri, dynamic_perclos,
            ear_ent, ear_zcr,
            mean_mar, yc, avg_yawn_dur, yawn_rate_pm,
            mar_ent, cd_score]

# ── Main ──────────────────────────────────────────────────────────────────────
COLUMNS = [
    'mean_ear','std_ear','min_ear','perclos',
    'blink_count','avg_blink_dur','blink_rate_pm',
    'mean_closure_speed','blink_rhythm_index','dynamic_perclos',
    'ear_entropy','ear_zcr',
    'mean_mar','yawn_count','avg_yawn_dur','yawn_rate_pm',
    'mar_entropy','cd_score'
]

all_videos = sorted(glob.glob(os.path.join(MP4_DIR, "*.mp4")))
if not all_videos:
    sys.exit(f"No .mp4 files in '{MP4_DIR}'.")

# Split into drowsy and notdrowsy
drowsy = [v for v in all_videos if os.path.basename(v).lower().startswith('drowsy')]
notdrowsy = [v for v in all_videos if os.path.basename(v).lower().startswith('notdrowsy')]

# Take only first 50 from each class for initial training
drowsy_subset = drowsy[:50]
notdrowsy_subset = notdrowsy[:50]
video_files = drowsy_subset + notdrowsy_subset

print(f"Found {len(all_videos)} total videos. Using subset: {len(drowsy_subset)} drowsy + {len(notdrowsy_subset)} notdrowsy = {len(video_files)} videos\n")

# Calibrate using the same subset (or first 100 of subset – subset size is 100)
calib_videos = video_files[:100]   # all subset videos
ear_lo, ear_hi = calibrate_eye_ratio(calib_videos)

# Extract features
data, labels, skipped = [], [], 0

for vp in video_files:
    fname = os.path.basename(vp)
    nl = fname.lower()
    if nl.startswith('drowsy'):
        label = 1
    elif nl.startswith('notdrowsy'):
        label = 0
    else:
        print(f"⚠️  Skipping '{fname}': must start with 'drowsy' or 'notdrowsy'")
        skipped += 1
        continue

    print(f"▶ {fname}  ({'drowsy' if label else 'alert'})")
    try:
        feats = process_video(vp, ear_lo, ear_hi)
    except Exception as ex:
        print(f"  ❌ Exception: {ex}"); skipped += 1
        continue

    if feats:
        data.append(feats)
        labels.append(label)
        print(f"  ✅ mean_EAR={feats[0]:.3f}  perclos={feats[3]:.3f}  "
              f"blinks={feats[4]}  yawns={feats[13]}\n")
    else:
        skipped += 1
        print(f"  ❌ Failed\n")

print("─"*60)
print(f"Extracted: {len(data)}  |  Skipped: {skipped}")

if not data:
    print("\n❌ Nothing extracted.")
    print("📌 Run: python debug_video.py mp4_clips/drowsy_sleepyCombination_clip000.mp4")
    sys.exit(1)

df = pd.DataFrame(data, columns=COLUMNS)
df['label'] = labels
df.to_csv(OUTPUT_CSV, index=False)
print(f"\n✅ Saved → {OUTPUT_CSV}")
print(f"   {df.shape[0]} rows × {df.shape[1]} cols")
print(df.head())

# Save calibration values so realtime_alarm.py can use them
import json
calib = {"ear_lo": ear_lo, "ear_hi": ear_hi}
calib_path = os.path.join(SCRIPT_DIR, "calibration.json")
with open(calib_path, "w") as f:
    json.dump(calib, f)
print(f"✅ Calibration saved → {calib_path}")