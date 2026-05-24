import cv2
import os
import glob

TRAIN_DIR = "train"
OUTPUT_DIR = "mp4_clips"
FPS = 30
CLIP_DURATION = 4                  # seconds
FRAMES_PER_CLIP = FPS * CLIP_DURATION

os.makedirs(OUTPUT_DIR, exist_ok=True)

# --- Process drowsy class (each subfolder is one video) ---
drowsy_dir = os.path.join(TRAIN_DIR, "drowsy")
for sub in os.listdir(drowsy_dir):
    sub_path = os.path.join(drowsy_dir, sub)
    if not os.path.isdir(sub_path):
        continue
    images = sorted(glob.glob(os.path.join(sub_path, "*.jpg")))
    if not images:
        continue
    # Split the sequence into clips of FRAMES_PER_CLIP
    for start in range(0, len(images), FRAMES_PER_CLIP):
        batch = images[start:start+FRAMES_PER_CLIP]
        if len(batch) < FRAMES_PER_CLIP:
            continue   # discard incomplete last clip
        clip_name = f"drowsy_{sub}_clip{start//FRAMES_PER_CLIP:03d}.mp4"
        out_path = os.path.join(OUTPUT_DIR, clip_name)
        # read first frame to get size
        img0 = cv2.imread(batch[0])
        h, w = img0.shape[:2]
        out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), FPS, (w, h))
        for img_file in batch:
            frame = cv2.imread(img_file)
            out.write(frame)
        out.release()
        print(f"Created {out_path}")

# --- Process notdrowsy class (all images in one folder, split into clips) ---
notdrowsy_dir = os.path.join(TRAIN_DIR, "notdrowsy")
if os.path.exists(notdrowsy_dir):
    images = sorted(glob.glob(os.path.join(notdrowsy_dir, "*.jpg")))
    for start in range(0, len(images), FRAMES_PER_CLIP):
        batch = images[start:start+FRAMES_PER_CLIP]
        if len(batch) < FRAMES_PER_CLIP:
            continue
        clip_name = f"notdrowsy_clip{start//FRAMES_PER_CLIP:03d}.mp4"
        out_path = os.path.join(OUTPUT_DIR, clip_name)
        img0 = cv2.imread(batch[0])
        h, w = img0.shape[:2]
        out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), FPS, (w, h))
        for img_file in batch:
            frame = cv2.imread(img_file)
            out.write(frame)
        out.release()
        print(f"Created {out_path}")

print("All clips saved in 'mp4_clips' folder.")