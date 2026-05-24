# Driver Drowsiness Detection

Real‑time driver drowsiness detection using **18 mathematical features** (eye openness ratio, PERCLOS, blink rate, yawn detection, entropy, zero‑crossing rate, etc.) and a **Random Forest** classifier. The system displays drowsiness/attention levels on a live webcam feed and triggers an audible alarm when the driver is drowsy for more than 3 seconds.

---

## 🚀 Features

- **Real‑time detection** – works with any standard webcam (30 fps).
- **Mathematical feature extraction** – 18 handcrafted features derived from facial landmarks (eye and mouth bounding boxes).
- **Random Forest classifier** – trained on your own video dataset.
- **Visual HUD** – shows drowsiness percentage, attention percentage, and descriptive levels (FULLY ALERT, SLIGHTLY TIRED, MODERATELY DROWSY, SEVERELY DROWSY).
- **Audible alarm** – beeps when drowsy for 3 consecutive seconds; stops immediately when alert.
- **No deep learning** – runs on any CPU, no GPU required.

---

## 📁 Project Structure
├── mp4_clips/ # Your dataset (video clips) – not included in repo
├── extract_features.py # Extracts 18 features from MP4 clips → features.csv
├── train_rf.py # Trains Random Forest model and saves it
├── realtime_alarm_rf.py # Real‑time detection with alarm
├── features.csv # Extracted features (generated)
├── drowsy_model_rf.pkl # Trained model (generated)
├── scaler.pkl # StandardScaler (generated)
├── requirements.txt # Python dependencies
└── README.md # This file


---

## 📦 Dataset

We used a subset of the **NTHU Driver Drowsiness Detection (NTHU‑DDD)** dataset.  
Download the subset (≈500 MB) from the official page:  
👉 [https://cv.cs.nthu.edu.tw/php/callforpaper/ddd/](https://cv.cs.nthu.edu.tw/php/callforpaper/ddd/)

Alternatively, you can use:
- [Kaggle Driver Drowsiness Dataset](https://www.kaggle.com/datasets/serenaraju/driver-drowsiness-dataset) (≈200 MB)
- [YawDD front view](https://www.irit.fr/~Slim.Ouni/Projets/YawDD/YawDD_Front.rar) (≈300 MB)

**After downloading**, place your video files (`.mp4`) directly inside the `mp4_clips/` folder.  
Filenames must start with `drowsy_` or `notdrowsy_` (e.g., `drowsy_sleepyCombination_clip000.mp4`).

---

## 🛠 Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/MariaZaidi-code/driver-drowsiness-detection.git
   cd driver-drowsiness-detection

   python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows

pip install -r requirements.txt

1. Extract features from videos
bash
python extract_features.py
This creates features.csv (18 features per video clip).

2. Train the Random Forest model
bash
python train_rf.py
Saves drowsy_model_rf.pkl and scaler.pkl.

3. Real‑time drowsiness detection
bash
python realtime_alarm_rf.py
Webcam opens.

The HUD shows drowsiness percentage, attention percentage, and a level description.

If the driver is drowsy for 3 seconds, a beep sounds.

The alarm stops immediately when the driver becomes alert.

Press q to quit.

📊 Mathematical Features (18)
#	Feature	Description
1	mean_ear	Mean Eye Openness Ratio (height/width of eye bounding box)
2	std_ear	Standard deviation of EAR
3	min_ear	Minimum EAR
4	perclos	Percentage of time eyes are closed (EAR < threshold)
5	blink_count	Number of blinks in the clip
6	avg_blink_dur	Average blink duration (frames)
7	blink_rate_pm	Blinks per minute
8	mean_closure_speed	Average speed of eye closure during blinks
9	blink_rhythm_index	Coefficient of variation of inter‑blink intervals
10	dynamic_perclos	PERCLOS using personalised threshold (70% of initial mean EAR)
11	ear_entropy	Shannon entropy of EAR signal
12	ear_zcr	Zero‑crossing rate of EAR signal
13	mean_mar	Mean Mouth Aspect Ratio (height/width of mouth box)
14	yawn_count	Number of yawns (MAR > 0.45 for consecutive frames)
15	avg_yawn_dur	Average yawn duration (frames)
16	yawn_rate_pm	Yawns per minute
17	mar_entropy	Entropy of MAR signal
18	cd_score	Composite drowsiness score (weighted sum of PERCLOS, blink rate, yawn rate, dynamic PERCLOS)
🎥 Sample Output
text
Real‑time drowsiness detection (Random Forest). Press 'q' to quit.
State: DROWSY (0.82)
Drowsiness: 82%
Attention: 18%
Level: SEVERELY DROWSY
🔔 ALARM! Drowsy for too long.
🤝 Contributing
Feel free to open issues or pull requests. For major changes, please discuss them first.
