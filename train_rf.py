"""
train_rf.py
============
Trains a Random Forest on features.csv and saves the model.
Run AFTER extract_features.py has produced features.csv.
"""

import pandas as pd
import numpy as np
import os, sys, joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
CSV_PATH    = os.path.join(SCRIPT_DIR, "features.csv")
MODEL_PATH  = os.path.join(SCRIPT_DIR, "drowsy_model_rf.pkl")   # Changed to match realtime script
SCALER_PATH = os.path.join(SCRIPT_DIR, "scaler.pkl")

# ── Load data ─────────────────────────────────────────────────────────────────
if not os.path.exists(CSV_PATH):
    sys.exit(f"ERROR: {CSV_PATH} not found. Run extract_features.py first.")

df = pd.read_csv(CSV_PATH)
print(f"Dataset: {df.shape[0]} rows × {df.shape[1]} cols")
print(f"Label distribution:\n{df['label'].value_counts().rename({0:'alert',1:'drowsy'})}\n")

if df.shape[0] < 4:
    sys.exit("Need at least 4 samples (2 per class) to train.")

X = df.drop(columns=['label']).values
y = df['label'].values
FEATURE_NAMES = list(df.drop(columns=['label']).columns)
print(f"Using {len(FEATURE_NAMES)} features: {FEATURE_NAMES[:3]}...")

# ── Split ─────────────────────────────────────────────────────────────────────
test_size = 0.25 if len(y) >= 8 else 0.0   # if very few samples, skip hold-out
if test_size > 0:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y)
else:
    X_train, X_test, y_train, y_test = X, X, y, y
    print("⚠️  Very few samples — evaluating on training data (collect more videos!)\n")

# ── Scaler ────────────────────────────────────────────────────────────────────
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
if test_size > 0:
    X_test_s = scaler.transform(X_test)
else:
    X_test_s = X_train_s

# ── Random Forest Model ──────────────────────────────────────────────────────
rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    min_samples_split=2,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)
rf.fit(X_train_s, y_train)

# ── Evaluation ────────────────────────────────────────────────────────────────
y_pred = rf.predict(X_test_s)
y_prob = rf.predict_proba(X_test_s)[:, 1]

print("\n" + "="*50)
print("CLASSIFICATION REPORT")
print("="*50)
print(classification_report(y_test, y_pred, target_names=['Alert','Drowsy']))

print("Confusion Matrix (rows=actual, cols=predicted):")
cm = confusion_matrix(y_test, y_pred)
print(f"          Alert  Drowsy")
print(f"Alert     {cm[0][0]:5d}  {cm[0][1]:6d}")
print(f"Drowsy    {cm[1][0]:5d}  {cm[1][1]:6d}")

try:
    auc = roc_auc_score(y_test, y_prob)
    print(f"\nROC-AUC: {auc:.3f}")
except:
    pass

# ── Cross‑validation (only if enough samples) ────────────────────────────────
if len(y) >= 6:
    cv = StratifiedKFold(n_splits=min(5, len(y)//2), shuffle=True, random_state=42)
    # Re‑scale full X for CV (fit on each fold inside pipeline)
    from sklearn.pipeline import Pipeline
    pipe = Pipeline([('scaler', StandardScaler()), ('rf', rf)])
    cv_scores = cross_val_score(pipe, X, y, cv=cv, scoring='accuracy')
    print(f"\nCross-val accuracy: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

# ── Feature importance (top 10) ──────────────────────────────────────────────
print("\n── Top Features (by importance) ──────────────────────")
importances = rf.feature_importances_
sorted_idx = np.argsort(importances)[::-1]
for rank, i in enumerate(sorted_idx[:10], 1):
    bar = "█" * int(importances[i] * 50)
    print(f"  {rank:2d}. {FEATURE_NAMES[i]:<25s} {importances[i]:.4f}  {bar}")

# ── Save model and scaler ────────────────────────────────────────────────────
joblib.dump(rf, MODEL_PATH)
joblib.dump(scaler, SCALER_PATH)
print(f"\n✅ Model  saved → {MODEL_PATH}")
print(f"✅ Scaler saved → {SCALER_PATH}")
print("\nNow run:  python realtime_alarm_rf.py")