"""
train_save_model.py
───────────────────
Run this ONCE locally before deploying to Vercel.
It trains the RandomForest on your Google Sheets data and saves
a serialised model to model/crop_model.pkl — commit that file to git.

Usage:
    python train_save_model.py

Or with a local CSV:
    python train_save_model.py --csv path/to/your_dataset.csv
"""

import argparse
import pickle
import warnings
from pathlib import Path

import numpy  as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler

warnings.filterwarnings("ignore")

SHEET_ID  = "1RNt1CpFhEdboKRa6fd7VA6-ccAMoadUCQ4fiNK5EyvE"
SHEET_URL = f"https://docs.google.com/spreadsheets/d/{SHEET_ID}/export?format=csv&gid=0"

FEATURE_NAMES = [
    "Soilcolor",
    "Ph", "K", "P", "N", "Zn", "S",
    "QV2M-W", "QV2M-Sp", "QV2M-Su", "QV2M-Au",
    "T2M_MAX-W", "T2M_MAX-Sp", "T2M_MAX-Su", "T2M_MAX-Au",
    "T2M_MIN-W", "T2M_MIN-Sp", "T2M_MIN-Su", "T2M_MIN-Au",
    "PRECTOTCORR-W", "PRECTOTCORR-Sp", "PRECTOTCORR-Su", "PRECTOTCORR-Au",
    "WD10M", "GWETTOP", "CLOUD_AMT", "WS2M_RANGE", "PS",
]


def load_data(csv_path: str | None) -> pd.DataFrame:
    if csv_path:
        print(f"📂 Loading from local CSV: {csv_path}")
        return pd.read_csv(csv_path)
    print(f"🌐 Loading from Google Sheets …")
    df = pd.read_csv(SHEET_URL)
    print(f"   ✓ Loaded {len(df):,} rows")
    return df


def train(df: pd.DataFrame) -> dict:
    data = df.copy()

    le_soil = LabelEncoder()
    data["Soilcolor"] = le_soil.fit_transform(data["Soilcolor"].astype(str))

    le_label = LabelEncoder()
    y = le_label.fit_transform(data["label"])
    X = data.drop(columns=["label"])

    print(f"🌱 Training RandomForest on {len(X):,} samples, {X.shape[1]} features …")
    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    rf.fit(X_scaled, y)

    # Quick accuracy check
    from sklearn.metrics import accuracy_score
    preds = rf.predict(X_scaled)
    acc   = accuracy_score(y, preds)
    print(f"   ✓ Training accuracy: {acc * 100:.2f}%  (classes: {list(le_label.classes_)})")

    stats = data[FEATURE_NAMES].agg(["min", "max", "mean"]).to_dict()
    return dict(rf=rf, scaler=scaler, le_soil=le_soil, le_label=le_label, stats=stats)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=None, help="Path to local CSV dataset")
    args = parser.parse_args()

    df    = load_data(args.csv)
    model = train(df)

    out_dir  = Path("model")
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "crop_model.pkl"

    with open(out_path, "wb") as f:
        pickle.dump(model, f)

    size_kb = out_path.stat().st_size / 1024
    print(f"💾 Saved → {out_path}  ({size_kb:.1f} KB)")
    print("✅ Done! Commit model/crop_model.pkl then deploy to Vercel.")


if __name__ == "__main__":
    main()
