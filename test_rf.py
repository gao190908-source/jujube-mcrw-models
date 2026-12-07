import os
import sys
import joblib
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = sys.argv[1] if len(sys.argv) > 1 else os.path.join(BASE_DIR, "test_data", "s2_20m_sample.csv")
OUT_PATH = os.path.join(BASE_DIR, "results", "rf_width_pred.csv")
os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

# 10 Sentinel-2 reflectance bands + 5 vegetation indices
FEATURE_COLS = [
    "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12",
    "NDRE", "CIre", "OSAVI", "EVI", "SAVI",
]

if __name__ == "__main__":
    df = pd.read_csv(CSV_PATH)
    X = df[FEATURE_COLS].to_numpy(dtype=np.float64)

    rf = joblib.load(os.path.join(BASE_DIR, "weights", "WIDTH_RF_F15_Q.joblib"))
    pred = rf.predict(X)

    df["pred_mcrw_m"] = np.round(pred, 4)
    df.to_csv(OUT_PATH, index=False)

    print(f"Loaded RF model (n_estimators={rf.n_estimators}, max_depth={rf.max_depth}, min_samples_leaf={rf.min_samples_leaf})")
    print(f"Predicted {len(pred)} samples: min={pred.min():.3f} m, mean={pred.mean():.3f} m, max={pred.max():.3f} m")
    print("Saved to:", OUT_PATH)
