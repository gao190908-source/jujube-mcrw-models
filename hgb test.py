import os
import joblib
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IN_PATH = os.path.join(BASE_DIR, "test_data", "s2_10m_cls_sample.npy")
OUT_PATH = os.path.join(BASE_DIR, "results", "hgb_cls_pred.csv")
os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

if __name__ == "__main__":
    X = np.load(IN_PATH)  # shape: (N, 128), 8 dates x 16 features

    # Average predicted probabilities from the 5 HGB classifiers
    probs = []
    for seed in range(6401, 6406):
        clf = joblib.load(os.path.join(BASE_DIR, "weights", f"orchard_hgb_seed{seed}.joblib"))
        probs.append(clf.predict_proba(X)[:, 1])
    prob_mean = np.mean(probs, axis=0)
    pred_cls = (prob_mean >= 0.5).astype(int)

    out = pd.DataFrame({
        "sample_id": [f"P{i:03d}" for i in range(1, len(prob_mean) + 1)],
        "orchard_prob": np.round(prob_mean, 5),
        "pred_class": pred_cls,  # 1 = orchard, 0 = non-orchard
    })
    out.to_csv(OUT_PATH, index=False)

    print(f"Predicted {len(pred_cls)} pixels: orchard={(pred_cls == 1).sum()}, non-orchard={(pred_cls == 0).sum()}")
    print("Saved to:", OUT_PATH)
