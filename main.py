from pathlib import Path
import json
import pandas as pd

from src.data_loader import load_train_data
from src.preprocessing import add_rul, add_failure_label
from src.features import add_rolling_features, add_lag_features
from src.train import train_random_forest


def main():
    raw_path = Path("data/raw/train_FD001.txt")
    df = load_train_data(raw_path)

    df = add_rul(df)
    df = add_failure_label(df, threshold=30)

    sensor_cols = [col for col in df.columns if col.startswith("sensor_")]

    df = add_rolling_features(df, sensor_cols=sensor_cols[:8], window=5)
    df = add_lag_features(df, sensor_cols=sensor_cols[:8], lag=1)

    model, report, roc_auc, cm, feature_cols = train_random_forest(df)

    Path("results/metrics").mkdir(parents=True, exist_ok=True)

    with open("results/metrics/classification_report.json", "w") as f:
        json.dump(report, f, indent=2)

    with open("results/metrics/summary.txt", "w") as f:
        f.write(f"ROC-AUC: {roc_auc:.4f}\n")
        f.write(f"Confusion Matrix:\n{cm}\n")

    print("Training complete.")
    print(f"ROC-AUC: {roc_auc:.4f}")
    print("Confusion Matrix:")
    print(cm)


if __name__ == "__main__":
    main()