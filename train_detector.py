"""Train the ML detector (Random Forest or XGBoost) and save it.

Examples:
    python train_detector.py                                   # synthetic data
    python train_detector.py --model xgb --smote
    python train_detector.py --data CIC.csv --label-col Label --auto-features
"""
import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

import config


def clean(df, features):
    X = df[features].replace([np.inf, -np.inf], np.nan)
    return X.fillna(X.median(numeric_only=True))


def build_model(kind):
    if kind == "xgb":
        try:
            from xgboost import XGBClassifier
        except ImportError:
            raise SystemExit("xgboost is not installed. Run: pip install xgboost (or use --model rf)")
        return XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.1, eval_metric="mlogloss", n_jobs=-1)
    return RandomForestClassifier(n_estimators=250, max_depth=None, class_weight="balanced", n_jobs=-1, random_state=42)


def train(data_path=None, label_col=config.LABEL_COL, model_kind="rf", auto_features=False, use_smote=False, test_size=0.25):
    if data_path is None:
        if not config.SAMPLE_CSV.exists():
            import generate_sample_data

            config.DATA_DIR.mkdir(exist_ok=True)
            generate_sample_data.generate().to_csv(config.SAMPLE_CSV, index=False)
        data_path = config.SAMPLE_CSV

    df = pd.read_csv(data_path)
    df.columns = [c.strip() for c in df.columns]  # CIC-IDS2017 headers have spaces
    if label_col not in df.columns:
        raise SystemExit(f"Label column '{label_col}' not found. Columns: {list(df.columns)[:15]}...")

    if auto_features:
        features = [c for c in df.select_dtypes(include=[np.number]).columns if c != label_col]
    else:
        features = config.FEATURES
    X, y_text = clean(df, features), df[label_col].astype(str)

    le = LabelEncoder().fit(y_text)
    y = le.transform(y_text)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, stratify=y, random_state=42)

    if use_smote:
        try:
            from imblearn.over_sampling import SMOTE

            X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
            print("SMOTE applied to training data.")
        except ImportError:
            print("imbalanced-learn not installed, skipping SMOTE (pip install imbalanced-learn).")

    model = build_model(model_kind)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    p, r, f1, _ = precision_recall_fscore_support(y_test, pred, average="weighted", zero_division=0)
    report = classification_report(y_test, pred, target_names=le.classes_, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_test, pred).tolist()
    metrics = {
        "model": model_kind,
        "dataset": str(data_path),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision_weighted": float(p),
        "recall_weighted": float(r),
        "f1_weighted": float(f1),
        "classes": list(le.classes_),
        "confusion_matrix": cm,
        "per_class": report,
    }

    config.MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": model, "features": features, "label_encoder": le}, config.MODEL_PATH)
    config.METRICS_PATH.write_text(json.dumps(metrics, indent=2))

    print(classification_report(y_test, pred, target_names=le.classes_, zero_division=0))
    print("Confusion matrix (rows = true, cols = predicted):")
    print(pd.DataFrame(cm, index=le.classes_, columns=le.classes_))
    print(f"\nAccuracy {metrics['accuracy']:.3f} | weighted F1 {metrics['f1_weighted']:.3f}")
    print(f"Model saved to {config.MODEL_PATH}")
    return metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, help="CSV path (default: synthetic sample data)")
    ap.add_argument("--label-col", default=config.LABEL_COL)
    ap.add_argument("--model", choices=["rf", "xgb"], default="rf")
    ap.add_argument("--auto-features", action="store_true", help="use all numeric columns (for CIC-IDS2017 / UNSW-NB15)")
    ap.add_argument("--smote", action="store_true")
    a = ap.parse_args()
    train(a.data, a.label_col, a.model, a.auto_features, a.smote)
