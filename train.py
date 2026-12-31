from pathlib import Path
import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs",
    "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal"
]

def main():
    data_path = Path("data/heart.csv")
    model_dir = Path("model")
    model_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)
    X = df[FEATURES]
    y = (df["target"] > 0).astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, random_state=42))
    ])

    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_test)
    probs = pipeline.predict_proba(X_test)[:, 1]
    print(f"Test Accuracy: {accuracy_score(y_test, preds):.4f}")
    print(f"Test ROC-AUC : {roc_auc_score(y_test, probs):.4f}")

    out_path = model_dir / "heart_model.joblib"
    joblib.dump(pipeline, out_path)
    print(f"Saved model to {out_path}")

if __name__ == "__main__":
    main()