from pathlib import Path
import joblib
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.joblib"


def main():
    data = load_breast_cancer(as_frame=True)
    df = data.frame.copy()

    # Keep the first 5 features for a simple Streamlit UI
    selected_features = [
        "mean radius",
        "mean texture",
        "mean perimeter",
        "mean area",
        "mean smoothness",
    ]

    X = df[selected_features]
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000, random_state=42)),
        ]
    )

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    artifact = {
        "model": pipeline,
        "features": selected_features,
        "target_names": list(data.target_names),
        "accuracy": accuracy,
        "dataset_name": "Breast Cancer Wisconsin Diagnostic Dataset",
    }

    joblib.dump(artifact, MODEL_PATH)
    print(f"Model saved to: {MODEL_PATH}")
    print(f"Accuracy: {accuracy:.4f}")


if __name__ == "__main__":
    main()
