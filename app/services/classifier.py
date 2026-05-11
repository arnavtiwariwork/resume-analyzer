import numpy as np
import joblib
import os
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

MODEL_PATH = "saved_models/classifier.pkl"
LABEL_ENCODER_PATH = "saved_models/label_encoder.pkl"


def train_classifier(X: np.ndarray, y: list) -> tuple:
    """Train an ensemble of classifiers and return best model + label encoder."""
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    model = GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=4,
        random_state=42,
    )
    model.fit(X, y_enc)

    os.makedirs("saved_models", exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(le, LABEL_ENCODER_PATH)
    print(f"[Classifier] Model saved to {MODEL_PATH}")
    return model, le


def load_classifier():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Classifier model not found. Run train_classifier.py first.")
    model = joblib.load(MODEL_PATH)
    le = joblib.load(LABEL_ENCODER_PATH)
    return model, le


def predict_category(combined_vector: np.ndarray) -> dict:
    """Predict job category for a resume feature vector."""
    model, le = load_classifier()
    vec = combined_vector.reshape(1, -1)
    pred_enc = model.predict(vec)[0]
    category = le.inverse_transform([pred_enc])[0]

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(vec)[0]
        top_indices = np.argsort(proba)[::-1][:3]
        top_categories = [
            {"category": le.inverse_transform([i])[0], "confidence": round(float(proba[i]), 3)}
            for i in top_indices
        ]
    else:
        top_categories = [{"category": category, "confidence": 1.0}]

    return {
        "predicted_category": category,
        "top_predictions": top_categories,
    }