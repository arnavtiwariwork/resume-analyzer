import numpy as np
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

MODEL_PATH = "saved_models/neural_model.keras"


def build_neural_model(input_dim: int, num_classes: int) -> keras.Model:
    """Build a feed-forward neural network for category classification."""
    model = keras.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(512, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(num_classes, activation='softmax'),
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy'],
    )
    return model


def train_neural_model(X: np.ndarray, y: np.ndarray, num_classes: int, epochs: int = 30) -> keras.Model:
    """Train neural model and save to disk."""
    model = build_neural_model(X.shape[1], num_classes)
    callbacks = [
        keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=3),
    ]
    model.fit(
        X, y,
        epochs=epochs,
        batch_size=16,
        validation_split=0.15,
        callbacks=callbacks,
        verbose=1,
    )
    os.makedirs("saved_models", exist_ok=True)
    model.save(MODEL_PATH)
    print(f"[Neural] Model saved to {MODEL_PATH}")
    return model


def load_neural_model() -> keras.Model:
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Neural model not found. Run train_classifier.py first.")
    return keras.models.load_model(MODEL_PATH)


def neural_predict(combined_vector: np.ndarray, label_encoder) -> dict:
    """Predict category using the neural model."""
    model = load_neural_model()
    vec = combined_vector.reshape(1, -1)
    proba = model.predict(vec, verbose=0)[0]
    top_indices = np.argsort(proba)[::-1][:3]
    top_preds = [
        {"category": label_encoder.inverse_transform([i])[0], "confidence": round(float(proba[i]), 3)}
        for i in top_indices
    ]
    return {
        "predicted_category": top_preds[0]["category"],
        "top_predictions": top_preds,
    }