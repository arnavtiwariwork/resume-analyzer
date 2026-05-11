import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MultiLabelBinarizer
import joblib
import os

VECTORIZER_PATH = "saved_models/tfidf_vectorizer.pkl"
MLB_PATH = "saved_models/mlb_skills.pkl"


def build_tfidf_vectorizer(corpus: list, max_features: int = 5000) -> TfidfVectorizer:
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=1,
    )
    vectorizer.fit(corpus)
    os.makedirs("saved_models", exist_ok=True)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    return vectorizer


def load_tfidf_vectorizer() -> TfidfVectorizer:
    if not os.path.exists(VECTORIZER_PATH):
        raise FileNotFoundError("TF-IDF vectorizer not found. Train first.")
    return joblib.load(VECTORIZER_PATH)


def build_skill_binarizer(skills_lists: list) -> MultiLabelBinarizer:
    mlb = MultiLabelBinarizer()
    mlb.fit(skills_lists)
    os.makedirs("saved_models", exist_ok=True)
    joblib.dump(mlb, MLB_PATH)
    return mlb


def load_skill_binarizer() -> MultiLabelBinarizer:
    if not os.path.exists(MLB_PATH):
        raise FileNotFoundError("Skill binarizer not found. Train first.")
    return joblib.load(MLB_PATH)


def extract_features(cleaned_text: str, skills: list) -> dict:
    """
    Extract TF-IDF + skill binary features for a single resume.
    Returns a feature dict for downstream use.
    """
    vectorizer = load_tfidf_vectorizer()
    mlb = load_skill_binarizer()

    tfidf_vec = vectorizer.transform([cleaned_text]).toarray()[0]
    skill_vec = mlb.transform([skills])[0]

    return {
        "tfidf_vector": tfidf_vec,
        "skill_vector": skill_vec,
        "combined_vector": np.concatenate([tfidf_vec, skill_vec]),
    }


def get_combined_feature_vector(cleaned_text: str, skills: list) -> np.ndarray:
    feats = extract_features(cleaned_text, skills)
    return feats["combined_vector"]