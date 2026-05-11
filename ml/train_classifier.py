"""
Training script: generates synthetic resume data, trains TF-IDF + skill binarizer,
fits GradientBoosting classifier and neural network, saves all to saved_models/.
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

from app.utils.preprocessing import preprocess, SKILL_KEYWORDS
from app.services.features import build_tfidf_vectorizer, build_skill_binarizer
from app.services.classifier import train_classifier
from app.services.neural import train_neural_model
from sklearn.preprocessing import LabelEncoder

CATEGORIES = {
    "Software Engineering":  ["python","java","c++","django","spring boot","rest api","microservices","git","sql","docker"],
    "Data Science":          ["python","machine learning","pandas","numpy","scikit-learn","tensorflow","pytorch","statistics","nlp","deep learning"],
    "Web Development":       ["javascript","react","html","css","typescript","node.js","vue","angular","webpack","sass"],
    "DevOps":                ["docker","kubernetes","aws","terraform","ci/cd","linux","ansible","jenkins","monitoring","bash"],
    "Data Analytics":        ["excel","sql","tableau","power bi","statistics","python","data visualization","reporting","etl","pivot tables"],
    "Cloud Computing":       ["aws","azure","gcp","terraform","kubernetes","serverless","networking","iam","s3","lambda"],
    "Mobile Development":    ["swift","kotlin","java","ios","android","react native","flutter","firebase","xcode","rest api"],
    "Quality Assurance":     ["selenium","pytest","manual testing","ci/cd","java","jira","test cases","bug tracking","automation","api testing"],
    "Security":              ["networking","penetration testing","siem","linux","python","firewalls","encryption","vulnerability","incident response","compliance"],
    "Research":              ["python","deep learning","pytorch","mathematics","research","nlp","computer vision","publications","statistics","transformers"],
}

TEMPLATES = [
    "Experienced {cat} professional with expertise in {skills}. Worked on multiple projects involving {skills2}.",
    "Skilled in {skills} with {n} years of experience in {cat}. Proficient with {skills2} and related tools.",
    "{n} years of hands-on {cat} experience. Core skills: {skills}. Also familiar with {skills2}.",
    "Passionate {cat} engineer. Strong background in {skills}. Additional exposure to {skills2}.",
    "Results-driven {cat} specialist with deep knowledge of {skills}. Used {skills2} in production environments.",
]

def generate_resume_text(category: str, skills: list) -> str:
    import random
    template = random.choice(TEMPLATES)
    n = random.randint(1, 8)
    random.shuffle(skills)
    s1 = ", ".join(skills[:4])
    s2 = ", ".join(skills[4:8]) if len(skills) > 4 else skills[0]
    return template.format(cat=category, skills=s1, skills2=s2, n=n)

def generate_dataset(samples_per_class: int = 80):
    texts, labels, skills_list = [], [], []
    import random
    for category, skill_pool in CATEGORIES.items():
        for _ in range(samples_per_class):
            n_skills = random.randint(4, len(skill_pool))
            chosen = random.sample(skill_pool, n_skills)
            noise_skills = random.sample(SKILL_KEYWORDS, random.randint(0, 3))
            all_skills = list(set(chosen + noise_skills))
            text = generate_resume_text(category, all_skills)
            texts.append(preprocess(text))
            labels.append(category)
            skills_list.append(all_skills)
    return texts, labels, skills_list

def main():
    print("=" * 60)
    print("  Resume Analyzer — Model Training")
    print("=" * 60)

    print("\n[1/6] Generating synthetic training data...")
    texts, labels, skills_list = generate_dataset(samples_per_class=80)
    print(f"      Generated {len(texts)} samples across {len(CATEGORIES)} categories.")

    print("\n[2/6] Building TF-IDF vectorizer...")
    vectorizer = build_tfidf_vectorizer(texts, max_features=3000)
    tfidf_matrix = vectorizer.transform(texts).toarray()

    print("\n[3/6] Building skill binarizer...")
    mlb = build_skill_binarizer(skills_list)
    skill_matrix = mlb.transform(skills_list)

    X = np.concatenate([tfidf_matrix, skill_matrix], axis=1)
    print(f"      Feature matrix shape: {X.shape}")

    le = LabelEncoder()
    y = le.fit_transform(labels)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    print("\n[4/6] Training Gradient Boosting classifier...")
    model, le_saved = train_classifier(X_train, le.inverse_transform(y_train).tolist())
    y_pred = model.predict(X_test)
    print("\n--- Classification Report ---")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    print("\n[5/6] Training Neural Network...")
    train_neural_model(X_train, y_train, num_classes=len(CATEGORIES), epochs=30)

    print("\n[6/6] All models saved to saved_models/")
    print("\n✅ Training complete! You can now start the API.")
    print("   Run: uvicorn app.main:app --reload --port 8000")

if __name__ == "__main__":
    main()