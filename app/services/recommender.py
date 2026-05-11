import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
import os

JOBS_CSV = "data/jobs.csv"


def load_jobs() -> pd.DataFrame:
    if not os.path.exists(JOBS_CSV):
        raise FileNotFoundError(f"Jobs data not found at {JOBS_CSV}")
    return pd.read_csv(JOBS_CSV)


def recommend_jobs(resume_skills: list, resume_text: str, predicted_category: str, top_n: int = 5) -> list:
    """
    Recommend top N jobs based on:
    1. Skill overlap (Jaccard similarity)
    2. Text similarity (TF-IDF cosine)
    3. Category match bonus
    """
    jobs_df = load_jobs()
    resume_skills_set = set([s.lower() for s in resume_skills])
    results = []

    all_texts = list(jobs_df['description'].fillna('') + ' ' + jobs_df['required_skills'].fillna(''))
    all_texts.append(resume_text)

    tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    tfidf_matrix = tfidf.fit_transform(all_texts)
    resume_vec = tfidf_matrix[-1]
    job_vecs = tfidf_matrix[:-1]
    cosine_scores = cosine_similarity(resume_vec, job_vecs)[0]

    for idx, row in jobs_df.iterrows():
        job_skills = set([s.strip().lower() for s in str(row['required_skills']).split(',')])
        if not job_skills:
            jaccard = 0.0
        else:
            intersection = resume_skills_set & job_skills
            union = resume_skills_set | job_skills
            jaccard = len(intersection) / len(union) if union else 0.0

        matched_skills = list(resume_skills_set & job_skills)
        missing_skills = list(job_skills - resume_skills_set)

        category_bonus = 0.1 if str(row['category']).lower() == predicted_category.lower() else 0.0
        text_sim = float(cosine_scores[idx])
        final_score = (0.5 * jaccard) + (0.4 * text_sim) + category_bonus

        results.append({
            "job_id": int(row['job_id']),
            "title": row['title'],
            "category": row['category'],
            "required_skills": [s.strip() for s in str(row['required_skills']).split(',')],
            "description": row['description'],
            "experience_years": int(row['experience_years']),
            "matched_skills": matched_skills,
            "missing_skills": missing_skills[:5],
            "match_score": round(final_score, 4),
            "skill_overlap_pct": round(jaccard * 100, 1),
        })

    results.sort(key=lambda x: x['match_score'], reverse=True)
    return results[:top_n]