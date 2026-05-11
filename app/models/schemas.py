from pydantic import BaseModel
from typing import List, Optional, Dict, Any


class SkillMatch(BaseModel):
    skill: str
    matched: bool


class JobRecommendation(BaseModel):
    job_id: int
    title: str
    category: str
    required_skills: List[str]
    description: str
    experience_years: int
    matched_skills: List[str]
    missing_skills: List[str]
    match_score: float
    skill_overlap_pct: float


class CategoryPrediction(BaseModel):
    category: str
    confidence: float


class ResumeAnalysisResponse(BaseModel):
    name: str
    email: str
    phone: str
    skills: List[str]
    experience_years: int
    predicted_category: str
    category_confidence: float
    neural_predicted_category: str
    neural_confidence: float
    top_predictions: List[CategoryPrediction]
    recommendations: List[JobRecommendation]
    processing_time_ms: float


class HealthResponse(BaseModel):
    status: str
    models_loaded: bool
    message: str