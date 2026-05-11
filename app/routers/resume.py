import time
from fastapi import APIRouter, UploadFile, File, HTTPException
from app.models.schemas import ResumeAnalysisResponse, HealthResponse
from app.services.parser import parse_resume
from app.services.features import get_combined_feature_vector
from app.services.classifier import predict_category, load_classifier
from app.services.recommender import recommend_jobs
from app.services.neural import neural_predict, load_neural_model

router = APIRouter(prefix="/resume", tags=["Resume Analysis"])


def check_models_loaded() -> bool:
    try:
        load_classifier()
        load_neural_model()
        return True
    except:
        return False


@router.get("/health", response_model=HealthResponse)
def health_check():
    loaded = check_models_loaded()
    return HealthResponse(
        status="ok" if loaded else "degraded",
        models_loaded=loaded,
        message="All models ready." if loaded else "Models not trained yet. Run train_classifier.py",
    )


@router.post("/analyze", response_model=ResumeAnalysisResponse)
async def analyze_resume(file: UploadFile = File(...)):
    start_time = time.time()

    allowed_types = ["application/pdf",
                     "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                     "text/plain"]
    if file.content_type not in allowed_types:
        raise HTTPException(status_code=400, detail="Only PDF, DOCX, or TXT files are supported.")

    file_bytes = await file.read()
    if len(file_bytes) > 10 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File size must be under 10MB.")

    parsed = parse_resume(file_bytes, file.filename)

    try:
        combined_vec = get_combined_feature_vector(parsed["cleaned_text"], parsed["skills"])
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="Models not trained yet. Run python ml/train_classifier.py")

    ml_result = predict_category(combined_vec)
    _, le = load_classifier()
    nn_result = neural_predict(combined_vec, le)

    recommendations = recommend_jobs(
        resume_skills=parsed["skills"],
        resume_text=parsed["cleaned_text"],
        predicted_category=ml_result["predicted_category"],
        top_n=5,
    )

    elapsed_ms = round((time.time() - start_time) * 1000, 2)

    return ResumeAnalysisResponse(
        name=parsed["name"],
        email=parsed["email"],
        phone=parsed["phone"],
        skills=parsed["skills"],
        experience_years=parsed["experience_years"],
        predicted_category=ml_result["predicted_category"],
        category_confidence=ml_result["top_predictions"][0]["confidence"],
        neural_predicted_category=nn_result["predicted_category"],
        neural_confidence=nn_result["top_predictions"][0]["confidence"],
        top_predictions=ml_result["top_predictions"],
        recommendations=recommendations,
        processing_time_ms=elapsed_ms,
    )