from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.routers import resume

app = FastAPI(
    title="Intelligent Resume Analyzer",
    description="AI-powered resume analysis and job recommendation system",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(resume.router)


@app.get("/")
def root():
    return {
        "message": "Welcome to the Resume Analyzer API",
        "docs": "/docs",
        "health": "/resume/health",
    }