# 🔍 Intelligent Resume Analyzer

> An AI-powered resume analysis and job recommendation system built with Python, scikit-learn, TensorFlow, FastAPI, and Streamlit.

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-0.111-green?logo=fastapi)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16-orange?logo=tensorflow)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35-red?logo=streamlit)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4-blue?logo=scikit-learn)

---

## 📌 Overview

The **Intelligent Resume Analyzer** is a full-stack AI application that:

- Parses resumes in **PDF**, **DOCX**, and **TXT** formats
- Extracts key information: name, email, phone, skills, and years of experience
- Predicts the most suitable **job category** using two independent ML models
- Recommends the **top 5 matching jobs** based on skill overlap and text similarity
- Presents everything in a clean, interactive **web dashboard** with charts

---

## ✨ Features

| Feature | Description |
|---|---|
| 📄 Resume Parsing | Extracts name, email, phone, and skills automatically |
| 🤖 ML Classification | Predicts job category using Gradient Boosting (scikit-learn) |
| 🧠 Neural Network | Second opinion from a TensorFlow/Keras deep learning model |
| 💼 Job Matching | Ranks jobs by skill overlap + TF-IDF cosine similarity |
| 📊 Visualizations | Interactive Plotly charts for predictions and match scores |
| 🚀 REST API | FastAPI backend with auto-generated Swagger docs |
| 🖥️ Web UI | Streamlit frontend with dark theme |

---

## 🛠️ Tech Stack

### Backend
- **FastAPI** — REST API framework
- **uvicorn** — ASGI server
- **pydantic** — Data validation and schemas

### Machine Learning
- **scikit-learn** — Gradient Boosting classifier, TF-IDF vectorizer
- **TensorFlow / Keras** — Deep learning neural network
- **pandas / numpy** — Data processing
- **scipy / joblib** — Model serialization

### NLP & Parsing
- **spaCy** (`en_core_web_sm`) — Named entity recognition
- **NLTK** — Stopword removal, lemmatization
- **PyMuPDF** — PDF text extraction
- **python-docx** — DOCX text extraction

### Frontend
- **Streamlit** — Web UI
- **Plotly** — Interactive charts

---

## 📁 Project Structure

```
resume-analyzer/
├── app/
│   ├── main.py                  # FastAPI app entry point
│   ├── models/
│   │   └── schemas.py           # Pydantic response models
│   ├── routers/
│   │   └── resume.py            # API route handlers
│   ├── services/
│   │   ├── classifier.py        # ML classifier (Gradient Boosting)
│   │   ├── features.py          # TF-IDF + skill feature extraction
│   │   ├── neural.py            # TensorFlow neural network
│   │   ├── parser.py            # Resume file parser
│   │   └── recommender.py      # Job recommendation engine
│   └── utils/
│       └── preprocessing.py     # Text cleaning and skill extraction
├── ml/
│   └── train_classifier.py      # Model training script
├── ui/
│   └── streamlit_app.py         # Streamlit web interface
├── data/
│   └── jobs.csv                 # Seed job listings dataset
├── saved_models/                # Trained model files (auto-generated)
├── .gitignore
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup & Installation

### Prerequisites
- Python 3.10 or higher
- Git
- pip

### 1. Clone the repository

```bash
git clone https://github.com/arnavtiwariwork/resume-analyzer.git
cd resume-analyzer
```

### 2. Create and activate virtual environment

**Windows (PowerShell):**
```powershell
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download spaCy language model

```bash
python -m spacy download en_core_web_sm
```

### 5. Train the ML models

```bash
python ml/train_classifier.py
```

This will:
- Generate synthetic training data across 10 job categories
- Train a TF-IDF vectorizer and skill binarizer
- Train a Gradient Boosting classifier
- Train a TensorFlow neural network
- Save all models to `saved_models/`

---

## 🚀 Running the Application

You need **two terminals** running simultaneously.

### Terminal 1 — Start the FastAPI backend

```bash
uvicorn app.main:app --reload --port 8000
```

API will be available at: `http://localhost:8000`  
Interactive API docs: `http://localhost:8000/docs`

### Terminal 2 — Start the Streamlit frontend

```bash
streamlit run ui/streamlit_app.py
```

Web UI will be available at: `http://localhost:8501`

---

## 📖 How to Use

1. Open your browser and go to `http://localhost:8501`
2. Upload your resume (PDF or DOCX format, max 10MB)
3. Click **Analyze Resume**
4. View your results:
   - Extracted profile information
   - ML and Neural Network job category predictions
   - Top 5 job recommendations with match scores
   - Skills you have vs. skills to learn

---

## 🧠 How the ML Works

### Feature Engineering
- **TF-IDF Vectorizer** (3000 features, bigrams) on cleaned resume text
- **Multi-Label Binarizer** on extracted skill keywords
- Both are concatenated into a single feature vector

### Model 1 — Gradient Boosting Classifier
- 100 estimators, learning rate 0.1
- Trained on 800 synthetic resume samples (80 per category)
- Outputs category probabilities for top-3 predictions

### Model 2 — Neural Network (TensorFlow/Keras)
- Architecture: Input → Dense(512) → BN → Dropout → Dense(256) → BN → Dropout → Dense(128) → Softmax
- Early stopping with best weight restoration
- Provides an independent second opinion on category

### Job Recommendation Engine
- **Jaccard similarity** (50% weight) — skill overlap between resume and job
- **TF-IDF cosine similarity** (40% weight) — semantic text match
- **Category bonus** (10%) — if predicted category matches job category

---

## 🗂️ Job Categories Supported

| Category | Example Roles |
|---|---|
| Software Engineering | Python Developer, Backend Developer |
| Data Science | Data Scientist, ML Engineer, NLP Engineer |
| Web Development | Frontend Developer, Full Stack Developer |
| DevOps | DevOps Engineer, Site Reliability Engineer |
| Data Analytics | Data Analyst, BI Developer |
| Cloud Computing | Cloud Architect, Cloud Engineer |
| Mobile Development | iOS Developer, Android Developer |
| Quality Assurance | QA Engineer, Automation Tester |
| Security | Cybersecurity Analyst |
| Research | AI Research Scientist |

---

## 🔌 API Reference

### `POST /resume/analyze`
Upload and analyze a resume file.

**Request:** `multipart/form-data` with `file` field (PDF/DOCX/TXT)

**Response:**
```json
{
  "name": "John Doe",
  "email": "john@example.com",
  "phone": "+91 9876543210",
  "skills": ["python", "machine learning", "tensorflow"],
  "experience_years": 3,
  "predicted_category": "Data Science",
  "category_confidence": 0.92,
  "neural_predicted_category": "Data Science",
  "neural_confidence": 0.88,
  "top_predictions": [...],
  "recommendations": [...],
  "processing_time_ms": 342.5
}
```

### `GET /resume/health`
Check API and model status.

### `GET /docs`
Interactive Swagger UI for the full API.

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

---

## 👤 Author

**Arnav Tiwari**  
GitHub: [@arnavtiwariwork](https://github.com/arnavtiwariwork)

---

*Built with ❤️ using Python, scikit-learn, TensorFlow, FastAPI, and Streamlit*
