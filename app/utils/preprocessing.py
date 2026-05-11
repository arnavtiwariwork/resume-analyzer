import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download required NLTK data
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)

lemmatizer = WordNetLemmatizer()

try:
    STOPWORDS = set(stopwords.words('english'))
except:
    STOPWORDS = set()

def clean_text(text: str) -> str:
    """Clean and normalize raw text."""
    if not text or not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)
    text = re.sub(r'\S+@\S+', ' ', text)
    text = re.sub(r'\+?\d[\d\s\-().]{7,}\d', ' ', text)
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\d+', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def remove_stopwords(text: str) -> str:
    """Remove English stopwords from text."""
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 2]
    return ' '.join(tokens)

def lemmatize_text(text: str) -> str:
    """Lemmatize each token in text."""
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(t) for t in tokens]
    return ' '.join(tokens)

def preprocess(text: str) -> str:
    """Full preprocessing pipeline: clean → remove stopwords → lemmatize."""
    text = clean_text(text)
    text = remove_stopwords(text)
    text = lemmatize_text(text)
    return text

SKILL_KEYWORDS = [
    "python", "java", "javascript", "typescript", "c++", "c#", "ruby", "go",
    "rust", "swift", "kotlin", "scala", "r", "matlab", "sql", "nosql",
    "react", "angular", "vue", "node.js", "django", "flask", "fastapi",
    "spring", "spring boot", "asp.net", "express",
    "tensorflow", "pytorch", "keras", "scikit-learn", "pandas", "numpy",
    "machine learning", "deep learning", "nlp", "computer vision",
    "docker", "kubernetes", "aws", "azure", "gcp", "terraform", "ci/cd",
    "linux", "git", "rest api", "graphql", "microservices",
    "postgresql", "mysql", "mongodb", "redis", "elasticsearch",
    "agile", "scrum", "jira", "figma", "selenium", "pytest",
    "excel", "tableau", "power bi", "statistics", "data analysis",
    "spark", "hadoop", "kafka", "airflow", "mlops",
    "solidity", "ethereum", "blockchain", "web3",
    "html", "css", "sass", "webpack", "firebase",
]

def extract_skills(text: str) -> list:
    """Extract known skill keywords from text."""
    text_lower = text.lower()
    found = []
    for skill in SKILL_KEYWORDS:
        pattern = r'\b' + re.escape(skill) + r'\b'
        if re.search(pattern, text_lower):
            found.append(skill)
    return found