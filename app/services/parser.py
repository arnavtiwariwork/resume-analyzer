import io
import re
import fitz  # PyMuPDF
import docx
import spacy
from app.utils.preprocessing import clean_text, extract_skills

try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    raise RuntimeError("spaCy model not found. Run: python -m spacy download en_core_web_sm")


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extract plain text from PDF bytes."""
    text = ""
    with fitz.open(stream=file_bytes, filetype="pdf") as doc:
        for page in doc:
            text += page.get_text()
    return text


def extract_text_from_docx(file_bytes: bytes) -> str:
    """Extract plain text from DOCX bytes."""
    doc = docx.Document(io.BytesIO(file_bytes))
    return "\n".join([para.text for para in doc.paragraphs])


def extract_email(text: str) -> str:
    match = re.search(r'[\w.+-]+@[\w-]+\.[a-zA-Z]{2,}', text)
    return match.group(0) if match else ""


def extract_phone(text: str) -> str:
    match = re.search(r'\+?\d[\d\s\-().]{7,}\d', text)
    return match.group(0).strip() if match else ""


def extract_name(text: str) -> str:
    """Use spaCy NER to extract candidate name from top of resume."""
    snippet = text[:500]
    doc = nlp(snippet)
    for ent in doc.ents:
        if ent.label_ == "PERSON":
            return ent.text
    first_line = text.strip().split('\n')[0].strip()
    if 2 <= len(first_line.split()) <= 5:
        return first_line
    return "Unknown"


def extract_experience_years(text: str) -> int:
    """Estimate years of experience from resume text."""
    patterns = [
        r'(\d+)\+?\s*years?\s+of\s+experience',
        r'experience\s+of\s+(\d+)\+?\s*years?',
        r'(\d+)\+?\s*years?\s+experience',
    ]
    for pat in patterns:
        match = re.search(pat, text.lower())
        if match:
            return int(match.group(1))
    year_pattern = re.findall(r'\b(20\d{2}|19\d{2})\b', text)
    if len(year_pattern) >= 2:
        years = sorted([int(y) for y in year_pattern])
        span = years[-1] - years[0]
        return min(span, 20)
    return 0


def parse_resume(file_bytes: bytes, filename: str) -> dict:
    """
    Main parsing function. Accepts file bytes and filename.
    Returns structured resume data.
    """
    filename_lower = filename.lower()
    if filename_lower.endswith(".pdf"):
        raw_text = extract_text_from_pdf(file_bytes)
    elif filename_lower.endswith(".docx"):
        raw_text = extract_text_from_docx(file_bytes)
    else:
        raw_text = file_bytes.decode("utf-8", errors="ignore")

    skills = extract_skills(raw_text)
    cleaned = clean_text(raw_text)

    return {
        "raw_text": raw_text,
        "cleaned_text": cleaned,
        "name": extract_name(raw_text),
        "email": extract_email(raw_text),
        "phone": extract_phone(raw_text),
        "skills": skills,
        "experience_years": extract_experience_years(raw_text),
    }