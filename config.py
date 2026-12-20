"""config.py - central settings for the AI Resume Analyzer."""
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ---- Upload rules ----
ALLOWED_EXTENSIONS = {"pdf", "docx"}
MAX_UPLOAD_MB = 5
MAX_CONTENT_LENGTH = MAX_UPLOAD_MB * 1024 * 1024
MIN_TEXT_CHARS = 50          # fewer characters than this => probably a scanned PDF

# ---- Paths ----
DB_PATH = os.environ.get("RESUME_DB_PATH", os.path.join(BASE_DIR, "database", "resume_analyzer.db"))
KNOWLEDGE_JSON = os.path.join(BASE_DIR, "data", "resume_knowledge.json")

# ---- Ollama (local LLM) ----
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2:3b")
OLLAMA_TIMEOUT = 120         # seconds (CPU inference can be slow)

# ---- RAG ----
RAG_TOP_K = 3
RAG_MIN_SCORE = 0.05         # below this, a record is treated as "not relevant"

# ---- Resume score weights (must add up to 100) ----
SCORE_WEIGHTS = {
    "contact": 10,
    "summary": 10,
    "skills": 20,
    "education": 15,
    "experience": 15,
    "projects": 15,
    "certifications": 5,
    "readability": 10,
}

# ---- Privacy ----
# If False, the real file name is NOT saved (file names often contain the person's name).
STORE_RESUME_FILENAME = False
