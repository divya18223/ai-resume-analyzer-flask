"""
resume_parser.py - read PDF / DOCX files and split the text into sections.

Everything here is plain Python (regular expressions). Nothing is invented:
if a field is not in the resume it is reported as "Not found".
"""
import re
import zipfile

import config

NOT_FOUND = "Not found"


class ResumeParseError(Exception):
    """Base class: the file could not be read."""


class ScannedPdfError(ResumeParseError):
    """The PDF has (almost) no text layer, so it is probably a scanned image."""


# ---------------------------------------------------------------- file reading
def validate_file_signature(path, ext):
    """Check the first bytes of the file so a renamed .exe cannot pass as .pdf/.docx."""
    with open(path, "rb") as f:
        head = f.read(8)
    if ext == "pdf" and not head.startswith(b"%PDF"):
        raise ResumeParseError("This file is not a valid PDF.")
    if ext == "docx" and not head.startswith(b"PK"):
        raise ResumeParseError("This file is not a valid DOCX document.")


def extract_text_from_pdf(path):
    import pdfplumber
    pages = []
    try:
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages:
                pages.append(page.extract_text() or "")
    except Exception as exc:
        raise ResumeParseError(f"Could not read the PDF: {exc}") from exc
    return "\n".join(pages)


def extract_text_from_docx(path):
    try:
        import docx
        document = docx.Document(path)
    except (zipfile.BadZipFile, KeyError, ValueError, Exception) as exc:
        raise ResumeParseError(f"Could not read the DOCX file: {exc}") from exc
    lines = [p.text for p in document.paragraphs]
    for table in document.tables:                      # resumes often use tables
        for row in table.rows:
            for cell in row.cells:
                lines.extend(cell.text.splitlines())
    return "\n".join(lines)


def extract_text(path, ext):
    """Return cleaned text for a .pdf or .docx file. Raises ResumeParseError on problems."""
    ext = ext.lower().lstrip(".")
    if ext not in config.ALLOWED_EXTENSIONS:
        raise ResumeParseError("Only PDF and DOCX files are supported.")
    validate_file_signature(path, ext)
    raw = extract_text_from_pdf(path) if ext == "pdf" else extract_text_from_docx(path)
    text = clean_text(raw)
    if len(text.strip()) < config.MIN_TEXT_CHARS:
        if ext == "pdf":
            raise ScannedPdfError(
                "Very little text was found. This PDF may be a scanned image. "
                "Please upload a text-based PDF or a DOCX file (OCR is not supported).")
        raise ResumeParseError("The document contains almost no text.")
    return text


# ---------------------------------------------------------------- text cleaning
BULLET_RE = re.compile(r"^\s*[\u2022\u25AA\u25CF\u25E6\u00B7\u2023\u2043*\-\u2013\u2014]+\s*")


def clean_text(raw):
    """Normalise whitespace, keep line breaks (needed to find sections), unify bullets to '- '."""
    out = []
    for line in (raw or "").replace("\r", "\n").replace("\t", " ").split("\n"):
        line = line.replace("\u00a0", " ")
        had_bullet = bool(BULLET_RE.match(line))
        line = BULLET_RE.sub("", line)
        line = re.sub(r"[ ]{2,}", " ", line).strip()
        if line:
            out.append(("- " + line) if had_bullet else line)
        elif out and out[-1] != "":
            out.append("")                      # keep a single blank line between blocks
    return "\n".join(out).strip()


# ---------------------------------------------------------------- sections
SECTION_HEADINGS = {
    "summary": ["summary", "professional summary", "objective", "career objective", "profile", "about me"],
    "skills": ["skills", "technical skills", "key skills", "core competencies", "skill set", "soft skills"],
    "education": ["education", "academic qualifications", "academics", "educational qualifications", "qualifications"],
    "experience": ["experience", "work experience", "professional experience", "employment history", "employment"],
    "internships": ["internship", "internships", "internship experience"],
    "projects": ["projects", "academic projects", "personal projects", "project experience", "key projects"],
    "certifications": ["certifications", "certificates", "licenses", "courses", "training"],
    "achievements": ["achievements", "awards", "honors", "honours", "accomplishments"],
    "languages": ["languages", "language skills"],
}
_HEADING_LOOKUP = {h: k for k, hs in SECTION_HEADINGS.items() for h in hs}


def split_sections(text):
    """Return {section_name: [lines]} using heading lines such as 'EDUCATION' or 'Projects:'."""
    sections, current = {}, None
    for line in text.split("\n"):
        key = re.sub(r"[^a-z ]", "", line.lower()).strip()
        if line and len(line) <= 40 and not line.startswith("- ") and key in _HEADING_LOOKUP:
            current = _HEADING_LOOKUP[key]
            sections.setdefault(current, [])
            continue
        if current is not None and line:
            sections[current].append(line)
    return sections


def group_entries(lines):
    """Group lines into entries: a normal line starts an entry, '- ' lines are its details."""
    entries = []
    for line in lines:
        if line.startswith("- "):
            detail = line[2:].strip()
            if entries and not entries[-1]["bullets_only"]:
                entries[-1]["text"] += "; " + detail
            else:
                entries.append({"text": detail, "bullets_only": True})
        elif entries and line[:1].islower():
            entries[-1]["text"] += " " + line          # wrapped line: continues the previous entry
        else:
            entries.append({"text": line, "bullets_only": False})
    return [e["text"] for e in entries]


# ---------------------------------------------------------------- contact details
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
PHONE_RE = re.compile(r"(?<!\d)(\+?\d[\d\s\-().]{8,17}\d)(?!\d)")
DEGREE_RE = re.compile(
    r"\b(bachelor|master|b\.?\s?tech|m\.?\s?tech|b\.?\s?sc|m\.?\s?sc|bca|mca|mba|b\.?\s?com|m\.?\s?com|"
    r"ph\.?\s?d|diploma|b\.e\.|m\.e\.|intermediate|higher secondary|hsc|ssc|class (?:x|xii|10|12))\b",
    re.IGNORECASE)
_NAME_STOP = ("resume", "curriculum", "vitae", "cv", "page", "contact", "email", "phone", "address")


def find_email(text):
    m = EMAIL_RE.search(text)
    return m.group(0) if m else NOT_FOUND


def find_phone(text):
    for m in PHONE_RE.finditer(text):
        digits = re.sub(r"\D", "", m.group(1))
        if 10 <= len(digits) <= 13:
            return m.group(1).strip()
    return NOT_FOUND


def find_name(text):
    """Guess the name: one of the first lines, 2-4 alphabetic words, not a heading or contact line."""
    for line in [l for l in text.split("\n") if l.strip()][:6]:
        if "@" in line or re.search(r"\d", line) or line.startswith("- "):
            continue
        low = line.lower()
        if any(w in low for w in _NAME_STOP) or low.strip(": ") in _HEADING_LOOKUP:
            continue
        words = line.replace(",", " ").split()
        if 2 <= len(words) <= 4 and all(re.fullmatch(r"[A-Za-z.'-]+", w) for w in words):
            return line.strip().title() if line.isupper() else line.strip()
    return NOT_FOUND


def find_education(text, sections):
    entries = group_entries(sections.get("education", []))
    if entries:
        return entries
    return [l.lstrip("- ").strip() for l in text.split("\n") if DEGREE_RE.search(l)][:5]


def parse_sections(text):
    """Return the section-based fields of a resume (lists of strings / a summary string)."""
    sec = split_sections(text)
    summary = " ".join(sec.get("summary", [])).strip() or NOT_FOUND
    langs = []
    for line in sec.get("languages", []):
        langs += [p.strip(" -") for p in re.split(r"[,;/|]", line) if p.strip(" -")]
    return {
        "summary": summary,
        "education": find_education(text, sec),
        "experience": group_entries(sec.get("experience", [])),
        "internships": group_entries(sec.get("internships", [])),
        "projects": group_entries(sec.get("projects", [])),
        "certifications": group_entries(sec.get("certifications", [])),
        "achievements": group_entries(sec.get("achievements", [])),
        "languages": langs,
        "sections_found": sorted(k for k, v in sec.items() if v),
    }
