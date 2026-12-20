"""
resume_analyzer.py - skill extraction, quality score, role recommendation.

The score is a GUIDANCE metric made for this project. It is NOT an official ATS score
and it does not predict whether a recruiter will select the candidate.
"""
import re

import config
import resume_parser as rp

SCORE_DISCLAIMER = ("This score is an application-generated guidance metric. It is not an official "
                    "ATS score and does not guarantee shortlisting or selection.")

# canonical skill -> accepted spellings (all lower case)
TECH_SKILLS = {
    "python": ["python"], "java": ["java"], "javascript": ["javascript", "js"], "typescript": ["typescript"],
    "c++": ["c++"], "c#": ["c#"], "c programming": ["c programming"], "php": ["php"], "kotlin": ["kotlin"],
    "sql": ["sql", "mysql", "postgresql", "sql server"], "sqlite": ["sqlite"], "mongodb": ["mongodb"],
    "html": ["html", "html5"], "css": ["css", "css3"], "bootstrap": ["bootstrap"],
    "react": ["react", "reactjs", "react.js"], "angular": ["angular"], "node.js": ["node.js", "nodejs"],
    "flask": ["flask"], "django": ["django"], "fastapi": ["fastapi"], "spring boot": ["spring boot", "springboot"],
    "rest api": ["rest api", "rest apis", "restful api", "restful apis"],
    "git": ["git", "github"], "docker": ["docker"], "kubernetes": ["kubernetes"], "linux": ["linux"],
    "aws": ["aws", "amazon web services"], "azure": ["azure"], "gcp": ["gcp", "google cloud"],
    "pandas": ["pandas"], "numpy": ["numpy"], "scikit-learn": ["scikit-learn", "sklearn"],
    "tensorflow": ["tensorflow"], "pytorch": ["pytorch"], "keras": ["keras"], "opencv": ["opencv"],
    "machine learning": ["machine learning", "ml"], "deep learning": ["deep learning"],
    "nlp": ["nlp", "natural language processing"], "computer vision": ["computer vision"],
    "generative ai": ["generative ai", "genai"], "llm": ["llm", "llms", "large language model", "large language models"],
    "langchain": ["langchain"], "power bi": ["power bi", "powerbi"], "tableau": ["tableau"],
    "excel": ["excel", "ms excel", "microsoft excel"], "data analysis": ["data analysis", "data analytics"],
    "data visualization": ["data visualization", "data visualisation"], "statistics": ["statistics", "statistical analysis"],
    "etl": ["etl"], "spark": ["spark", "pyspark"], "hadoop": ["hadoop"], "matlab": ["matlab"],
    "android": ["android"], "flutter": ["flutter"], "selenium": ["selenium"], "jira": ["jira"],
}
SOFT_SKILLS = {
    "communication": ["communication", "communicating"], "teamwork": ["teamwork", "team player", "collaboration", "collaborative"],
    "leadership": ["leadership", "led a team", "team lead"], "problem solving": ["problem solving", "problem-solving"],
    "critical thinking": ["critical thinking"], "time management": ["time management"],
    "adaptability": ["adaptability", "adaptable"], "creativity": ["creativity", "creative thinking"],
    "presentation": ["presentation skills", "presentations"], "analytical thinking": ["analytical thinking", "analytical skills"],
}
ACTION_VERBS = {"built", "developed", "designed", "created", "implemented", "led", "managed", "analyzed",
                "analysed", "improved", "automated", "deployed", "wrote", "organized", "organised", "trained",
                "tested", "optimized", "optimised", "launched", "delivered", "collaborated", "researched"}


def _find(vocab, text):
    low = re.sub(r"\s+", " ", text.lower())        # join words that a PDF split over two lines
    found = []
    for canon, aliases in vocab.items():
        for a in aliases:
            if re.search(r"(?<![a-z0-9])" + re.escape(a) + r"(?![a-z0-9])", low):
                found.append(canon)
                break
    return found


def extract_technical_skills(text):
    return sorted(_find(TECH_SKILLS, text))


def extract_soft_skills(text):
    return sorted(_find(SOFT_SKILLS, text))


def extract_information(text):
    """Full structured information from resume text. Missing fields stay 'Not found' / empty lists."""
    info = {
        "name": rp.find_name(text), "email": rp.find_email(text), "phone": rp.find_phone(text),
        "technical_skills": extract_technical_skills(text), "soft_skills": extract_soft_skills(text),
    }
    info.update(rp.parse_sections(text))
    return info


# ---------------------------------------------------------------- language checks
def language_checks(text):
    """Simple, explainable wording and privacy suggestions (not a full grammar checker)."""
    tips = []
    if re.search(r"\b(\w{2,})\s+\1\b", text, re.IGNORECASE):
        tips.append("A word is repeated twice in a row. Proofread for typing mistakes.")
    if re.search(r"(?m)^\s*-?\s*(i|my)\b|\b(i am|i have|i was|i worked|i built)\b", text, re.IGNORECASE):
        tips.append("Avoid first person (I, my). Start bullet points with action verbs such as 'Built' or 'Developed'.")
    if re.search(r"\b(date of birth|dob|marital status|religion|nationality)\b", text, re.IGNORECASE):
        tips.append("Consider removing personal details such as date of birth, marital status or religion.")
    for line in text.split("\n"):
        if len(line.split()) > 40:
            tips.append("Some lines are very long. Break them into short bullet points.")
            break
    return tips


# ---------------------------------------------------------------- scoring
def _ratio_note(points, maximum, good, bad):
    return good if points >= 0.8 * maximum else bad


def score_resume(info, text, weights=None):
    """Return {'total', 'breakdown', 'strengths', 'improvements', 'disclaimer'}. Weights are configurable."""
    w = dict(config.SCORE_WEIGHTS if weights is None else weights)
    words = len(text.split())
    bullets = sum(1 for l in text.split("\n") if l.startswith("- "))
    tech, soft = info.get("technical_skills", []), info.get("soft_skills", [])
    n = lambda key: len(info.get(key) or [])
    have = lambda v: v not in (None, "", rp.NOT_FOUND)

    pts = {}
    pts["contact"] = (4 if have(info.get("email")) else 0) + (3 if have(info.get("phone")) else 0) + (3 if have(info.get("name")) else 0)
    s_words = len(info["summary"].split()) if have(info.get("summary")) else 0
    pts["summary"] = (6 if s_words else 0) + (4 if 20 <= s_words <= 80 else 0)
    pts["skills"] = round(14 * min(len(tech), 10) / 10 + 6 * min(len(soft), 3) / 3)
    pts["education"] = 15 if n("education") else 0
    jobs = n("experience") + n("internships")
    pts["experience"] = 15 if jobs >= 2 else 10 if jobs == 1 else 0
    pts["projects"] = 15 if n("projects") >= 2 else 9 if n("projects") == 1 else 0
    pts["certifications"] = 5 if n("certifications") else 0
    pts["readability"] = ((4 if 150 <= words <= 700 else 2 if 80 <= words < 150 or 700 < words <= 1000 else 0)
                          + (3 if bullets >= 3 else 0) + (3 if len(info.get("sections_found", [])) >= 4 else 0))

    notes = {
        "contact": ("Name, e-mail and phone are present.", "Add a clear name, e-mail address and phone number at the top."),
        "summary": ("A professional summary of a good length is present.", "Add a 2-3 line professional summary (about 20-80 words)."),
        "skills": ("Good coverage of technical and soft skills.", "List more relevant technical skills and a few soft skills (only ones you truly have)."),
        "education": ("Education details found.", "Add an Education section with degree, institution and year."),
        "experience": ("Experience or internships found.", "Add internships, part-time work or volunteering if you have any."),
        "projects": ("Projects section looks good.", "Add 2 or more projects with the tools used and your contribution."),
        "certifications": ("Certifications found.", "Add relevant courses or certifications you have completed."),
        "readability": ("Length, bullets and sections look readable.", "Use clear section headings, bullet points and about one page of content."),
    }
    breakdown, strengths, improvements = [], [], []
    for key, maximum in w.items():
        got = min(pts.get(key, 0), maximum) if maximum == config.SCORE_WEIGHTS.get(key) else round(pts.get(key, 0) * maximum / max(config.SCORE_WEIGHTS.get(key, 1), 1))
        good, bad = notes[key]
        breakdown.append({"criterion": key, "points": got, "max": maximum, "note": _ratio_note(got, maximum, good, bad)})
        (strengths if got >= 0.8 * maximum else improvements if got < 0.6 * maximum else []).append(good if got >= 0.8 * maximum else bad)
    improvements += language_checks(text)
    total = round(100 * sum(b["points"] for b in breakdown) / max(sum(w.values()), 1))
    return {"total": total, "breakdown": breakdown, "strengths": strengths,
            "improvements": improvements, "disclaimer": SCORE_DISCLAIMER}


# ---------------------------------------------------------------- role recommendation
ROLE_PROFILES = {
    "Python Developer": ["python", "flask", "django", "sql", "git", "rest api"],
    "Java Developer": ["java", "spring boot", "sql", "git", "rest api"],
    "Full Stack Developer": ["html", "css", "javascript", "react", "node.js", "sql", "git"],
    "Frontend Developer": ["html", "css", "javascript", "react", "bootstrap", "git"],
    "Backend Developer": ["python", "java", "sql", "rest api", "docker", "git"],
    "Data Analyst": ["sql", "excel", "power bi", "tableau", "data analysis", "statistics", "python"],
    "Data Scientist": ["python", "pandas", "numpy", "scikit-learn", "machine learning", "statistics", "sql"],
    "Machine Learning Engineer": ["python", "machine learning", "deep learning", "tensorflow", "pytorch", "scikit-learn", "docker"],
    "Business Analyst": ["excel", "sql", "power bi", "tableau", "data analysis", "communication"],
    "SQL Developer": ["sql", "etl", "data analysis", "excel"],
}


def recommend_roles(info, top_n=5):
    """Rank roles by the share of the role's typical skills found in the resume (min. 2 skills)."""
    skills = set(info.get("technical_skills", [])) | set(info.get("soft_skills", []))
    out = []
    for role, needed in ROLE_PROFILES.items():
        matched = [s for s in needed if s in skills]
        if len(matched) >= 2:
            out.append({
                "role": role, "match_percent": round(100 * len(matched) / len(needed)),
                "matched_skills": matched, "skills_to_consider": [s for s in needed if s not in skills],
                "reason": f"Your resume mentions {', '.join(matched)}, which are commonly used in {role} work.",
            })
    out.sort(key=lambda r: r["match_percent"], reverse=True)
    return out[:top_n]
