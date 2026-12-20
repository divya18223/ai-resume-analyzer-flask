"""
job_matcher.py - compare a resume with a job description (TF-IDF + cosine similarity + skill gap).

The similarity percentage measures how much the TEXTS overlap. It is not a prediction of hiring success.
A skill that is "missing" is only "not mentioned" - the candidate may still have it.
"""
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import resume_analyzer as ra
import resume_parser as rp

MATCH_DISCLAIMER = ("The similarity score is a textual relevance measure (how many important words overlap). "
                    "It is not a prediction of hiring success. 'Missing' skills are only skills not mentioned "
                    "in the resume text; you may still have them.")
PREFERRED_CUES = ("preferred", "plus", "nice to have", "good to have", "bonus", "optional", "advantage", "desirable")


def cosine_similarity_percent(text_a, text_b):
    """TF-IDF vectors for both texts, then cosine similarity (0-100). Empty text gives 0."""
    if not text_a.strip() or not text_b.strip():
        return 0.0
    try:
        vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        matrix = vec.fit_transform([text_a, text_b])
    except ValueError:          # e.g. only stop words
        return 0.0
    return round(float(cosine_similarity(matrix[0], matrix[1])[0][0]) * 100, 1)


def extract_job_requirements(jd):
    """Split JD skills into required / preferred and find education + experience statements."""
    required, preferred = set(), set()
    for sentence in re.split(r"(?<=[.!?\n])\s+|\n", jd):
        skills = set(ra.extract_technical_skills(sentence)) | set(ra.extract_soft_skills(sentence))
        (preferred if any(c in sentence.lower() for c in PREFERRED_CUES) else required).update(skills)
    preferred -= required
    education = [l.strip() for l in re.split(r"[.\n]", jd) if rp.DEGREE_RE.search(l) or "degree" in l.lower()]
    experience = [m.group(0) for m in re.finditer(r"\d+\s*\+?\s*(?:-\s*\d+\s*)?years?[^.,;\n]{0,40}", jd, re.IGNORECASE)]
    if re.search(r"\b(fresher|entry[- ]level|intern(ship)?)\b", jd, re.IGNORECASE):
        experience.append("Fresher / entry-level / internship role")
    return {"required": sorted(required), "preferred": sorted(preferred),
            "education": education[:3], "experience": experience[:3]}


def _recommendations(req_missing, pref_missing, projects_ok, similarity):
    recs = []
    if req_missing:
        recs.append("If you genuinely have these required skills, mention them (with where you used them): "
                    + ", ".join(req_missing) + ".")
        recs.append("For skills you do not have yet, build a small project and add it to the Projects section: "
                    + ", ".join(req_missing[:3]) + ".")
    if pref_missing:
        recs.append("Preferred skills that would strengthen the resume: " + ", ".join(pref_missing) + ".")
    if not projects_ok:
        recs.append("Describe at least one project that uses the technologies named in the job description.")
    if similarity < 30:
        recs.append("Re-use the job description's own wording where it is truthful (for example tool and role names).")
    return recs or ["The resume already mentions the main skills of this job. Add measurable results to stand out."]


def match_resume_to_job(info, resume_text, job_title, jd):
    """Return the full job compatibility report as a dict."""
    req = extract_job_requirements(jd)
    have = set(info.get("technical_skills", [])) | set(info.get("soft_skills", []))
    req_match = [s for s in req["required"] if s in have]
    req_miss = [s for s in req["required"] if s not in have]
    pref_match = [s for s in req["preferred"] if s in have]
    pref_miss = [s for s in req["preferred"] if s not in have]
    wanted = set(req["required"]) | set(req["preferred"])
    additional = sorted(have - wanted)
    similarity = cosine_similarity_percent(resume_text, jd)

    relevant_projects = [p for p in info.get("projects", [])
                         if any(re.search(r"(?<![a-z0-9])" + re.escape(s) + r"(?![a-z0-9])", p.lower()) for s in wanted)]
    relevant_quals = [e for e in info.get("education", []) if req["education"] and rp.DEGREE_RE.search(e)]
    learning = [{"skill": s, "suggestion": f"Learn the basics of {s}, build one small project with it, and add it to your resume."}
                for s in (req_miss + pref_miss)[:6]]
    total_req = len(req["required"])
    explanation = (f"{len(req_match)} of {total_req} required skills are mentioned in the resume. "
                   f"The text similarity with the job description is {similarity}%. "
                   "This shows how closely the wording matches, not whether you will be hired.")
    return {
        "job_title": job_title, "similarity_percent": similarity,
        "required_matching": req_match, "required_missing": req_miss,
        "preferred_matching": pref_match, "preferred_missing": pref_miss,
        "matching_skills": req_match + pref_match, "missing_skills": req_miss + pref_miss,
        "additional_skills": additional, "suggested_to_learn": req_miss + pref_miss,
        "relevant_projects": relevant_projects, "relevant_qualifications": relevant_quals,
        "job_requirements": req, "learning_plan": learning,
        "explanation": explanation,
        "recommendations": _recommendations(req_miss, pref_miss, bool(relevant_projects), similarity),
        "disclaimer": MATCH_DISCLAIMER,
    }
