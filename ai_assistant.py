"""
ai_assistant.py - local LLM (Ollama + llama3.2:3b) with RAG and safe fallbacks.

Rules for the LLM (written into every prompt):
  * use only the facts given, never invent experience, degrees or certificates
  * answers are suggestions, never hiring decisions
If Ollama is not running, or the model is not installed, the code falls back to the
retrieved knowledge (for questions) or to a template (for summaries).
"""
import requests

import config


class LLMUnavailable(Exception):
    """Ollama cannot be reached or did not answer."""


class ModelNotFound(LLMUnavailable):
    """Ollama is running but the model has not been downloaded."""


SYSTEM_RULES = (
    "You are a careful resume and career guidance assistant for students. "
    "Use ONLY the information provided. Never invent work experience, degrees, certificates, employers or skills. "
    "If the information is not enough, say so. Give suggestions only; never promise a job or make hiring decisions. "
    "Write in simple, professional English."
)
NO_CONTEXT_MESSAGE = ("I could not find relevant guidance in my knowledge base for that question. "
                      "Try asking about resume writing, professional summaries, project descriptions, "
                      "ATS readability, skills for a job role, or interview preparation.")


# ---------------------------------------------------------------- Ollama calls
def ollama_status():
    """Is Ollama running and is the configured model installed?"""
    try:
        r = requests.get(f"{config.OLLAMA_URL}/api/tags", timeout=3)
        r.raise_for_status()
        names = [m.get("name", "") for m in r.json().get("models", [])]
        model = config.OLLAMA_MODEL
        installed = model in names or (":" not in model and any(n.startswith(model + ":") for n in names))
        return {"available": True, "model": config.OLLAMA_MODEL, "model_installed": installed, "models": names}
    except Exception:
        return {"available": False, "model": config.OLLAMA_MODEL, "model_installed": False, "models": []}


def generate(prompt):
    """Send one prompt to Ollama and return the text. Raises LLMUnavailable / ModelNotFound."""
    try:
        r = requests.post(
            f"{config.OLLAMA_URL}/api/generate",
            json={"model": config.OLLAMA_MODEL, "system": SYSTEM_RULES, "prompt": prompt, "stream": False,
                  "options": {"temperature": 0.3, "num_predict": 450}},
            timeout=config.OLLAMA_TIMEOUT)
    except requests.RequestException as exc:
        raise LLMUnavailable(f"Cannot reach Ollama at {config.OLLAMA_URL}: {exc}") from exc
    if r.status_code == 404:
        raise ModelNotFound(f"Model '{config.OLLAMA_MODEL}' is not installed. Run: ollama pull {config.OLLAMA_MODEL}")
    if r.status_code != 200:
        raise LLMUnavailable(f"Ollama returned HTTP {r.status_code}")
    text = (r.json().get("response") or "").strip()
    if not text:
        raise LLMUnavailable("Ollama returned an empty answer.")
    return text


# ---------------------------------------------------------------- RAG question answering
def build_prompt(question, contexts, info=None):
    ctx = "\n\n".join(f"[{i}] ({c['source_name']}) Q: {c['question']}\nA: {c['answer']}" for i, c in enumerate(contexts, 1))
    profile = ""
    if info:
        profile = ("\nCandidate facts (from their resume): technical skills = "
                   f"{', '.join(info.get('technical_skills', [])) or 'none found'}; "
                   f"soft skills = {', '.join(info.get('soft_skills', [])) or 'none found'}.\n")
    return (f"Answer the student's question using the knowledge below. Mention which [number] you used.\n\n"
            f"KNOWLEDGE:\n{ctx}\n{profile}\nQUESTION: {question}\n\nANSWER:")


def _source_view(contexts):
    return [{"id": c["id"], "topic": c["topic"], "source_name": c["source_name"],
             "source_url": c["source_url"], "score": c["score"]} for c in contexts]


def answer_question(question, kb, info=None):
    """Return {'answer','mode','sources','note'}. mode: llm | retrieval-fallback | no-context."""
    contexts = kb.retrieve(question)
    if not contexts:
        return {"answer": NO_CONTEXT_MESSAGE, "mode": "no-context", "sources": [], "note": "No relevant knowledge records."}
    try:
        text = generate(build_prompt(question, contexts, info))
        return {"answer": text, "mode": "llm", "sources": _source_view(contexts),
                "note": "AI-generated answer based on the retrieved sources."}
    except LLMUnavailable as exc:
        best = contexts[0]
        fallback = f"{best['answer']}"
        if len(contexts) > 1:
            fallback += "\n\nRelated tip: " + contexts[1]["answer"]
        return {"answer": fallback, "mode": "retrieval-fallback", "sources": _source_view(contexts),
                "note": f"The local LLM is not available ({exc}). Showing the best matching guidance instead."}


# ---------------------------------------------------------------- summary generation
def _template_summary(info):
    tech = info.get("technical_skills", [])
    edu = info.get("education", [])
    parts = []
    if edu:
        parts.append(f"Student with background in {edu[0]}")
    else:
        parts.append("Motivated candidate")
    if tech:
        parts.append(f"with skills in {', '.join(tech[:6])}")
    if info.get("projects"):
        parts.append(f"and hands-on project work such as {info['projects'][0][:80]}")
    sentence = " ".join(parts).rstrip(".") + "."
    soft = info.get("soft_skills", [])
    if soft:
        sentence += f" Demonstrates {', '.join(soft[:3])}."
    return sentence + " Looking for opportunities to apply and grow these skills."


def generate_summary(info):
    """Professional summary from the candidate's REAL information only."""
    facts = (f"Education: {'; '.join(info.get('education', [])[:2]) or 'not provided'}\n"
             f"Technical skills: {', '.join(info.get('technical_skills', [])) or 'not provided'}\n"
             f"Soft skills: {', '.join(info.get('soft_skills', [])) or 'not provided'}\n"
             f"Projects: {'; '.join(info.get('projects', [])[:3]) or 'not provided'}\n"
             f"Experience: {'; '.join((info.get('experience', []) + info.get('internships', []))[:3]) or 'not provided'}")
    prompt = ("Write a professional resume summary of 2 to 3 sentences using ONLY these facts. "
              "Do not add any skill, employer, degree or number that is not listed.\n\n" + facts + "\n\nSUMMARY:")
    try:
        return {"summary": generate(prompt).strip('"'), "mode": "llm", "ai_generated": True}
    except LLMUnavailable as exc:
        return {"summary": _template_summary(info), "mode": "template-fallback", "ai_generated": False,
                "note": f"LLM not available ({exc}). A template summary was created from your extracted information."}


# ---------------------------------------------------------------- bullet / wording suggestions
def suggest_improvements(info):
    """Wording suggestions for projects and experience. Clearly marked as AI-generated when the LLM is used."""
    entries = (info.get("projects", []) + info.get("experience", []) + info.get("internships", []))[:4]
    if not entries:
        return {"mode": "none", "items": [], "note": "No project or experience entries were found to improve."}
    try:
        out = []
        for e in entries:
            prompt = ("Rewrite this resume line in a clearer, professional way. Keep the same meaning. "
                      "Start with an action verb. Do NOT add any new tool, number, result or claim.\n\nLINE: " + e + "\n\nREWRITE:")
            out.append({"original": e, "suggestion": generate(prompt)})
        return {"mode": "llm", "ai_generated": True, "items": out}
    except LLMUnavailable as exc:
        tips = [{"original": e, "suggestion": "Start with an action verb (Built, Developed, Designed), name the tools used, "
                 "and add a result or number only if it is true."} for e in entries]
        return {"mode": "rule-based-fallback", "ai_generated": False, "items": tips,
                "note": f"LLM not available ({exc}). Showing general wording tips."}
