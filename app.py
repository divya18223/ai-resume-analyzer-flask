"""
app.py - Flask web application (pages + REST API).
Run with:  python app.py     then open http://127.0.0.1:5000
"""
import logging
import os
import tempfile

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename

import ai_assistant
import config
import database
import job_matcher
import resume_analyzer as ra
import resume_parser as rp
from retrieval import KnowledgeBase

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("resume_app")      # never log resume content or personal data


def create_app(test_config=None):
    app = Flask(__name__)
    app.config.update(MAX_CONTENT_LENGTH=config.MAX_CONTENT_LENGTH, DB_PATH=config.DB_PATH)
    if test_config:
        app.config.update(test_config)
    database.init_db(app.config["DB_PATH"])
    kb = KnowledgeBase()
    db = lambda: app.config["DB_PATH"]

    def error(message, code=400):
        return jsonify({"error": message}), code

    # ------------------------------------------------------------ pages
    @app.get("/")
    def home():
        return render_template("index.html", max_mb=config.MAX_UPLOAD_MB)

    @app.get("/analyze")
    def analyze_page():
        return render_template("analyze.html", max_mb=config.MAX_UPLOAD_MB)

    @app.get("/job-match")
    def job_match_page():
        return render_template("job_match.html")

    @app.get("/assistant")
    def assistant_page():
        return render_template("assistant.html")

    # ------------------------------------------------------------ errors
    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_):
        return error(f"File is too large. Maximum size is {config.MAX_UPLOAD_MB} MB.", 413)

    @app.errorhandler(rp.ResumeParseError)
    def parse_failed(exc):
        return error(str(exc), 400)

    # ------------------------------------------------------------ API
    @app.get("/api/health")
    def health():
        return jsonify({
            "status": "ok",
            "knowledge_records": len(kb),
            "ollama_model": config.OLLAMA_MODEL,
            "ollama": ai_assistant.ollama_status(),
            "nlp_module": "ready (regex + TF-IDF with scikit-learn)",
        })

    @app.post("/api/upload-resume")
    def upload_resume():
        file = request.files.get("resume")
        if file is None or not file.filename:
            return error("No file was uploaded.")
        filename = secure_filename(file.filename)          # blocks path traversal like ../../x
        ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
        if ext not in config.ALLOWED_EXTENSIONS:
            return error("Only PDF and DOCX files are allowed.")
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix="." + ext) as tmp:
                file.save(tmp)
                tmp_path = tmp.name
            text = rp.extract_text(tmp_path, ext)
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)                          # the uploaded file is never kept
        log.info("Resume uploaded (%s, %d characters extracted)", ext, len(text))
        return jsonify({"text": text, "filename": filename, "characters": len(text)})

    @app.post("/api/analyze-resume")
    def analyze_resume():
        data = request.get_json(silent=True) or {}
        text = (data.get("text") or "").strip()
        if not text:
            return error("Resume text is empty. Upload a resume or paste its text first.")
        info = data.get("info") or ra.extract_information(text)      # user-corrected info wins
        score = ra.score_resume(info, text)
        roles = ra.recommend_roles(info)
        summary = f"Score {score['total']}/100; {len(info.get('technical_skills', []))} technical skills found."
        analysis_id = database.save_analysis(info, score["total"], summary, data.get("filename"), db())
        return jsonify({"analysis_id": analysis_id, "info": info, "score": score, "roles": roles})

    @app.post("/api/job-match")
    def job_match():
        data = request.get_json(silent=True) or {}
        text = (data.get("text") or "").strip()
        jd = (data.get("job_description") or "").strip()
        if not text or not jd:
            return error("Both the resume text and the job description are required.")
        info = data.get("info") or ra.extract_information(text)
        result = job_matcher.match_resume_to_job(info, text, (data.get("job_title") or "").strip(), jd)
        database.save_job_match(data.get("analysis_id"), result["job_title"], jd, result["similarity_percent"],
                                result["matching_skills"], result["missing_skills"], result["recommendations"], db())
        return jsonify(result)

    @app.post("/api/ask")
    def ask():
        data = request.get_json(silent=True) or {}
        question = (data.get("question") or "").strip()
        if not question:
            return error("Please type a question.")
        if len(question) > 500:
            return error("Question is too long (maximum 500 characters).")
        return jsonify(ai_assistant.answer_question(question, kb, data.get("info")))

    @app.post("/api/generate-summary")
    def generate_summary():
        data = request.get_json(silent=True) or {}
        info = data.get("info") or (ra.extract_information(data["text"]) if data.get("text") else None)
        if not info:
            return error("Provide the resume text or extracted information.")
        return jsonify(ai_assistant.generate_summary(info))

    @app.post("/api/improve-resume")
    def improve_resume():
        data = request.get_json(silent=True) or {}
        info = data.get("info") or (ra.extract_information(data["text"]) if data.get("text") else None)
        if not info:
            return error("Provide the resume text or extracted information.")
        return jsonify(ai_assistant.suggest_improvements(info))

    @app.post("/api/feedback")
    def feedback():
        data = request.get_json(silent=True) or {}
        ftype = data.get("feedback_type")
        if ftype not in ("helpful", "not_helpful"):
            return error("feedback_type must be 'helpful' or 'not_helpful'.")
        fid = database.save_feedback((data.get("question") or "")[:500], ftype,
                                     (data.get("comment") or "")[:1000], db())
        return jsonify({"message": "Thank you for your feedback!", "feedback_id": fid})

    @app.delete("/api/analysis/<int:analysis_id>")
    def delete_analysis(analysis_id):
        if database.delete_analysis(analysis_id, db()):
            return jsonify({"message": "Stored analysis deleted."})
        return error("Analysis not found.", 404)

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=5000, debug=False)
