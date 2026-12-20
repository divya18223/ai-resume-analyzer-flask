# AI Resume Analyzer

Intelligent resume analysis and job recommendation using NLP, TF-IDF, Retrieval-Augmented Generation (RAG) and a **local** LLM (Ollama + `llama3.2:3b`). Flask + SQLite + plain HTML/CSS/JavaScript. Runs on a Windows laptop **without a GPU**.

> The score and similarity values are *guidance metrics* made for this project. They are not official ATS scores and do not predict hiring. A skill shown as "missing" is only a skill that is **not mentioned** in the resume text.

**Works even if Ollama is off:** questions are answered from the knowledge base (RAG fallback) and summaries use a template built from your real extracted facts.

---
## What is inside
| File | Purpose |
|---|---|
| `app.py` | Flask pages and REST API |
| `config.py` | Settings (upload limit, Ollama model, score weights) |
| `resume_parser.py` | Reads PDF/DOCX, cleans text, finds sections, name, e-mail, phone |
| `resume_analyzer.py` | Skill extraction, 0-100 quality score, job-role recommendation |
| `job_matcher.py` | TF-IDF + cosine similarity, skill-gap analysis |
| `retrieval.py` | RAG retrieval (TF-IDF over the knowledge base) |
| `ai_assistant.py` | Ollama calls, prompts, fallbacks, summary generation |
| `database.py` | SQLite (3 tables, parameterized queries) |
| `data/resume_knowledge.json / .csv` | 38 guidance records (21 with verified source links) |
| `sample_data/` | 3 fictional resumes (.txt/.pdf/.docx) and 3 job descriptions |
| `tests/` | 65 pytest tests (Ollama is mocked) |
| `docs/` | Project report, architecture, presentation outline, viva Q&A |

---
## Windows 10/11 step-by-step (PowerShell + VS Code)

### Part A - Install the tools (one time)
**1. Python 3.10+** - Open https://www.python.org/downloads/ in Chrome, download the Windows installer. **Tick "Add python.exe to PATH"** on the first screen, then Install Now.
Check in **Windows PowerShell** (Start menu, type `powershell`):
```powershell
python --version
```
Expect: `Python 3.x.x`. If you see "not recognized", reinstall and tick the PATH box.

**2. Visual Studio Code** - https://code.visualstudio.com/ -> download -> install (keep defaults). Open VS Code, press `Ctrl+Shift+X`, search **Python** (Microsoft), click Install.

**3. Git (optional, only for GitHub)** - https://git-scm.com/download/win -> install with defaults. Check: `git --version`.

**4. Ollama (the local LLM)** - https://ollama.com/download -> Windows -> run the installer. It runs in the background (llama icon near the clock).

**5. Download the model (about 2 GB, needs internet once).** In **PowerShell**:
```powershell
ollama pull llama3.2:3b
```
Expect a progress bar ending in `success`.

**6. Verify Ollama** (still PowerShell):
```powershell
ollama list
ollama run llama3.2:3b "Say hello in one sentence"
```
Expect the model to answer. Type `/bye` to leave. (This window is the **Ollama terminal**.)

### Part B - Set up the project
**7-9. Create the folder and files.** You received a ZIP, so nothing has to be typed by hand: right-click the ZIP -> **Extract All...** -> choose `C:\Projects`. You get `C:\Projects\AI_Resume_Analyzer` with every subfolder and file already inside (see the table above).

**10. Open in VS Code:** VS Code -> File -> Open Folder -> `C:\Projects\AI_Resume_Analyzer`. Press `` Ctrl+` `` to open the **VS Code terminal** (make sure it says PowerShell).

**11. Create a virtual environment** (VS Code terminal):
```powershell
python -m venv venv
```
Creates a `venv` folder (takes a few seconds).

**12. Activate it:**
```powershell
.\venv\Scripts\Activate.ps1
```
Expect `(venv)` at the start of the line. If PowerShell says "running scripts is disabled", run this once and try again:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

**13. Install requirements:**
```powershell
pip install -r requirements.txt
```
Expect a list of installed packages and no red errors (1-3 minutes).

**14. Initialise the database:**
```powershell
python database.py
```
Expect `Database ready at: ...resume_analyzer.db`.

### Part C - Run and test
**15. Start the app:**
```powershell
python app.py
```
Expect `Running on http://127.0.0.1:5000`. Leave this terminal open.

**16. Open Chrome** and go to `http://127.0.0.1:5000`.

**17-18. Upload and extraction:** click *Resume Analyzer* -> drag `sample_data\resume_fresher_ananya.pdf` (or the .docx) into the box. You should see "Text extracted..." and the resume text in the box.

**19. Analysis:** click **Analyze Resume**. You get the score ring, breakdown, extracted fields (editable), strengths, improvements and role suggestions. Sample resumes give scores around 76-85 in my test run (your numbers may differ slightly if you edit text).

**20-21. Job matching and skill gap:** click *Match with a job description* -> paste `sample_data\jd_python_intern.txt` -> **Analyze Job Match**. You see similarity %, matching skills, missing (not mentioned) skills, learning plan.

**22. AI assistant:** open *AI Assistant* and click a sample question. With Ollama running you see the badge **AI-generated (Llama 3.2:3b + RAG)** (first answer can take 30-90 s on CPU). With Ollama stopped you see **Knowledge base answer (LLM off)** - both are correct behaviour.

**23. Check Ollama and RAG:** open `http://127.0.0.1:5000/api/health` in Chrome. Expect `"knowledge_records": 38` and `"ollama": {"available": true, "model_installed": true ...}`. If `available` is false, start Ollama and refresh.

**24. Run automated tests:** open a **second** VS Code terminal (`+` icon), activate the venv again (step 12), then:
```powershell
python -m pytest -v
```
Expect `65 passed`. Tests mock Ollama, so they need no LLM and no internet.

### Optional: regenerate sample PDF/DOCX files
```powershell
python make_sample_files.py
```

---
## 25. Troubleshooting
| Problem | Fix |
|---|---|
| `python` not recognized | Reinstall Python with "Add to PATH" ticked, reopen PowerShell |
| `Activate.ps1 cannot be loaded` | `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` |
| `ModuleNotFoundError: flask` | venv not active (step 12) or requirements not installed (step 13) |
| `Address already in use` | Another app uses port 5000. Close it, or change `port=5000` at the bottom of `app.py` |
| Health shows Ollama `available: false` | Start Ollama from the Start menu; check `ollama list` |
| Assistant says model not installed | `ollama pull llama3.2:3b` |
| LLM very slow | Normal on CPU. Wait, or close other programs. App still works with fallbacks |
| "scanned image" error | PDF has no text layer (OCR is not supported). Use a text-based PDF or DOCX |
| "File is too large" | Limit is 5 MB (`config.py`) |
| Wrong name/skills extracted | Correct them in the editable fields and press *Re-calculate* |
| Port or Chrome shows old page | Press `Ctrl+F5` |

## Privacy summary
Uploaded files are saved to a temporary file, read, and **deleted immediately**. The database never stores name, e-mail, phone or (by default) the file name. Resume text stays in your browser tab (sessionStorage) and is never sent anywhere except your own computer's Flask server and local Ollama. Logs contain no resume text.

## Honest limitations
Rule-based extraction can miss unusual layouts; scanned PDFs are unsupported; TF-IDF compares words, not deep meaning; a 3B local model can be slow and may make mistakes (prompts forbid invention, but always read AI text before using it); knowledge records marked "Project author's compilation" are general practice, not quotes from a source.
