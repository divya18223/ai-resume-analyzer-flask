"""make_sample_files.py - turn the .txt sample resumes into PDF and DOCX files for upload testing.
Run:  python make_sample_files.py"""
import glob, os
import docx
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample_data")
styles = getSampleStyleSheet()
for txt in sorted(glob.glob(os.path.join(folder, "resume_*.txt"))):
    lines = open(txt, encoding="utf-8").read().split("\n")
    base = txt[:-4]
    story = []
    for l in lines:
        if not l.strip():
            story.append(Spacer(1, 6)); continue
        safe = l.replace("&", "&amp;").replace("<", "&lt;")
        story.append(Paragraph(safe, styles["Heading3"] if l.isupper() else styles["Normal"]))
    SimpleDocTemplate(base + ".pdf", pagesize=A4).build(story)
    d = docx.Document()
    for l in lines:
        d.add_paragraph(l)
    d.save(base + ".docx")
    print("created", os.path.basename(base) + ".pdf / .docx")
