# ResumeIQ – Intelligent Resume Analysis & Career Recommendation Platform

A modular Python + Streamlit Resume Intelligence Platform featuring a clean **white & light-blue** SaaS interface, dynamic PDF/DOCX extraction (with Tesseract OCR fallback), context-aware skill-gap intelligence, project & experience evaluation, ATS compatibility checks, copyable resume rewrites, a 3-tier learning roadmap, interview preparation, and an 11-section downloadable PDF report.

## Modules

- `modules/resume_parser.py` — PyMuPDF + Tesseract OCR (PDF) and `python-docx` (DOCX paragraphs & tables) extraction across 16+ candidate fields including explicit experience dates.
- `modules/jd_processor.py` — Loads 9 role templates (`sample_data/job_descriptions.json`, including the full Software Engineer JD) and parses custom JDs into responsibilities, required/desirable skills, qualifications, and certifications.
- `modules/skill_extractor.py` — Dynamic NLP skill extraction and categorization (Programming Languages, Frameworks & Libraries, Databases, Cloud & DevOps, Tools & Technologies, Soft Skills).
- `modules/matching_engine.py` — Context-aware exact + semantic matching (`SentenceTransformer` when cached locally, or TF-IDF + `RapidFuzz`), provenance tracking (Skills list vs. Projects vs. Internships vs. Work), weighted 6-category scoring (`35/20/20/10/10/5`), and candidate suitability classification.
- `modules/experience_analyzer.py` — Work experience, internship, and project relevance scoring plus gap-closing project recommendations.
- `modules/ats_evaluator.py` — Transparent 10-factor ATS compatibility audit with issues and improvements.
- `modules/recommendation_engine.py` — Prioritized recommendations (What / Why / How / Fact-Preserving Example), copyable weak-verb rewrites, and Job Readiness Report synthesis.
- `modules/roadmap_generator.py` — Priority 1 (Essential), Priority 2 (Supporting), and Priority 3 (Competitive) learning roadmap.
- `modules/interview_prep.py` — Dynamic Technical, Project-Based, Experience-Based, and HR interview questions with expectations and answer frameworks.
- `modules/report_generator.py` — Generates an 11-section downloadable PDF report via ReportLab.
- `modules/llm_enhancer.py` — Optional environment-variable LLM detection (`OPENAI_API_KEY` / `GEMINI_API_KEY`) with local NLP fallback.

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Run Tests

```bash
pytest -v
```
