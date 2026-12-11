"""Dynamic NLP skill extraction and technical taxonomy categorization."""

from __future__ import annotations

import re
from typing import Any

NON_SKILL_WORDS = {
    "the", "and", "or", "for", "with", "using", "from", "that", "this", "into",
    "over", "your", "have", "has", "was", "were", "are", "been", "being", "will",
    "can", "also", "such", "more", "than", "their", "they", "them", "about",
    "through", "across", "under", "between", "within", "while", "where", "which",
    "when", "who", "what", "how", "why", "all", "any", "both", "each", "other",
    "we", "you", "our", "us", "in", "on", "at", "to", "of", "by", "as", "an", "a",
    "is", "be", "it", "its", "etc", "e.g", "i.e", "strong", "solid", "good",
    "excellent", "proven", "hands-on", "experience", "proficiency", "knowledge",
    "familiarity", "understanding", "ability", "skills", "skill", "required",
    "preferred", "requirements", "qualifications", "responsibilities", "role",
    "candidate", "team", "work", "working", "years", "year", "plus", "bonus",
    "nice", "must", "should", "looking", "seeking", "join", "build", "building",
    "develop", "developing", "design", "designing", "create", "creating",
    "manage", "managing", "support", "supporting", "ensure", "including",
    "related", "field", "degree", "bachelor", "master", "computer", "science",
    "engineering", "equivalent", "company", "client", "clients", "business",
    "high", "low", "new", "large", "small", "modern", "scalable", "clean",
    "efficient", "reliable", "fast", "best", "practices", "tools", "technologies",
    "frameworks", "languages", "databases", "platforms", "systems", "services",
    "solutions", "applications", "software", "developer", "engineer", "intern",
    "junior", "senior", "lead", "analyst", "summary", "education", "projects",
    "certifications", "achievements", "internships", "remote", "hybrid", "onsite",
    "programming", "backend", "frontend", "cloud", "devops", "version", "control",
    "testing", "security", "overview", "good-to-have", "motivated", "advanced",
    "concepts", "development", "production", "issues", "third-party", "discipline",
    "university", "college", "institute", "present", "current", "details",
}

SOFT_SKILL_TERMS = {
    "communication", "verbal communication", "written communication", "teamwork",
    "collaboration", "team player", "problem solving", "problem-solving",
    "analytical thinking", "critical thinking", "leadership", "mentoring",
    "time management", "prioritization", "adaptability", "presentation",
    "public speaking", "stakeholder management", "cross-functional collaboration",
    "attention to detail", "conflict resolution", "agile", "scrum",
    "project management", "interpersonal skills", "organizational skills",
}

PROGRAMMING_LANG_KEYS = {
    "python", "java", "c", "c++", "c#", "javascript", "typescript", "go", "golang",
    "rust", "sql", "r", "php", "kotlin", "swift", "bash", "shell scripting",
    "ruby", "scala", "html", "css", "html5", "css3",
}

FRAMEWORK_LIB_KEYS = {
    "fastapi", "django", "flask", "spring boot", "springboot", "node.js", "nodejs",
    "express", "express.js", "expressjs", "react", "react.js", "reactjs", "next.js",
    "nextjs", "angular", "vue", "vue.js", "vuejs", "tailwind css", "tailwindcss",
    "redux", "pandas", "numpy", "scikit-learn", "sklearn", "pytorch", "tensorflow",
    "keras", "matplotlib", "seaborn", "plotly", "streamlit", "langchain", "langgraph",
    "huggingface", "hugging face", "sentence transformers", "opencv", "spacy", "nltk",
    "bootstrap", "hibernate", "graphql", "rest api", "restful apis", "restful api",
}

DATABASE_KEYS = {
    "mysql", "postgresql", "postgres", "sqlite", "sqlite3", "mongodb", "mongo",
    "redis", "firebase", "firestore", "elasticsearch", "snowflake", "dynamodb",
    "oracle", "cassandra", "pinecone", "chromadb", "vector databases",
}

CLOUD_DEVOPS_KEYS = {
    "aws", "amazon web services", "azure", "gcp", "google cloud",
    "google cloud platform", "docker", "kubernetes", "k8s", "jenkins",
    "github actions", "ci/cd", "ci cd", "terraform", "ansible", "nginx",
    "linux", "prometheus", "grafana", "ec2", "s3", "lambda", "heroku", "vercel",
}

TOOLS_TECH_KEYS = {
    "git", "github", "gitlab", "bitbucket", "pytest", "junit", "jest", "cypress",
    "postman", "jwt", "oauth", "oauth 2.0", "https", "kafka", "rabbitmq",
    "jira", "figma", "vs code", "jupyter", "github copilot", "mlflow", "onnx",
    "spark", "celery", "swagger", "selenium", "playwright",
}

MULTIWORD_PATTERNS = [
    r"\bmachine\s+learning\b",
    r"\bdeep\s+learning\b",
    r"\bnatural\s+language\s+processing\b",
    r"\bdata\s+structures?\s*(?:and\s+algorithms)?\b",
    r"\bobject[\s-]oriented\s+(?:programming|design)\b",
    r"\bsystem\s+design\b",
    r"\bmicroservices?\s*(?:architecture)?\b",
    r"\bmultithreading\s*(?:and\s+concurrency)?\b",
    r"\bapi\s+optimization\b",
    r"\bdatabase\s+indexing\b",
    r"\bquery\s+optimization\b",
    r"\bapplication\s+security\b",
    r"\blogging\s+and\s+monitoring\b",
    r"\bdesign\s+patterns?\b",
    r"\bdistributed\s+systems?\b",
    r"\brest(?:ful)?\s+apis?\b",
    r"\bunit\s+tests?\b",
    r"\bunit\s+testing\b",
    r"\bintegration\s+testing\b",
    r"\bshell\s+scripting\b",
    r"\bgithub\s+actions\b",
    r"\bgithub\s+copilot\b",
    r"\bspring\s+boot\b",
    r"\btailwind\s+css\b",
    r"\bgoogle\s+cloud\s+platform\b",
    r"\bamazon\s+web\s+services\b",
    r"\boauth\s*2\.0\b",
    r"\bprompt\s+engineering\b",
    r"\bllm\s+api\s+integration\b",
    r"\bsoftware\s+development\s+lifecycle\b",
    r"\bproblem[\s-]solving\b",
    r"\bfeature\s+engineering\b",
    r"\bdata\s+visualization\b",
    r"\bstatistical\s+analysis\b",
    r"\bsentence\s+transformers\b",
    r"\bhugging\s+face\b",
    r"\bvector\s+databases?\b",
    r"\bscikit[\s-]learn\b",
]

LEADING_MODIFIER_RE = re.compile(
    r"^(?:strong|solid|good|excellent|deep|basic|proven|practical|hands-on|"
    r"working|advanced|fundamental|core|relevant|some|prior|minimum|ability\s+to\s+\w+|"
    r"experience\s+(?:with|in)|proficiency\s+(?:with|in)|knowledge\s+of|"
    r"familiarity\s+with|understanding\s+of|skilled\s+in|exposure\s+to|using|such\s+as)\s+",
    re.IGNORECASE,
)

TECH_SYMBOL_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:[A-Za-z][A-Za-z0-9]*(?:\+\+|#|\.js|\.py|\.ts|\.net)|\.NET|CI/CD|TCP/IP|UI/UX|OAuth\s*2\.0)(?![A-Za-z0-9_])",
    re.IGNORECASE,
)
ACRONYM_RE = re.compile(r"\b[A-Z][A-Z0-9/&+-]{1,7}\b")
PROPER_TECH_RE = re.compile(r"\b[A-Z][a-z]+[A-Za-z0-9]*(?:[.-][A-Za-z0-9]+)*\b")
SOFT_PHRASE_RE = re.compile(
    "|".join(re.escape(t) for t in sorted(SOFT_SKILL_TERMS, key=len, reverse=True)),
    re.IGNORECASE,
)


def normalize_skill_key(text: str) -> str:
    """Canonical comparison key preserving semantic equivalence across punctuation variants."""
    cleaned = re.sub(r"\s+", " ", text.strip().lower())
    cleaned = cleaned.replace(".js", "js").replace("-", " ")
    cleaned = re.sub(r"[()\[\]]", "", cleaned)
    if cleaned == "reactjs":
        return "react"
    if cleaned == "nextjs":
        return "next.js"
    if cleaned == "nodejs":
        return "node.js"
    if cleaned == "postgres":
        return "postgresql"
    if cleaned == "golang":
        return "go"
    if cleaned in {"restful apis", "restful api", "rest apis"}:
        return "rest api"
    return cleaned.strip()


def is_soft_skill(phrase: str) -> bool:
    """Return True if phrase is an interpersonal/soft skill."""
    low = phrase.lower().strip()
    return any(term in low for term in SOFT_SKILL_TERMS)


def classify_skill_bucket(phrase: str) -> str:
    """Classify a technical skill into Programming, Frameworks, Databases, Cloud/DevOps, or Tools."""
    low = phrase.lower().strip()
    norm = normalize_skill_key(phrase)
    if low in PROGRAMMING_LANG_KEYS or norm in PROGRAMMING_LANG_KEYS:
        return "programming_languages"
    if low in DATABASE_KEYS or norm in DATABASE_KEYS:
        return "databases"
    if low in CLOUD_DEVOPS_KEYS or norm in CLOUD_DEVOPS_KEYS:
        return "cloud_devops"
    if low in FRAMEWORK_LIB_KEYS or norm in FRAMEWORK_LIB_KEYS or low.endswith(".js"):
        return "frameworks_libraries"
    if low in TOOLS_TECH_KEYS or norm in TOOLS_TECH_KEYS:
        return "tools_technologies"
    return "other_technical"


def _clean_candidate(raw: str) -> str | None:
    text = re.sub(r"\s+", " ", raw).strip(" .,:;•-*–—/|()[]\"'")
    if not text:
        return None
    for _ in range(3):
        updated = LEADING_MODIFIER_RE.sub("", text).strip(" .,:;-/")
        if updated == text:
            break
        text = updated
    if not text or len(text) < 2 or len(text) > 50 or len(text.split()) > 5:
        return None
    low = text.lower()
    if low in NON_SKILL_WORDS or all(w.lower() in NON_SKILL_WORDS for w in text.split()):
        return None
    if re.fullmatch(r"[\d.%+\-]+", text):
        return None
    return text


def _split_list(segment: str) -> list[str]:
    protected = segment.replace("CI/CD", "CI__SLASH__CD").replace("ci/cd", "CI__SLASH__CD")
    protected = protected.replace("UI/UX", "UI__SLASH__UX").replace("TCP/IP", "TCP__SLASH__IP")
    protected = re.sub(r"\(([^)]{1,60})\)", r", \1 ", protected)
    parts = re.split(r"[,;|/]|\band\b|\bor\b|\bsuch as\b", protected, flags=re.IGNORECASE)
    out: list[str] = []
    for p in parts:
        restored = (
            p.replace("CI__SLASH__CD", "CI/CD")
            .replace("UI__SLASH__UX", "UI/UX")
            .replace("TCP__SLASH__IP", "TCP/IP")
        )
        cleaned = _clean_candidate(restored)
        if cleaned:
            out.append(cleaned)
    return out


def extract_skills_from_line(line: str) -> list[str]:
    """Extract technical and soft skill phrases dynamically from a line of text."""
    stripped = re.sub(
        r"^\s*(?:[•\-\*\u2022\u25aa\u25cf\u2013\u2014]+|\d+[.)])\s*", "", line
    ).strip()
    if not stripped:
        return []

    found: list[str] = []

    colon_match = re.match(r"^([A-Za-z &/]{2,35}):\s*(.+)$", stripped)
    if colon_match:
        found.extend(_split_list(colon_match.group(2)))

    prep_matches = re.findall(
        r"(?:experience\s+(?:with|in)|proficiency\s+(?:with|in)|knowledge\s+of|"
        r"familiarity\s+with|expertise\s+in|skilled\s+in|working\s+with|using|such\s+as)\s+([^.;\n]+)",
        stripped,
        flags=re.IGNORECASE,
    )
    for clause in prep_matches:
        found.extend(_split_list(clause))

    for pat in MULTIWORD_PATTERNS:
        for m in re.finditer(pat, stripped, flags=re.IGNORECASE):
            c = _clean_candidate(m.group(0))
            if c:
                found.append(c)

    for m in TECH_SYMBOL_RE.finditer(stripped):
        c = _clean_candidate(m.group(0))
        if c:
            found.append(c)

    for m in ACRONYM_RE.finditer(stripped):
        tok = m.group(0)
        if tok.lower() not in NON_SKILL_WORDS and tok not in {
            "GPA", "CGPA", "PDF", "DOCX", "USA", "INR", "USD", "BTECH", "MTECH", "JD",
        }:
            found.append(tok)

    if "," in stripped and len(stripped.split()) <= 18 and not colon_match:
        found.extend(_split_list(stripped))

    words = stripped.split()
    if len(words) > 1:
        for m in PROPER_TECH_RE.finditer(" ".join(words[1:])):
            c = _clean_candidate(m.group(0))
            if c:
                found.append(c)

    for m in SOFT_PHRASE_RE.finditer(stripped):
        c = _clean_candidate(m.group(0))
        if c:
            found.append(c)

    deduped: list[str] = []
    seen: set[str] = set()
    for item in found:
        key = normalize_skill_key(item)
        if key and key not in seen:
            seen.add(key)
            deduped.append(item)
    return deduped


def extract_categorized_resume_skills(
    full_text: str, sections: dict[str, str] | None = None
) -> dict[str, list[str]]:
    """Extract and organize resume skills into the requested technical & soft categories."""
    sections = sections or {}
    buckets: dict[str, dict[str, str]] = {
        "programming_languages": {},
        "frameworks_libraries": {},
        "databases": {},
        "cloud_devops": {},
        "tools_technologies": {},
        "other_technical": {},
        "soft_skills": {},
    }

    def _register(skill: str, force_bucket: str | None = None) -> None:
        key = normalize_skill_key(skill)
        if not key:
            return
        if is_soft_skill(skill) or force_bucket == "soft_skills":
            buckets["soft_skills"].setdefault(key, skill)
            return
        bucket = force_bucket or classify_skill_bucket(skill)
        buckets[bucket].setdefault(key, skill)

    skills_sec = sections.get("skills", "")
    for line in skills_sec.splitlines():
        clean = re.sub(
            r"^\s*(?:[•\-\*\u2022\u25aa\u25cf\u2013\u2014]+|\d+[.)])\s*", "", line
        ).strip()
        if not clean:
            continue
        if ":" in clean:
            label, values = clean.split(":", 1)
            lbl = label.lower()
            forced = None
            if "soft" in lbl or "interpersonal" in lbl:
                forced = "soft_skills"
            elif "language" in lbl or "programming" in lbl:
                forced = "programming_languages"
            elif "framework" in lbl or "librar" in lbl:
                forced = "frameworks_libraries"
            elif "database" in lbl or "data store" in lbl:
                forced = "databases"
            elif "cloud" in lbl or "devops" in lbl:
                forced = "cloud_devops"
            elif "tool" in lbl:
                forced = "tools_technologies"
            for item in _split_list(values):
                _register(item, force_bucket=forced)
        else:
            for item in _split_list(clean):
                _register(item)

    for line in full_text.splitlines():
        for item in extract_skills_from_line(line):
            _register(item)

    result: dict[str, list[str]] = {
        k: list(v.values()) for k, v in buckets.items()
    }
    technical_combined: dict[str, str] = {}
    for k in (
        "programming_languages",
        "frameworks_libraries",
        "databases",
        "cloud_devops",
        "tools_technologies",
        "other_technical",
    ):
        for item in result[k]:
            technical_combined.setdefault(normalize_skill_key(item), item)

    result["technical_skills"] = list(technical_combined.values())
    result["all_skills"] = list(
        dict.fromkeys(result["technical_skills"] + result["soft_skills"])
    )
    return result
