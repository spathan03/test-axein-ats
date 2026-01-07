#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Resume Profiler Pro – Human-Friendly AI Resume Review (Single File)
(NO ATS, NO JD)

Goals (based on your feedback):
- Output must be clean, readable, and NOT “JSON-dumpy”.
- No unnecessary symbols/gibberish in PDF/console.
- No random Atlassian/product targeting unless it exists in the resume.
- Add a Profile Score that blends:
    (1) local heuristic scoring + (2) Ollama’s review score (if available)
- Clear separators and well-structured sections like online resume review apps.
- Still works without Ollama (local-only analysis).

Usage:
  python3 resume_profiler_pro.py "Resume.pdf" --target-role "Support Manager"
  python3 resume_profiler_pro.py "Resume.pdf" --no-ai
  python3 resume_profiler_pro.py --target-role "Technical Account Manager"   (auto-detect resume if name includes "resume")

Outputs:
  - <Candidate>_Resume_Profile_Report.json
  - <Candidate>_Resume_Profile_Report.pdf
  - <Candidate>_Resume_Profile_Report.txt   (easy to read + share)
"""

import os
import sys
import re
import json
import time
import argparse
import platform
import subprocess
import threading
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Set, Optional, Any
from collections import Counter, defaultdict

logging.getLogger("pdfminer").setLevel(logging.ERROR)

VERSION = "3.0.0 (Resume Profiler Pro)"

# ============================================================
# 1) Dependencies
# ============================================================

def check_dependencies() -> Dict[str, Any]:
    deps: Dict[str, Any] = {
        "pdfplumber": None,
        "pypdf": None,
        "docx": None,
        "spacy_nlp": None,
        "reportlab": None,
        "language_tool": None,
        "pdf2image": None,
        "pytesseract": None,
        "tesseract": False,
        "requests": None,  # optional for Ollama HTTP
    }

    # PDF text extraction
    try:
        import pdfplumber  # type: ignore
        deps["pdfplumber"] = pdfplumber
    except ImportError:
        pass

    try:
        import PyPDF2 as pypdf  # type: ignore
        deps["pypdf"] = pypdf
    except ImportError:
        pass

    # DOCX
    try:
        from docx import Document  # type: ignore
        deps["docx"] = Document
    except ImportError:
        pass

    # SpaCy (critical)
    try:
        import spacy  # type: ignore
        try:
            # Speed: disable parser (we mainly need NER + tagger/lemmatizer)
            nlp = spacy.load("en_core_web_sm", disable=["parser"])
        except OSError:
            print("SpaCy model 'en_core_web_sm' not found. Downloading...")
            subprocess.run([sys.executable, "-m", "spacy", "download", "en_core_web_sm"], check=True)
            nlp = spacy.load("en_core_web_sm", disable=["parser"])

        # Guard: large resumes
        try:
            nlp.max_length = max(nlp.max_length, 2_000_000)
        except Exception:
            pass

        deps["spacy_nlp"] = nlp
    except ImportError:
        print("ERROR: 'spacy' missing. Install with: pip install spacy")
        sys.exit(1)

    # Grammar tool (optional)
    try:
        import language_tool_python  # type: ignore
        deps["language_tool"] = language_tool_python
    except ImportError:
        deps["language_tool"] = None

    # ReportLab (critical for PDF)
    try:
        from reportlab.lib.pagesizes import A4  # type: ignore
        from reportlab.lib import colors  # type: ignore
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle  # type: ignore
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, KeepTogether  # type: ignore
        from reportlab.lib.units import mm  # type: ignore

        deps["reportlab"] = {
            "A4": A4,
            "colors": colors,
            "styles": getSampleStyleSheet(),
            "ParagraphStyle": ParagraphStyle,
            "SimpleDocTemplate": SimpleDocTemplate,
            "Paragraph": Paragraph,
            "Spacer": Spacer,
            "Table": Table,
            "TableStyle": TableStyle,
            "KeepTogether": KeepTogether,
            "mm": mm,
        }
    except ImportError:
        print("ERROR: 'reportlab' missing. Install with: pip install reportlab")
        sys.exit(1)

    # OCR (optional)
    try:
        from pdf2image import convert_from_path  # type: ignore
        import pytesseract  # type: ignore
        deps["pdf2image"] = convert_from_path
        deps["pytesseract"] = pytesseract
        deps["tesseract"] = True
    except ImportError:
        pass

    # requests (optional for Ollama HTTP)
    try:
        import requests  # type: ignore
        deps["requests"] = requests
    except ImportError:
        deps["requests"] = None

    return deps


DEPS = check_dependencies()

# Console colors (kept minimal)
if platform.system() != "Windows":
    COLORS = {
        "H": "\033[95m",   # header
        "C": "\033[96m",   # cyan
        "G": "\033[92m",   # green
        "Y": "\033[93m",   # yellow
        "R": "\033[91m",   # red
        "B": "\033[1m",    # bold
        "E": "\033[0m",    # end
    }
else:
    COLORS = {k: "" for k in ["H", "C", "G", "Y", "R", "B", "E"]}

# Small SpaCy cache for speed
_SPACY_DOC_CACHE: Dict[int, Any] = {}

# ============================================================
# 2) Spinner
# ============================================================

class Spinner:
    def __init__(self, message: str = "Working...", delay: float = 0.08):
        self.spinner = ["|", "/", "-", "\\"]
        self.delay = delay
        self.busy = False
        self.message = message

    def _animate(self) -> None:
        i = 0
        while self.busy:
            sys.stdout.write(f"\r{COLORS['C']}{self.spinner[i % len(self.spinner)]}{COLORS['E']} {self.message}")
            sys.stdout.flush()
            time.sleep(self.delay)
            i += 1
        sys.stdout.write("\r" + (" " * (len(self.message) + 4)) + "\r")
        sys.stdout.flush()

    def __enter__(self):
        self.busy = True
        t = threading.Thread(target=self._animate, daemon=True)
        t.start()

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.busy = False
        time.sleep(self.delay)

# ============================================================
# 3) Text Normalization (prevents “gibberish”)
# ============================================================

BULLET_CHARS = {"•", "●", "▪", "◦", "‣", "⁃", "∙", "–", "—", "➤", "➢", "►", "■", "□", "◆", "◇", "*", "-"}

def normalize_text_for_analysis(text: str) -> str:
    if not text:
        return ""

    # Remove weird control chars, keep basic punctuation/newlines
    text = text.replace("\r", "\n")
    text = "".join(ch for ch in text if (ch.isprintable() or ch in "\n\t"))

    # De-hyphenate line breaks: "responsibili-\nties" -> "responsibilities"
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)

    # Normalize bullets to "- "
    for b in BULLET_CHARS:
        text = text.replace(b, "-")

    # Cleanup spacing
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()

def sanitize_for_output(text: str) -> str:
    """
    Make content safe/readable for PDF & text output:
    - remove stray artifacts
    - collapse whitespace
    """
    if not text:
        return ""
    text = text.replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def safe_filename(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", (name or "").strip()).strip("_")
    return s or "Candidate"

# ============================================================
# 4) Document Reader (PDF/DOCX/TXT + optional OCR)
# ============================================================

class DocumentReader:
    def __init__(self):
        self.meta: Dict[str, Any] = {}

    def read(self, filepath: str) -> str:
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"File not found: {filepath}")

        ext = Path(filepath).suffix.lower()
        meta = {
            "path": filepath,
            "ext": ext,
            "ocr_used": False,
            "is_scanned": False,
            "table_count": 0,
            "char_count": 0,
            "image_count": 0,  # best-effort
        }

        raw = ""
        try:
            if ext == ".pdf":
                raw = self._read_pdf(filepath, meta)
            elif ext == ".docx":
                raw = self._read_docx(filepath, meta)
            elif ext == ".txt":
                raw = Path(filepath).read_text(encoding="utf-8", errors="ignore")
            else:
                raise ValueError(f"Unsupported format: {ext}")
        except Exception as e:
            print(f"{COLORS['R']}Error reading file: {e}{COLORS['E']}")
            raw = ""

        cleaned = normalize_text_for_analysis(raw)
        meta["char_count"] = len(cleaned)
        self.meta = meta
        return cleaned

    def _read_pdf(self, path: str, meta: Dict[str, Any]) -> str:
        text = ""

        # pdfplumber preferred (and can count images)
        if DEPS["pdfplumber"] is not None:
            try:
                with DEPS["pdfplumber"].open(path) as pdf:  # type: ignore
                    pages_text = []
                    img_count = 0
                    for page in pdf.pages:
                        pages_text.append(page.extract_text() or "")
                        try:
                            img_count += len(getattr(page, "images", []) or [])
                        except Exception:
                            pass
                    text = "\n".join(pages_text)
                    meta["image_count"] = img_count
            except Exception:
                pass

        # fallback PyPDF2
        if not text and DEPS["pypdf"] is not None:
            try:
                reader = DEPS["pypdf"].PdfReader(path)  # type: ignore
                pages = []
                for p in reader.pages:
                    try:
                        pages.append(p.extract_text() or "")
                    except Exception:
                        continue
                text = "\n".join(pages)
            except Exception:
                pass

        # OCR fallback if very low text
        if len((text or "").strip()) < 200 and DEPS["tesseract"]:
            meta["ocr_used"] = True
            meta["is_scanned"] = True
            try:
                images = DEPS["pdf2image"](path)  # type: ignore
                ocr_texts = []
                for img in images:
                    try:
                        ocr_texts.append(DEPS["pytesseract"].image_to_string(img))  # type: ignore
                    except Exception:
                        continue
                text = "\n".join(ocr_texts)
            except Exception:
                pass

        return text or ""

    def _read_docx(self, path: str, meta: Dict[str, Any]) -> str:
        if DEPS["docx"] is None:
            return ""
        doc = DEPS["docx"](path)  # type: ignore
        chunks: List[str] = []

        # tables
        try:
            meta["table_count"] = len(doc.tables)
        except Exception:
            meta["table_count"] = 0

        # images (best effort)
        try:
            meta["image_count"] = len(getattr(doc, "inline_shapes", []) or [])
        except Exception:
            meta["image_count"] = 0

        for p in doc.paragraphs:
            if p.text:
                chunks.append(p.text)

        for table in doc.tables:
            for row in table.rows:
                row_data = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if row_data:
                    chunks.append(" | ".join(row_data))

        return "\n".join(chunks)

# ============================================================
# 5) NLP + Heuristics
# ============================================================

MONTHS = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

def parse_month_year(s: str) -> Optional[datetime]:
    s = s.strip().lower()
    if s in {"present", "current", "now"}:
        return datetime.now()
    # formats: "jan 2020", "january 2020"
    m = re.match(r"^([a-z]{3,9})\s+(\d{4})$", s)
    if not m:
        return None
    mo = MONTHS.get(m.group(1), 1)
    yr = int(m.group(2))
    return datetime(yr, mo, 1)

def estimate_experience(text: str) -> Dict[str, Any]:
    t = text.lower()

    # explicit years
    explicit = 0
    explicit_matches = re.findall(r"\b(\d{1,2})\+?\s+years?\b", t)
    if explicit_matches:
        explicit = max(int(x) for x in explicit_matches)

    # date range patterns
    ranges: List[Tuple[datetime, datetime]] = []
    now = datetime.now()

    # "Jan 2018 - Present" OR "January 2018 – Mar 2022"
    for mo, yr, end in re.findall(r"\b([a-z]{3,9})\s+(\d{4})\s*[-–]\s*(present|current|now|[a-z]{3,9}\s+\d{4})\b", t):
        start = datetime(int(yr), MONTHS.get(mo, 1), 1)
        end_dt = parse_month_year(end) or now
        if end_dt < start:
            continue
        ranges.append((start, end_dt))

    # "2019 - 2022" OR "2019 - Present"
    for y1, y2 in re.findall(r"\b(\d{4})\s*[-–]\s*(present|current|now|\d{4})\b", t):
        start = datetime(int(y1), 1, 1)
        end_dt = now if y2 in {"present", "current", "now"} else datetime(int(y2), 12, 1)
        if end_dt < start:
            continue
        ranges.append((start, end_dt))

    # heuristic: earliest start -> now (avoids weird max-only)
    years_from_dates = 0.0
    earliest = None
    if ranges:
        earliest = min(r[0] for r in ranges)
        diff_months = max(0, (now.year - earliest.year) * 12 + (now.month - earliest.month))
        years_from_dates = diff_months / 12.0

    est_years = max(explicit, int(round(years_from_dates)))
    if est_years >= 10:
        seniority = "Senior / Leadership"
    elif est_years >= 6:
        seniority = "Mid-Senior"
    elif est_years >= 3:
        seniority = "Mid-Level"
    else:
        seniority = "Early Career"

    return {
        "explicit_years": explicit,
        "date_range_years_approx": round(years_from_dates, 1),
        "estimated_years": est_years,
        "seniority": seniority,
        "earliest_start_detected": earliest.strftime("%Y-%m") if earliest else None,
    }

class NLPProcessor:
    def __init__(self):
        self.nlp = DEPS["spacy_nlp"]
        self.stop_words = self.nlp.Defaults.stop_words

        # Action verbs: generic (no vendor bias)
        self.action_verbs = {
            "led","built","developed","designed","implemented","improved","optimized","automated",
            "delivered","managed","owned","reduced","increased","created","launched","migrated",
            "resolved","streamlined","coordinated","orchestrated","integrated","deployed","refactored",
            "enabled","mentored","trained","supported","scaled","standardized","monitored","analyzed",
        }

        # Filler phrases to penalize
        self.filler_phrases = {
            "responsible for","worked on","helped with","involved in","participated in","assisted with",
            "various tasks","handled","worked as","duties included",
        }

        # Broad skills taxonomy (neutral).
        # NOTE: We only “match” skills that literally appear in the resume text.
        self.skills_db: Dict[str, Set[str]] = {
            "cloud_devops": {
                "aws","azure","gcp","docker","kubernetes","terraform","ansible","linux","bash","git",
                "ci/cd","jenkins","github actions","monitoring","observability","prometheus","grafana",
                "nginx","load balancer","sre","incident management","on-call",
            },
            "data": {
                "sql","postgresql","mysql","oracle","mssql","data pipeline","etl","airflow","spark",
                "data warehouse","snowflake","bigquery","redshift","tableau","power bi","python","pandas",
            },
            "software": {
                "python","java","javascript","typescript","node","react","api","rest","graphql","microservices",
                "testing","unit tests","integration tests",
            },
            "support_success": {
                "customer success","technical account manager","tam","sla","slo","root cause analysis",
                "escalation","support","ticketing","service delivery","stakeholder management",
                "problem management","knowledge base","documentation",
            },
            "security_identity": {
                "sso","saml","oauth","openid","iam","okta","azure ad","security","compliance",
            },
            "soft": {
                "leadership","communication","collaboration","mentoring","negotiation","time management",
                "project management","stakeholder management","cross-functional",
            },
        }

    def spacy_doc(self, text: str):
        key = hash(text)
        if key not in _SPACY_DOC_CACHE:
            _SPACY_DOC_CACHE[key] = self.nlp(text)
        return _SPACY_DOC_CACHE[key]

    def extract_candidate_name(self, text: str) -> str:
        lines = [l.strip() for l in text.split("\n") if l.strip()]
        header = "\n".join(lines[:18])
        doc = self.spacy_doc(header)

        # 1) PERSON entity
        for ent in doc.ents:
            if ent.label_ == "PERSON":
                name = ent.text.strip()
                if len(name.split()) >= 2 and not any(ch.isdigit() for ch in name):
                    bad = {"resume","curriculum vitae","cv","profile","summary"}
                    if name.lower() not in bad:
                        return " ".join(w.capitalize() for w in name.split())

        # 2) heuristic: first non-contact header line that looks like a name
        ignore = {"resume","curriculum","vitae","profile","summary","experience"}
        for line in lines[:8]:
            low = line.lower()
            if any(k in low for k in ["@", "http", "linkedin", "phone", "contact"]):
                continue
            cleaned = re.sub(r"[^A-Za-z\s]", "", line).strip()
            if not cleaned:
                continue
            words = cleaned.split()
            if not (1 < len(words) <= 4):
                continue
            if any(w.lower() in ignore for w in words):
                continue
            return " ".join(w.capitalize() for w in words)

        return "Candidate"

    def extract_keywords(self, text: str, top_n: int = 35) -> List[Tuple[str, int]]:
        doc = self.spacy_doc(text.lower())
        words: List[str] = []
        for token in doc:
            if token.is_stop or token.is_punct:
                continue
            if token.pos_ in {"NOUN","PROPN"} and len(token.text) > 2:
                words.append(token.lemma_)
        for ent in doc.ents:
            if ent.label_ in {"ORG","PRODUCT","GPE"}:
                words.append(ent.text.lower())
        return Counter(words).most_common(top_n)

    def extract_skills(self, text: str) -> Dict[str, List[str]]:
        t = text.lower()
        found: Dict[str, Set[str]] = {k: set() for k in self.skills_db.keys()}

        for cat, skills in self.skills_db.items():
            for s in skills:
                # word boundary for single words; for multi words, do a safe contains with boundaries on ends
                if " " in s:
                    if re.search(r"(?<!\w)" + re.escape(s) + r"(?!\w)", t):
                        found[cat].add(s)
                else:
                    if re.search(r"\b" + re.escape(s) + r"\b", t):
                        found[cat].add(s)

        # merge technical buckets into one list for simpler UI
        tech = set().union(found["cloud_devops"], found["data"], found["software"], found["support_success"], found["security_identity"])
        soft = found["soft"]

        return {
            "technical": sorted(tech),
            "soft": sorted(soft),
            "by_category": {k: sorted(v) for k, v in found.items()},
        }

    def infer_role_archetype_local(self, text: str) -> str:
        """Neutral inference based on signals present in resume text."""
        t = text.lower()
        signals = []

        if any(k in t for k in ["technical account manager", "tam", "customer success", "escalation", "sla"]):
            signals.append("Customer / Support Leadership")
        if any(k in t for k in ["aws", "azure", "gcp", "terraform", "kubernetes", "docker"]):
            signals.append("Cloud / DevOps")
        if any(k in t for k in ["etl", "data pipeline", "warehouse", "airflow", "spark"]):
            signals.append("Data / Analytics")
        if any(k in t for k in ["api", "microservices", "react", "node", "python", "java"]):
            signals.append("Software Engineering")
        if any(k in t for k in ["sso", "saml", "oauth", "iam", "okta"]):
            signals.append("Identity / Security")

        return " + ".join(signals) if signals else "General Professional Profile"

# ============================================================
# 6) Structure + Personal Info + Grammar
# ============================================================

class ResumeStructureAnalyzer:
    def __init__(self, action_verbs: Set[str], filler_phrases: Set[str]):
        self.action_verbs = action_verbs
        self.filler_phrases = filler_phrases

        self.expected_sections = [
            "summary", "experience", "skills", "education", "projects", "certifications"
        ]

    def analyze(self, text: str) -> Dict[str, Any]:
        lines = [l.strip() for l in text.split("\n") if l.strip()]
        lower = text.lower()

        found_sections = [s for s in self.expected_sections if re.search(rf"\b{s}\b", lower)]
        missing_sections = [s for s in self.expected_sections if s not in found_sections]

        has_email = bool(re.search(r"[\w\.-]+@[\w\.-]+", text))
        has_phone = bool(re.search(r"(?:\+?\d{1,3}[- ]?)?\d{7,13}", text))
        has_linkedin = "linkedin.com" in lower

        bullets = [l for l in lines if l.startswith("-")]

        strong = 0
        quantified = 0
        filler = 0
        weak_preview: List[str] = []
        filler_preview: List[str] = []

        for b in bullets:
            b_low = b.lower().strip()
            parts = b.split()
            # first real word after bullet dash
            first_word = re.sub(r"[^a-zA-Z]", "", parts[1] if len(parts) > 1 else "").lower()
            if first_word in self.action_verbs:
                strong += 1
            else:
                if len(weak_preview) < 6:
                    weak_preview.append((b[:110] + ("..." if len(b) > 110 else "")).strip())

            if re.search(r"\b\d+(\.\d+)?%|\b\d{2,}\b|\b\d+\+\b|\b(inr|usd|eur)\b", b_low, re.I):
                quantified += 1

            if any(fp in b_low for fp in self.filler_phrases):
                filler += 1
                if len(filler_preview) < 6:
                    filler_preview.append((b[:110] + ("..." if len(b) > 110 else "")).strip())

        bullet_count = len(bullets)
        strong_ratio = round((strong / max(1, bullet_count)) * 100.0, 1)
        quantified_ratio = round((quantified / max(1, bullet_count)) * 100.0, 1)

        word_count = len(re.findall(r"\w+", text))
        # conservative estimate
        est_pages = 1 if word_count < 550 else 2 if word_count < 1050 else 3

        # repetition check (simple): repeated 2-grams (excluding stop/filler words)
        rep = self._repetition_score(text)

        return {
            "sections_found": found_sections,
            "missing_sections": missing_sections,
            "contact": {"email": has_email, "phone": has_phone, "linkedin": has_linkedin},
            "bullet_count": bullet_count,
            "strong_bullets": strong,
            "quantified_bullets": quantified,
            "strong_bullet_ratio_pct": strong_ratio,
            "quantified_ratio_pct": quantified_ratio,
            "filler_bullets": filler,
            "weak_bullets_preview": weak_preview,
            "filler_bullets_preview": filler_preview,
            "word_count": word_count,
            "estimated_pages": est_pages,
            "repetition": rep,
        }

    def _repetition_score(self, text: str) -> Dict[str, Any]:
        lower = re.sub(r"[^a-z0-9\s]", " ", text.lower())
        words = [w for w in lower.split() if len(w) > 2]
        # bigrams
        bigrams = [" ".join(words[i:i+2]) for i in range(len(words)-1)]
        c = Counter(bigrams)
        common = [(k, v) for k, v in c.most_common(8) if v >= 6]  # repeated a lot
        score = 0
        if common:
            # more repetition -> higher score (bad)
            score = min(100, sum(v for _, v in common) * 2)
        return {"repetition_score_badness_0_100": score, "repeated_phrases": common}

class PersonalInfoAnalyzer:
    def analyze(self, text: str) -> Dict[str, Any]:
        lines = [l.strip() for l in text.split("\n") if l.strip()]
        res: Dict[str, List[str]] = {
            "dob_or_age": [],
            "marital_status": [],
            "gender": [],
            "nationality_religion": [],
            "id_numbers": [],
            "hobbies": [],
            "address_too_detailed": [],
        }

        for raw in lines:
            low = raw.lower()

            if any(k in low for k in ["date of birth", "d.o.b", "dob", "birth date"]) or re.search(r"\bage\s*[:\-]\s*\d{1,2}\b", low):
                res["dob_or_age"].append(raw); continue

            if "marital status" in low or re.search(r"\b(single|married|divorced|widowed)\b", low):
                res["marital_status"].append(raw); continue

            if "gender" in low:
                res["gender"].append(raw); continue

            if any(k in low for k in ["nationality", "citizenship", "religion", "caste"]):
                res["nationality_religion"].append(raw); continue

            if any(k in low for k in ["aadhaar", "aadhar", "pan ", "passport", "driving license"]):
                res["id_numbers"].append(raw); continue

            if "hobbies" in low or re.search(r"\binterests\b", low):
                res["hobbies"].append(raw); continue

            if any(k in low for k in ["street", "lane", "road", "house no", "near", "post box"]) or re.search(r"\b(pincode|pin code|zip code)\b", low):
                res["address_too_detailed"].append(raw); continue

        has_any = any(v for v in res.values())
        return {"has_any": has_any, "flags": res}

class GrammarChecker:
    def __init__(self):
        self.tool = None
        if DEPS["language_tool"] is not None:
            try:
                self.tool = DEPS["language_tool"].LanguageTool("en-US")  # type: ignore
            except Exception:
                self.tool = None

    def check(self, text: str) -> List[Dict[str, Any]]:
        if self.tool is None:
            return []
        # speed: sample only first chunk
        sample = text[:2200]
        try:
            matches = self.tool.check(sample)
        except Exception:
            return []

        out: List[Dict[str, Any]] = []
        for m in matches:
            if m.ruleId in {"MORFOLOGIK_RULE_EN_US", "WHITESPACE_RULE"}:
                continue
            out.append({
                "message": (m.message or "").strip(),
                "snippet": (m.context or "").strip(),
                "replacements": (m.replacements or [])[:3],
                "rule_id": m.ruleId,
            })
        return out

# ============================================================
# 7) Ollama Client (Optional)
# ============================================================

class OllamaClient:
    """
    Uses HTTP /api/chat when possible, else CLI fallback.
    """
    def __init__(self, model: Optional[str] = None):
        self.model = model or os.environ.get("OLLAMA_MODEL", "llama3.1")
        self.base_url = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
        self.requests = DEPS.get("requests")
        self.available, self.http_mode = self._detect()

    def _detect(self) -> Tuple[bool, bool]:
        # HTTP check
        if self.requests is not None:
            try:
                r = self.requests.post(
                    f"{self.base_url}/api/chat",
                    json={"model": self.model, "messages": [{"role": "user", "content": "ping"}], "stream": False},
                    timeout=2.5,
                )
                if r.status_code == 200:
                    return True, True
            except Exception:
                pass

        # CLI check
        try:
            result = subprocess.run(["ollama", "list"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if result.returncode == 0:
                return True, False
        except Exception:
            pass

        return False, False

    def _extract_json_block(self, text: str) -> Optional[str]:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return None
        block = text[start:end+1].strip()
        block = block.strip("`")
        return block

    def generate_json(self, prompt: str) -> Optional[Dict[str, Any]]:
        raw = self.generate_text(prompt)
        if not raw:
            return None
        block = self._extract_json_block(raw)
        if not block:
            return None
        try:
            return json.loads(block)
        except Exception:
            return None

    def generate_text(self, prompt: str) -> str:
        if not self.available:
            return ""

        # HTTP
        if self.http_mode and self.requests is not None:
            try:
                r = self.requests.post(
                    f"{self.base_url}/api/chat",
                    json={"model": self.model, "messages": [{"role": "user", "content": prompt}], "stream": False},
                    timeout=300,
                )
                r.raise_for_status()
                data = r.json()
                if isinstance(data, dict):
                    if "message" in data and isinstance(data["message"], dict):
                        return data["message"].get("content", "") or ""
                    if "choices" in data and data["choices"]:
                        msg = data["choices"][0].get("message", {})
                        return msg.get("content", "") or ""
                    if "response" in data:
                        return str(data["response"])
            except Exception:
                pass

        # CLI fallback
        try:
            out = subprocess.check_output(["ollama", "run", self.model, prompt], stderr=subprocess.DEVNULL)
            return out.decode("utf-8", errors="ignore")
        except Exception:
            return ""

# ============================================================
# 8) Scoring + Recommendations (Human-friendly)
# ============================================================

def clamp(n: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, n))

def compute_local_scores(struct: Dict[str, Any], exp: Dict[str, Any], skills: Dict[str, Any],
                         grammar_errors: List[Dict[str, Any]], personal: Dict[str, Any], meta: Dict[str, Any]) -> Dict[str, Any]:
    """
    Returns local (non-AI) scoring breakdown out of 100.
    Designed to feel like online resume review apps.
    """
    # Sections (0-20)
    sections_found = struct.get("sections_found", [])
    sec_score = clamp((len(sections_found) / 5.0) * 20.0, 0, 20)

    # Contact (0-10)
    c = struct.get("contact", {})
    contact_score = 0.0
    contact_score += 4.0 if c.get("email") else 0.0
    contact_score += 4.0 if c.get("phone") else 0.0
    contact_score += 2.0 if c.get("linkedin") else 0.0
    contact_score = clamp(contact_score, 0, 10)

    # Bullet quality (0-25)
    strong_pct = float(struct.get("strong_bullet_ratio_pct", 0.0))
    quant_pct = float(struct.get("quantified_ratio_pct", 0.0))
    bullet_score = 0.0
    # Strong verbs: ideal 55%+
    bullet_score += clamp((strong_pct / 55.0) * 14.0, 0, 14)
    # Metrics: ideal 35%+
    bullet_score += clamp((quant_pct / 35.0) * 11.0, 0, 11)
    bullet_score = clamp(bullet_score, 0, 25)

    # Skills clarity (0-15)
    tech_count = len(skills.get("technical", []))
    soft_count = len(skills.get("soft", []))
    skills_score = 0.0
    skills_score += clamp((tech_count / 18.0) * 11.0, 0, 11)   # 18+ tech is “solid”
    skills_score += clamp((soft_count / 8.0) * 4.0, 0, 4)
    skills_score = clamp(skills_score, 0, 15)

    # Readability/grammar (0-15)
    # fewer errors -> higher score; we sample only first 2.2k chars, so keep gentle penalty
    err_count = len(grammar_errors)
    grammar_score = clamp(15.0 - (err_count * 1.1), 0, 15)

    # Formatting/ATS-friendly basics (0-15) - even though not ATS tool, it matters for readability
    fmt_score = 15.0
    if meta.get("is_scanned") or meta.get("ocr_used"):
        fmt_score -= 5.0
    if meta.get("table_count", 0) > 2:
        fmt_score -= 2.0
    if meta.get("image_count", 0) > 0:
        fmt_score -= 2.0
    rep_bad = (struct.get("repetition", {}) or {}).get("repetition_score_badness_0_100", 0) or 0
    if rep_bad >= 40:
        fmt_score -= 2.0
    fmt_score = clamp(fmt_score, 0, 15)

    # Personal info penalties (applied as negative)
    penalty = 0.0
    if personal.get("has_any"):
        penalty += 6.0
    if not c.get("linkedin"):
        penalty += 2.0

    local_total = sec_score + contact_score + bullet_score + skills_score + grammar_score + fmt_score - penalty
    local_total = clamp(local_total, 0, 100)

    return {
        "local_total_score_0_100": round(local_total, 1),
        "breakdown": {
            "sections_0_20": round(sec_score, 1),
            "contact_0_10": round(contact_score, 1),
            "bullet_quality_0_25": round(bullet_score, 1),
            "skills_0_15": round(skills_score, 1),
            "grammar_0_15": round(grammar_score, 1),
            "formatting_0_15": round(fmt_score, 1),
            "penalties": round(penalty, 1),
        }
    }

def build_recommendations(struct: Dict[str, Any], exp: Dict[str, Any], skills: Dict[str, Any],
                          personal: Dict[str, Any], meta: Dict[str, Any], grammar_errors: List[Dict[str, Any]],
                          target_role: str) -> Dict[str, List[str]]:
    """
    Returns recommendations grouped like online tools:
    - High Priority
    - Medium Priority
    - Nice to Have
    """
    high: List[str] = []
    med: List[str] = []
    nice: List[str] = []

    c = struct.get("contact", {})
    missing_sections = struct.get("missing_sections", [])

    # High priority: missing contact/sections
    if not c.get("email"):
        high.append("Add a professional email address in the header.")
    if not c.get("phone"):
        high.append("Add a reachable phone number in the header.")
    if not c.get("linkedin"):
        high.append("Add a LinkedIn URL (full link) in the header.")

    if missing_sections:
        # keep it short and human
        high.append("Add missing standard sections: " + ", ".join(sorted(missing_sections)) + ".")

    # Bullet quality
    if struct.get("bullet_count", 0) == 0:
        high.append("Use bullet points in Experience/Projects so recruiters can scan quickly.")
    else:
        if struct.get("strong_bullet_ratio_pct", 0) < 40:
            med.append("Rewrite weak bullets to start with action verbs (Led, Improved, Reduced, Delivered, Built, Automated).")
        if struct.get("quantified_ratio_pct", 0) < 30:
            high.append("Add measurable impact to more bullets (e.g., time saved, % improvement, volumes, SLA, scale).")
        if struct.get("filler_bullets", 0) > 0:
            med.append("Replace filler wording ('responsible for', 'worked on') with outcomes and ownership.")

    # Skills density
    if len(skills.get("technical", [])) < 10:
        med.append("Strengthen the Skills section with tools you truly used (platforms, systems, processes, methodologies).")
    if len(skills.get("soft", [])) < 5:
        nice.append("Make soft skills visible through bullets (stakeholders, mentoring, conflict resolution, leadership).")

    # Formatting signals
    if meta.get("ocr_used") or meta.get("is_scanned"):
        high.append("Resume appears scanned/OCR. Export as a real text PDF for better readability and parsing.")
    if meta.get("table_count", 0) > 2:
        med.append("Reduce heavy tables. Simple text layouts are easier to read and parse.")
    if meta.get("image_count", 0) > 0:
        med.append("Remove photos/icons where possible. They rarely help and can reduce clarity.")

    # Personal info
    if personal.get("has_any"):
        high.append("Remove unnecessary personal information (DOB/age, marital status, ID numbers, detailed address).")

    # Grammar
    if len(grammar_errors) >= 8:
        med.append("Fix grammar/style issues for clarity (tense consistency, punctuation, sentence fragments).")

    # Length guidance
    years = exp.get("estimated_years", 0) or 0
    pages = struct.get("estimated_pages", 1)
    if years <= 6 and pages >= 3:
        med.append("Reduce length: for your experience level, aim for 1–2 pages by removing repetition and older details.")
    if years >= 10 and pages == 1:
        nice.append("If you have 10+ years, ensure leadership impact is not overly compressed (2 pages is acceptable).")

    # Target role tailoring
    if target_role and target_role.strip():
        high.append(f"Tailor Summary + top Experience bullets to the target role: {target_role} (mirror responsibilities using truthful keywords).")

    # Deduplicate while preserving order
    def dedup(items: List[str]) -> List[str]:
        seen = set()
        out = []
        for x in items:
            if x not in seen:
                seen.add(x)
                out.append(x)
        return out

    return {
        "high_priority": dedup(high),
        "medium_priority": dedup(med),
        "nice_to_have": dedup(nice),
    }

# ============================================================
# 9) AI Prompt (clean, non-gibberish, score included)
# ============================================================

def build_ollama_prompt(resume_text: str, target_role: str, local_summary: Dict[str, Any]) -> str:
    """
    Prompt tuned for:
    - clean output
    - no vendor bias unless in resume
    - includes AI score
    - includes rewrites in a readable way
    """
    trimmed = resume_text[:7500]

    return f"""
You are an expert resume coach and hiring manager.

IMPORTANT OUTPUT RULES:
- Return ONLY valid JSON (no markdown, no code fences).
- Use plain text only. Avoid special symbols, emojis, or decorative characters.
- Do NOT mention specific products or vendors unless they appear in the resume text.
- Be practical: focus on what improves shortlisting.

Task:
Review this resume as a professional resume reviewer. Provide actionable feedback, rewrites, and a score.

Return JSON with EXACT schema:
{{
  "candidate_name": "",
  "role_archetype": "",
  "seniority_assessment": "",
  "score_0_100": 0,
  "score_breakdown": {{
    "impact_and_metrics_0_25": 0,
    "clarity_and_readability_0_20": 0,
    "structure_and_sections_0_20": 0,
    "skills_presentation_0_15": 0,
    "leadership_and_ownership_0_20": 0
  }},
  "one_paragraph_overview": "",
  "top_strengths": ["..."],
  "top_gaps": ["..."],
  "priority_fixes": ["..."],
  "summary_rewrite": "",
  "bullet_rewrites": [
    {{"before": "", "after": ""}}
  ],
  "best_fit_roles": ["..."],
  "tailoring_tips": ["..."]
}}

Scoring guidance:
- 0–50: Needs major improvement
- 51–75: Decent but improvable
- 76–90: Strong resume
- 91–100: Excellent resume

Target role (optional): "{target_role or "Not provided"}"

Local analysis summary (for context):
{json.dumps(local_summary, ensure_ascii=False)}

Resume text:
\"\"\"{trimmed}\"\"\"
""".strip()

# ============================================================
# 10) Main Profiler Engine
# ============================================================

class ResumeProfilerPro:
    def __init__(self, use_ai: bool = True, ollama_model: Optional[str] = None):
        self.nlp = NLPProcessor()
        self.grammar = GrammarChecker()
        self.structure = ResumeStructureAnalyzer(self.nlp.action_verbs, self.nlp.filler_phrases)
        self.personal = PersonalInfoAnalyzer()
        self.ollama = OllamaClient(model=ollama_model) if use_ai else None

    def analyze(self, resume_text: str, meta: Dict[str, Any], target_role: str) -> Dict[str, Any]:
        candidate_guess = self.nlp.extract_candidate_name(resume_text)
        exp = estimate_experience(resume_text)
        role_archetype_local = self.nlp.infer_role_archetype_local(resume_text)

        struct = self.structure.analyze(resume_text)
        skills = self.nlp.extract_skills(resume_text)
        keywords = self.nlp.extract_keywords(resume_text, top_n=35)
        grammar_errors = self.grammar.check(resume_text)
        personal = self.personal.analyze(resume_text)

        recs_grouped = build_recommendations(
            struct=struct, exp=exp, skills=skills, personal=personal, meta=meta,
            grammar_errors=grammar_errors, target_role=target_role
        )

        local_scores = compute_local_scores(
            struct=struct, exp=exp, skills={"technical": skills["technical"], "soft": skills["soft"]},
            grammar_errors=grammar_errors, personal=personal, meta=meta
        )

        # Minimal “local summary” for AI to stay aligned
        local_summary = {
            "candidate_name_guess": candidate_guess,
            "role_archetype_guess": role_archetype_local,
            "experience": exp,
            "structure": {
                "sections_found": struct.get("sections_found", []),
                "missing_sections": struct.get("missing_sections", []),
                "contact": struct.get("contact", {}),
                "bullet_count": struct.get("bullet_count", 0),
                "strong_bullet_ratio_pct": struct.get("strong_bullet_ratio_pct", 0),
                "quantified_ratio_pct": struct.get("quantified_ratio_pct", 0),
                "estimated_pages": struct.get("estimated_pages", 1),
            },
            "skills_counts": {"technical": len(skills["technical"]), "soft": len(skills["soft"])},
            "local_score": local_scores,
        }

        ai = {}
        used_ai = False
        if self.ollama is not None and self.ollama.available:
            used_ai = True
            prompt = build_ollama_prompt(resume_text, target_role, local_summary)
            ai = self.ollama.generate_json(prompt) or {}
            # If AI returns garbage, ai stays empty

        # Apply AI candidate name if good
        candidate_name = candidate_guess
        if ai.get("candidate_name") and isinstance(ai.get("candidate_name"), str):
            nm = ai["candidate_name"].strip()
            if len(nm.split()) >= 2:
                candidate_name = " ".join(w.capitalize() for w in nm.split())

        # AI score
        ai_score = None
        if isinstance(ai.get("score_0_100"), (int, float)):
            ai_score = float(ai.get("score_0_100"))

        # Final blended profile score:
        # - If AI available: 70% local + 30% AI (AI can be subjective)
        # - else: local only
        local_total = float(local_scores["local_total_score_0_100"])
        if ai_score is not None:
            final_score = round((0.70 * local_total) + (0.30 * clamp(ai_score, 0, 100)), 1)
        else:
            final_score = round(local_total, 1)

        # Make output friendly (avoid dumping dicts)
        results = {
            "meta": meta,
            "target_role": target_role,
            "generated_at": datetime.now().isoformat(),

            "profile": {
                "candidate_name": candidate_name,
                "role_archetype_local": role_archetype_local,
                "seniority_local": exp.get("seniority"),
                "estimated_years_experience": exp.get("estimated_years"),
                "estimated_pages": struct.get("estimated_pages", 1),
                "profile_score_0_100": final_score,
                "score_sources": {
                    "local_score_0_100": local_total,
                    "ollama_score_0_100": ai_score,
                    "blend_rule": "final = 70% local + 30% ollama (if ollama score exists), else local only"
                }
            },

            "score_breakdown_local": local_scores,
            "structure": struct,
            "experience": exp,
            "skills": {
                "technical": skills["technical"],
                "soft": skills["soft"],
                "by_category": skills["by_category"],
            },
            "top_keywords": [{"keyword": k, "count": v} for k, v in keywords],
            "personal_info_flags": personal,
            "grammar_sample": {"error_count": len(grammar_errors), "errors": grammar_errors[:8]},

            "recommendations": recs_grouped,

            "ollama": {
                "used": used_ai,
                "model": (self.ollama.model if (self.ollama is not None and self.ollama.available) else None),
                "ai_review": ai or {}
            }
        }

        # Merge AI priority fixes into recommendations (but keep clean + dedup)
        if ai and isinstance(ai.get("priority_fixes"), list):
            extra = [x for x in ai["priority_fixes"] if isinstance(x, str) and x.strip()]
            # add to high priority if not already present
            hp = results["recommendations"]["high_priority"]
            for x in extra[:8]:
                if x not in hp:
                    hp.append(x)

        return results

# ============================================================
# 11) Rendering: Console + TXT + PDF
# ============================================================

def sep_line(char: str = "=", width: int = 72) -> str:
    return char * width

def render_console(results: Dict[str, Any]) -> None:
    p = results["profile"]
    struct = results["structure"]
    exp = results["experience"]
    skills = results["skills"]
    recs = results["recommendations"]
    ai = (results.get("ollama", {}) or {}).get("ai_review", {}) or {}

    score = p["profile_score_0_100"]
    score_color = COLORS["G"] if score >= 80 else COLORS["Y"] if score >= 60 else COLORS["R"]

    print(sep_line("=", 78))
    print(f"{COLORS['H']}RESUME PROFILER PRO v{VERSION}{COLORS['E']}")
    print(sep_line("=", 78))
    print(f"{COLORS['B']}Candidate:{COLORS['E']} {p['candidate_name']}")
    print(f"{COLORS['B']}Profile Score:{COLORS['E']} {score_color}{score}/100{COLORS['E']}  "
          f"(Local {p['score_sources']['local_score_0_100']}/100"
          + (f", Ollama {p['score_sources']['ollama_score_0_100']}/100" if p['score_sources']['ollama_score_0_100'] is not None else ", Ollama not used")
          + ")")

    print(sep_line("-", 78))
    print(f"{COLORS['B']}Snapshot{COLORS['E']}")
    print(f"- Role archetype (local): {p['role_archetype_local']}")
    print(f"- Seniority (local): {p['seniority_local']}, Experience ~{p['estimated_years_experience']} years")
    print(f"- Length estimate: {p['estimated_pages']} page(s), {struct.get('word_count', 0)} words")
    c = struct.get("contact", {})
    print(f"- Contact detected: Email={c.get('email')} Phone={c.get('phone')} LinkedIn={c.get('linkedin')}")

    print(sep_line("-", 78))
    print(f"{COLORS['B']}Key Checks{COLORS['E']}")
    found = struct.get("sections_found", [])
    missing = struct.get("missing_sections", [])
    print(f"- Sections found: {', '.join(found) if found else 'None'}")
    if missing:
        print(f"- Missing sections: {', '.join(missing)}")
    print(f"- Bullets: total={struct.get('bullet_count',0)}, strong={struct.get('strong_bullets',0)} ({struct.get('strong_bullet_ratio_pct',0)}%), "
          f"with-metrics={struct.get('quantified_bullets',0)} ({struct.get('quantified_ratio_pct',0)}%)")

    tech_count = len(skills.get("technical", []))
    soft_count = len(skills.get("soft", []))
    print(f"- Skills detected: technical={tech_count}, soft={soft_count}")

    personal = results.get("personal_info_flags", {})
    photo = results.get("meta", {}).get("image_count", 0) or 0
    if personal.get("has_any") or photo > 0:
        print(sep_line("-", 78))
        print(f"{COLORS['B']}Potential Red Flags{COLORS['E']}")
        if photo > 0:
            print(f"- Images detected in file: {photo} (recommend removing photos/icons for clarity)")
        flags = (personal.get("flags") or {})
        for k, lines in flags.items():
            if lines:
                sample = sanitize_for_output(lines[0])[:90]
                print(f"- {k}: example: {sample}")

    print(sep_line("-", 78))
    print(f"{COLORS['B']}Recommendations (Prioritized){COLORS['E']}")
    if recs["high_priority"]:
        print("HIGH PRIORITY:")
        for i, x in enumerate(recs["high_priority"][:8], 1):
            print(f"  {i}. {x}")
    if recs["medium_priority"]:
        print("\nMEDIUM PRIORITY:")
        for i, x in enumerate(recs["medium_priority"][:8], 1):
            print(f"  {i}. {x}")
    if recs["nice_to_have"]:
        print("\nNICE TO HAVE:")
        for i, x in enumerate(recs["nice_to_have"][:6], 1):
            print(f"  {i}. {x}")

    if results.get("ollama", {}).get("used") and ai:
        print(sep_line("-", 78))
        print(f"{COLORS['B']}AI Review (Ollama){COLORS['E']}")
        if ai.get("one_paragraph_overview"):
            print(f"- Overview: {sanitize_for_output(ai['one_paragraph_overview'])}")
        if ai.get("role_archetype"):
            print(f"- Role archetype (AI): {sanitize_for_output(ai.get('role_archetype',''))}")
        if ai.get("seniority_assessment"):
            print(f"- Seniority (AI): {sanitize_for_output(ai.get('seniority_assessment',''))}")
        if ai.get("score_0_100") is not None:
            print(f"- AI score: {ai.get('score_0_100')}/100")

        strengths = ai.get("top_strengths") or []
        gaps = ai.get("top_gaps") or []
        if strengths:
            print("\nTop strengths:")
            for s in strengths[:6]:
                print(f"  - {sanitize_for_output(s)}")
        if gaps:
            print("\nTop gaps:")
            for g in gaps[:6]:
                print(f"  - {sanitize_for_output(g)}")

    print(sep_line("=", 78))
    print()

def render_text_report(results: Dict[str, Any]) -> str:
    """
    A clean shareable text report (no gibberish, minimal formatting).
    """
    p = results["profile"]
    struct = results["structure"]
    exp = results["experience"]
    skills = results["skills"]
    recs = results["recommendations"]
    ai = (results.get("ollama", {}) or {}).get("ai_review", {}) or {}
    meta = results.get("meta", {}) or {}

    lines: List[str] = []
    lines.append(sep_line("=", 78))
    lines.append(f"RESUME PROFILER PRO v{VERSION}")
    lines.append(sep_line("=", 78))
    lines.append(f"Candidate: {p['candidate_name']}")
    lines.append(f"Profile Score: {p['profile_score_0_100']}/100 (Local {p['score_sources']['local_score_0_100']}/100"
                 + (f", Ollama {p['score_sources']['ollama_score_0_100']}/100" if p['score_sources']['ollama_score_0_100'] is not None else ", Ollama not used")
                 + ")")
    lines.append("")
    lines.append("SNAPSHOT")
    lines.append(sep_line("-", 78))
    lines.append(f"Role archetype (local): {p['role_archetype_local']}")
    lines.append(f"Seniority (local): {exp.get('seniority')} | Experience ~{exp.get('estimated_years')} years")
    lines.append(f"Length estimate: {struct.get('estimated_pages', 1)} page(s) | Words: {struct.get('word_count', 0)}")
    c = struct.get("contact", {})
    lines.append(f"Contact detected: Email={c.get('email')} Phone={c.get('phone')} LinkedIn={c.get('linkedin')}")
    lines.append("")

    lines.append("KEY CHECKS")
    lines.append(sep_line("-", 78))
    found = struct.get("sections_found", [])
    missing = struct.get("missing_sections", [])
    lines.append(f"Sections found: {', '.join(found) if found else 'None'}")
    if missing:
        lines.append(f"Missing sections: {', '.join(missing)}")
    lines.append(f"Bullets: total={struct.get('bullet_count',0)}, strong={struct.get('strong_bullets',0)} ({struct.get('strong_bullet_ratio_pct',0)}%), "
                 f"with-metrics={struct.get('quantified_bullets',0)} ({struct.get('quantified_ratio_pct',0)}%)")
    lines.append(f"Skills: technical={len(skills.get('technical', []))}, soft={len(skills.get('soft', []))}")
    lines.append("")

    # Red flags
    personal = results.get("personal_info_flags", {})
    photo = meta.get("image_count", 0) or 0
    if personal.get("has_any") or photo > 0:
        lines.append("POTENTIAL RED FLAGS")
        lines.append(sep_line("-", 78))
        if photo > 0:
            lines.append(f"Images detected in file: {photo} (recommend removing photos/icons for clarity)")
        flags = (personal.get("flags") or {})
        for k, arr in flags.items():
            if arr:
                lines.append(f"{k}: example: {sanitize_for_output(arr[0])[:120]}")
        lines.append("")

    # Recommendations
    lines.append("RECOMMENDATIONS (PRIORITIZED)")
    lines.append(sep_line("-", 78))
    def add_group(title: str, items: List[str], limit: int):
        if items:
            lines.append(title + ":")
            for i, x in enumerate(items[:limit], 1):
                lines.append(f"  {i}. {sanitize_for_output(x)}")
            lines.append("")
    add_group("HIGH PRIORITY", recs.get("high_priority", []), 10)
    add_group("MEDIUM PRIORITY", recs.get("medium_priority", []), 10)
    add_group("NICE TO HAVE", recs.get("nice_to_have", []), 8)

    # AI block
    if results.get("ollama", {}).get("used") and ai:
        lines.append("AI REVIEW (OLLAMA)")
        lines.append(sep_line("-", 78))
        if ai.get("one_paragraph_overview"):
            lines.append("Overview: " + sanitize_for_output(ai["one_paragraph_overview"]))
        if ai.get("score_0_100") is not None:
            lines.append(f"AI score: {ai.get('score_0_100')}/100")
        if ai.get("role_archetype"):
            lines.append("Role archetype (AI): " + sanitize_for_output(ai["role_archetype"]))
        if ai.get("seniority_assessment"):
            lines.append("Seniority (AI): " + sanitize_for_output(ai["seniority_assessment"]))
        lines.append("")
        if ai.get("top_strengths"):
            lines.append("Top strengths:")
            for s in (ai.get("top_strengths") or [])[:8]:
                lines.append("  - " + sanitize_for_output(str(s)))
            lines.append("")
        if ai.get("top_gaps"):
            lines.append("Top gaps:")
            for g in (ai.get("top_gaps") or [])[:8]:
                lines.append("  - " + sanitize_for_output(str(g)))
            lines.append("")
        if ai.get("summary_rewrite"):
            lines.append("Suggested summary rewrite:")
            lines.append(sanitize_for_output(ai["summary_rewrite"]))
            lines.append("")
        if ai.get("bullet_rewrites"):
            lines.append("Bullet rewrites (samples):")
            for br in (ai.get("bullet_rewrites") or [])[:6]:
                if isinstance(br, dict):
                    before = sanitize_for_output(br.get("before",""))
                    after = sanitize_for_output(br.get("after",""))
                    if before and after:
                        lines.append("  Before: " + before)
                        lines.append("  After : " + after)
                        lines.append("")
        if ai.get("tailoring_tips"):
            lines.append("Tailoring tips:")
            for t in (ai.get("tailoring_tips") or [])[:10]:
                lines.append("  - " + sanitize_for_output(str(t)))
            lines.append("")

    lines.append(sep_line("=", 78))
    return "\n".join(lines)

def generate_pdf(results: Dict[str, Any], filename: str) -> None:
    rl = DEPS["reportlab"]
    if not rl:
        print("PDF generation skipped (reportlab missing).")
        return

    p = results["profile"]
    struct = results["structure"]
    exp = results["experience"]
    skills = results["skills"]
    recs = results["recommendations"]
    meta = results.get("meta", {}) or {}
    ai = (results.get("ollama", {}) or {}).get("ai_review", {}) or {}
    used_ai = results.get("ollama", {}).get("used", False)

    doc = rl["SimpleDocTemplate"](
        filename,
        pagesize=rl["A4"],
        rightMargin=18 * rl["mm"],
        leftMargin=18 * rl["mm"],
        topMargin=18 * rl["mm"],
        bottomMargin=18 * rl["mm"],
    )
    styles = rl["styles"]

    title = rl["ParagraphStyle"](
        "Title",
        parent=styles["Heading1"],
        fontSize=18,
        spaceAfter=10,
    )
    h2 = rl["ParagraphStyle"](
        "H2",
        parent=styles["Heading2"],
        fontSize=12,
        spaceBefore=10,
        spaceAfter=6,
    )
    normal = styles["Normal"]

    def P(txt: str) -> Any:
        return rl["Paragraph"](sanitize_for_output(txt), normal)

    story: List[Any] = []

    story.append(rl["Paragraph"]("Resume Profiler Pro Report", title))
    story.append(P(f"<b>Candidate:</b> {p['candidate_name']}"))
    story.append(P(f"<b>Generated:</b> {datetime.now().strftime('%Y-%m-%d %H:%M')}"))
    if results.get("target_role"):
        story.append(P(f"<b>Target role:</b> {sanitize_for_output(results['target_role'])}"))
    story.append(rl["Spacer"](1, 8))

    # Score card
    story.append(rl["Paragraph"]("Profile Score", h2))
    story.append(P(f"<b>Overall profile score:</b> {p['profile_score_0_100']}/100"))
    story.append(P(f"Local score: {p['score_sources']['local_score_0_100']}/100"
                   + (f" | Ollama score: {p['score_sources']['ollama_score_0_100']}/100" if p['score_sources']['ollama_score_0_100'] is not None else " | Ollama: not used")))
    story.append(rl["Spacer"](1, 6))

    # Local breakdown table
    bd = (results.get("score_breakdown_local") or {}).get("breakdown", {}) or {}
    table_data = [
        ["Category", "Score"],
        ["Sections", str(bd.get("sections_0_20", ""))],
        ["Contact", str(bd.get("contact_0_10", ""))],
        ["Bullet quality", str(bd.get("bullet_quality_0_25", ""))],
        ["Skills", str(bd.get("skills_0_15", ""))],
        ["Grammar", str(bd.get("grammar_0_15", ""))],
        ["Formatting", str(bd.get("formatting_0_15", ""))],
        ["Penalties", str(bd.get("penalties", ""))],
    ]
    t = rl["Table"](table_data, colWidths=[90 * rl["mm"], 35 * rl["mm"]])
    t.setStyle(rl["TableStyle"]([
        ("BACKGROUND", (0, 0), (-1, 0), rl["colors"].HexColor("#EFEFEF")),
        ("GRID", (0, 0), (-1, -1), 0.5, rl["colors"].grey),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 6),
        ("TOPPADDING", (0, 0), (-1, 0), 6),
    ]))
    story.append(t)
    story.append(rl["Spacer"](1, 10))

    # Snapshot
    story.append(rl["Paragraph"]("Snapshot", h2))
    story.append(P(f"Role archetype (local): {sanitize_for_output(p['role_archetype_local'])}"))
    story.append(P(f"Seniority (local): {sanitize_for_output(str(exp.get('seniority')))} | Experience ~{exp.get('estimated_years')} years"))
    story.append(P(f"Length estimate: {struct.get('estimated_pages', 1)} page(s) | Words: {struct.get('word_count', 0)}"))
    c = struct.get("contact", {})
    story.append(P(f"Contact detected: Email={c.get('email')} | Phone={c.get('phone')} | LinkedIn={c.get('linkedin')}"))
    story.append(rl["Spacer"](1, 6))

    # Structure/bullets
    story.append(rl["Paragraph"]("Structure and Bullet Quality", h2))
    found = struct.get("sections_found", [])
    miss = struct.get("missing_sections", [])
    story.append(P("Sections found: " + (", ".join(found) if found else "None")))
    if miss:
        story.append(P("Missing sections: " + ", ".join(miss)))
    story.append(P(f"Bullets: total={struct.get('bullet_count',0)} | strong={struct.get('strong_bullets',0)} ({struct.get('strong_bullet_ratio_pct',0)}%) "
                   f"| with-metrics={struct.get('quantified_bullets',0)} ({struct.get('quantified_ratio_pct',0)}%)"))

    weak = struct.get("weak_bullets_preview") or []
    if weak:
        story.append(rl["Spacer"](1, 4))
        story.append(P("<b>Weak bullet examples:</b>"))
        for w in weak[:6]:
            story.append(P("- " + sanitize_for_output(w)))
    filler = struct.get("filler_bullets_preview") or []
    if filler:
        story.append(rl["Spacer"](1, 4))
        story.append(P("<b>Filler bullet examples:</b>"))
        for f in filler[:6]:
            story.append(P("- " + sanitize_for_output(f)))

    story.append(rl["Spacer"](1, 10))

    # Skills
    story.append(rl["Paragraph"]("Skills Detected", h2))
    tech = skills.get("technical", []) or []
    soft = skills.get("soft", []) or []
    story.append(P("<b>Technical:</b> " + (", ".join(tech[:35]) if tech else "None detected")))
    story.append(P("<b>Soft:</b> " + (", ".join(soft[:25]) if soft else "None detected")))
    story.append(rl["Spacer"](1, 10))

    # Red flags
    personal = results.get("personal_info_flags", {}) or {}
    img_count = meta.get("image_count", 0) or 0
    if personal.get("has_any") or img_count > 0:
        story.append(rl["Paragraph"]("Potential Red Flags", h2))
        if img_count > 0:
            story.append(P(f"Images detected in file: {img_count} (recommend removing photos/icons for clarity)."))
        flags = personal.get("flags", {}) or {}
        for k, arr in flags.items():
            if arr:
                story.append(P(f"{k}: example: {sanitize_for_output(arr[0])[:140]}"))
        story.append(rl["Spacer"](1, 8))

    # Recommendations
    story.append(rl["Paragraph"]("Recommendations (Prioritized)", h2))
    def add_group(title_txt: str, items: List[str], limit: int):
        if not items:
            return
        story.append(P(f"<b>{title_txt}</b>"))
        for x in items[:limit]:
            story.append(P("- " + sanitize_for_output(x)))
        story.append(rl["Spacer"](1, 6))

    add_group("High priority", recs.get("high_priority", []), 12)
    add_group("Medium priority", recs.get("medium_priority", []), 12)
    add_group("Nice to have", recs.get("nice_to_have", []), 10)

    # AI section
    if used_ai and ai:
        story.append(rl["Paragraph"]("AI Review (Ollama)", h2))
        if ai.get("one_paragraph_overview"):
            story.append(P("<b>Overview:</b> " + sanitize_for_output(ai["one_paragraph_overview"])))
        if ai.get("score_0_100") is not None:
            story.append(P(f"<b>AI score:</b> {ai.get('score_0_100')}/100"))
        if ai.get("role_archetype"):
            story.append(P("<b>Role archetype (AI):</b> " + sanitize_for_output(ai.get("role_archetype",""))))
        if ai.get("seniority_assessment"):
            story.append(P("<b>Seniority (AI):</b> " + sanitize_for_output(ai.get("seniority_assessment",""))))

        strengths = ai.get("top_strengths") or []
        gaps = ai.get("top_gaps") or []
        if strengths:
            story.append(rl["Spacer"](1, 6))
            story.append(P("<b>Top strengths:</b>"))
            for s in strengths[:10]:
                story.append(P("- " + sanitize_for_output(str(s))))
        if gaps:
            story.append(rl["Spacer"](1, 6))
            story.append(P("<b>Top gaps:</b>"))
            for g in gaps[:10]:
                story.append(P("- " + sanitize_for_output(str(g))))

        if ai.get("summary_rewrite"):
            story.append(rl["Spacer"](1, 8))
            story.append(P("<b>Suggested summary rewrite:</b>"))
            story.append(P(sanitize_for_output(ai["summary_rewrite"])))

        bullet_rewrites = ai.get("bullet_rewrites") or []
        if bullet_rewrites:
            story.append(rl["Spacer"](1, 8))
            story.append(P("<b>Bullet rewrites (samples):</b>"))
            for br in bullet_rewrites[:6]:
                if isinstance(br, dict):
                    before = sanitize_for_output(br.get("before",""))
                    after = sanitize_for_output(br.get("after",""))
                    if before and after:
                        story.append(P("<b>Before:</b> " + before))
                        story.append(P("<b>After:</b> " + after))
                        story.append(rl["Spacer"](1, 4))

        tips = ai.get("tailoring_tips") or []
        if tips:
            story.append(rl["Spacer"](1, 6))
            story.append(P("<b>Tailoring tips:</b>"))
            for t_ in tips[:12]:
                story.append(P("- " + sanitize_for_output(str(t_))))

    # Decorate pages (simple border + footer)
    def decorate(canvas, doc_):
        canvas.saveState()
        width, height = rl["A4"]
        margin = 12 * rl["mm"]
        canvas.setStrokeColor(rl["colors"].HexColor("#C9C9C9"))
        canvas.setLineWidth(1.0)
        canvas.rect(margin/2, margin/2, width - margin, height - margin)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(rl["colors"].HexColor("#666666"))
        canvas.drawCentredString(width/2, margin/3, "created by axein.in")
        canvas.restoreState()

    doc.build(story, onFirstPage=decorate, onLaterPages=decorate)

# ============================================================
# 12) CLI helpers
# ============================================================

def find_resume_file() -> Optional[str]:
    for f in os.listdir("."):
        low = f.lower()
        if low.endswith((".pdf", ".docx", ".txt")) and ("resume" in low or "cv" in low):
            return f
    return None

def main() -> None:
    parser = argparse.ArgumentParser(description="Resume Profiler Pro (AI + Deep Scan) – NO ATS, NO JD")
    parser.add_argument("resume", nargs="?", help="Path to resume file (pdf/docx/txt). If omitted, auto-detects.")
    parser.add_argument("--target-role", default="", help="Optional target role to tailor advice (e.g., Support Manager, TAM)")
    parser.add_argument("--no-ai", action="store_true", help="Disable Ollama AI review.")
    parser.add_argument("--ollama-model", default=None, help="Ollama model name (default: env OLLAMA_MODEL or 'llama3.1')")
    args = parser.parse_args()

    print(f"{COLORS['H']}Resume Profiler Pro v{VERSION}{COLORS['E']}")

    resume_path = args.resume or find_resume_file()
    if not resume_path:
        print(f"{COLORS['R']}ERROR: Could not find a resume file. Provide one like:{COLORS['E']}")
        print("  python3 resume_profiler_pro.py Resume.pdf")
        sys.exit(1)

    reader = DocumentReader()
    with Spinner("Reading resume..."):
        resume_text = reader.read(resume_path)

    if not resume_text or len(resume_text.strip()) < 50:
        print(f"{COLORS['R']}ERROR: Could not extract meaningful text from resume.{COLORS['E']}")
        print("Tip: If it's a scanned PDF, install OCR deps (pdf2image + tesseract) or export as text PDF.")
        sys.exit(1)

    profiler = ResumeProfilerPro(use_ai=not args.no_ai, ollama_model=args.ollama_model)
    used_ai = profiler.ollama is not None and profiler.ollama.available

    if not args.no_ai and not used_ai:
        print(f"{COLORS['Y']}Note: Ollama not detected/running. Proceeding with local analysis only.{COLORS['E']}")
        print("If you want AI review: keep `ollama serve` running in another terminal, then re-run this script.\n")

    with Spinner("Analyzing resume (structured review + scoring)..."):
        results = profiler.analyze(resume_text, reader.meta, target_role=args.target_role)

    # Console
    render_console(results)

    # Save files
    name = safe_filename(results["profile"]["candidate_name"])
    json_file = f"{name}_Resume_Profile_Report.json"
    pdf_file = f"{name}_Resume_Profile_Report.pdf"
    txt_file = f"{name}_Resume_Profile_Report.txt"

    # JSON (keep full structure for debugging and integrations)
    with open(json_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # TXT (human-friendly)
    with open(txt_file, "w", encoding="utf-8") as f:
        f.write(render_text_report(results))

    # PDF (human-friendly)
    generate_pdf(results, pdf_file)

    print(f"{COLORS['G']}Saved:{COLORS['E']} {json_file}")
    print(f"{COLORS['G']}Saved:{COLORS['E']} {txt_file}")
    print(f"{COLORS['G']}Saved:{COLORS['E']} {pdf_file}")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nExiting...")
    except Exception as e:
        print(f"{COLORS['R']}Critical error: {e}{COLORS['E']}")
