# Tender LLM Pipeline

An end-to-end, configuration-driven AI pipeline for automated acquisition, deterministic pre-filtering, semantic LLM assessment, and structured Bid/No-Bid decision memos for public construction tenders — designed for small and medium-sized enterprises (SMEs).

## Problem & Objective

Public construction procurement in Germany and the EU generates hundreds of new tender notices every business day across heterogeneous portals (EU-wide **TED** and national **oeffentlichevergabe.de**). While large contractors maintain dedicated bidding departments, SMEs often rely on manual keyword searches that produce high false-positive rates and bury critical K.O. criteria (geographic radius, deadlines, certifications, scope limits) inside multi-page PDF specifications.

This project implements a **generic, profile-driven four-stage pipeline** (developed under the Design Science Research methodology) that:
1. Decouples all company-specific criteria (trade/CPV codes, operating radius, blacklist terms, certifications, K.O. criteria) into interchangeable JSON profiles (`config/`).
2. Combines a fast deterministic filtering funnel with **lazy PDF extraction** and **model-agnostic LLM evaluation** (comparing commercial closed-source APIs against local open-source models and classical/embedding baselines).
3. Outputs grounded, audit-ready Bid/No-Bid decision memos with full token, latency, and cost telemetry.

## Architecture Overview

```text
Stage 1: Modular Data Acquisition (src/ingestion/, src/storage/)
  ├── TED Search API v3 (EU-wide open data, JSON)
  ├── oeffentlichevergabe.de (German OCDS ZIP exports, strict open-tender filter)
  └── Canonical normalization (TenderNotice) + SQLite persistence
        │
        ▼
Stage 2A: Deterministic Rule Filter & Baseline 1 (src/filtering/rule_filter.py)
  ├── Independent 4-rule evaluation: Deadline, CPV prefix, Blacklist, Geo-Radius
  ├── Offline German NUTS-1/NUTS-2 centroids + persistent Nominatim cache + PLZ regex fallback
  └── Eliminates ~95% of irrelevant/out-of-radius notices in < 0.5 ms/tender (warm cache)
        │
        ▼  (only for passed == True candidates)
Stage 2B: Hybrid Lazy-PDF Extraction (src/ingestion/pdf_extractor.py)
  ├── Local-first PDF lookup (data/pdfs/<tender_id>/) + open online PDF download
  └── PyMuPDF text extraction with magic-byte validation, login-wall detection & context cap
        │
        ▼
Stage 3: Semantic Baselines & Model-Agnostic LLM Scoring (src/baselines/, src/scoring/)
  ├── Embedding Baseline (sentence-transformers + cosine similarity + F1 threshold calibration)
  ├── Closed-Source Provider: Google Gemini API (google-genai, Structured Outputs)
  ├── Open-Source Provider: Local Ollama (e.g. qwen2.5:7b, JSON-schema constrained, 100% local)
  └── Strict faithfulness prompt with date & deterministic distance grounding
        │
        ▼
Stage 4: Bid/No-Bid Decision Memo Generator (src/output/memo_generator.py)
  ├── Deterministic traffic-light logic: BID / PRÜFEN / NO-BID
  └── Generates per-tender Markdown memos, prioritized summary_report.md & batch_decisions.json
```

## Tech Stack

- **Language & Validation:** Python 3.12, Pydantic v2 (strict schemas & structured LLM outputs)
- **Data Acquisition & Storage:** `requests`, `sqlite3`, `pymupdf` (PDF parsing)
- **Geospatial Filtering:** `geopy` (geodesic distance, Nominatim + persistent JSON cache, German NUTS lookup)
- **Embeddings & Baselines:** `sentence-transformers`, `scikit-learn`, `numpy`, `pandas`
- **LLM Providers:** `google-genai` (Gemini API), `ollama` (local open-source inference)

## Project Structure

```text
.
├── config/                  # Interchangeable company profile JSON configurations
├── src/
│   ├── models/              # Pydantic models (CompanyProfile, TenderNotice, ScoringResult)
│   ├── ingestion/           # TED client, oeffentlichevergabe.de client, normalizer, Lazy-PDF extractor
│   ├── storage/             # SQLite persistence layer (TenderDatabase)
│   ├── filtering/           # Deterministic 4-rule filter & geo-radius funnel (rule_filter.py)
│   ├── baselines/           # Multilingual embedding baseline (embedding_baseline.py)
│   ├── scoring/             # Model-agnostic LLMScorer (GeminiProvider & OllamaProvider)
│   └── output/              # Bid/No-Bid Markdown/JSON memo generator (memo_generator.py)
├── .env.example             # Environment variable template
├── .gitignore
└── requirements.txt
```

## Setup & Usage

### 1. Create a virtual environment and install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure environment variables

```bash
cp .env.example .env
# Add your GEMINI_API_KEY to .env (only needed for GeminiProvider)
```

For local open-source inference via Ollama:

```bash
ollama pull qwen2.5:7b
```

### 3. Run a quick pipeline check

```python
from pathlib import Path
from src.models.company_profile import CompanyProfile
from src.ingestion.ted_client import TedClient
from src.ingestion.normalizer import normalize_ted_notice
from src.filtering.rule_filter import RuleBasedFilter
from src.scoring.llm_scorer import GeminiProvider, LLMScorer
from src.output.memo_generator import MemoGenerator

profile = CompanyProfile.from_json_file("config/company_profile_elektro.json")

# Stage 1: Fetch & normalize recent TED notices
raw = TedClient().search_notices(profile, limit=5, days_back=30)
tenders = [normalize_ted_notice(n) for n in raw.get("notices", [])]

# Stage 2A: Deterministic rule filter
rule_filter = RuleBasedFilter(profile=profile)
rule_results = {r.tender_id: r for r in rule_filter.evaluate_batch(tenders)}

# Stage 3 & 4: Score and generate Bid/No-Bid memos
scorer = LLMScorer(profile=profile, provider=GeminiProvider())
items = [
    (t, rule_results[t.tender_id], scorer.score_tender(t, distance_km=rule_results[t.tender_id].distance_km), "Nur Bekanntmachungsmetadaten")
    for t in tenders
]
MemoGenerator().generate_batch_report(items, output_dir=Path("outputs/memos"))
```

## License

This repository is published as a portfolio and research prototype. Public tender metadata is sourced from official open-data APIs (EU TED and German `oeffentlichevergabe.de`).
