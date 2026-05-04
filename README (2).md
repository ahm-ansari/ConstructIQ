# 🏗️ ConstructIQ – AI-Powered Construction Data Platform

> **Transform unstructured construction documents into a searchable, structured, and intelligent knowledge base.**

---

## Table of Contents

1. [Architecture Overview](#architecture-overview)
2. [Project Structure](#project-structure)
3. [Quick Start](#quick-start)
4. [Installation](#installation)
5. [Configuration](#configuration)
6. [Running the Platform](#running-the-platform)
7. [CLI Reference](#cli-reference)
8. [API Reference](#api-reference)
9. [Example Workflow](#example-workflow)
10. [Database Schema](#database-schema)
11. [AI Classification Engine](#ai-classification-engine)
12. [Search Engine](#search-engine)
13. [RBAC & Security](#rbac--security)
14. [Version Control](#version-control)
15. [Testing](#testing)
16. [Deployment](#deployment)

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                    ConstructIQ Platform                         │
├────────────┬────────────┬──────────────┬────────────────────────┤
│  Streamlit │  FastAPI   │  CLI Tools   │  Batch Ingestion       │
│  Dashboard │  REST API  │  scripts/    │  (cron / manual)       │
└─────┬──────┴──────┬─────┴──────┬───────┴────────────┬───────────┘
      │             │             │                    │
      └─────────────┴──────┬──────┴────────────────────┘
                           │
         ┌─────────────────▼──────────────────────┐
         │           Service Layer                │
         │  ┌──────────┐  ┌──────────────────┐   │
         │  │Ingestion │  │  AI Classifier   │   │
         │  │ Engine   │  │ Rule+ML Ensemble │   │
         │  └──────────┘  └──────────────────┘   │
         │  ┌──────────┐  ┌──────────────────┐   │
         │  │Metadata  │  │ Version Control  │   │
         │  │ Manager  │  │   (FileVersion)  │   │
         │  └──────────┘  └──────────────────┘   │
         │  ┌──────────┐  ┌──────────────────┐   │
         │  │  Search  │  │   RBAC System    │   │
         │  │ (Whoosh) │  │   (JWT + Roles)  │   │
         │  └──────────┘  └──────────────────┘   │
         └──────────────────────┬─────────────────┘
                                │
         ┌──────────────────────▼─────────────────┐
         │           Data Layer                   │
         │  SQLite / PostgreSQL  │  DataLake FS   │
         │  (SQLAlchemy ORM)     │  (structured)  │
         └────────────────────────────────────────┘
```

### DataLake Folder Structure

```
data/lake/
  Residential/
    SkyVista_Phase2/
      Civil/
        Drawings/
          Planning/
            v1/  foundation_plan.pdf
            v2/  foundation_plan_revised.pdf
          Execution/
            v1/  gfc_foundation.pdf
        Reports/
          Execution/
            v1/  site_inspection_wk12.pdf
      Electrical/
        Drawings/
          v1/  mdb_layout_l3.pdf
      HVAC/
        Specifications/
          v1/  ahu_schedule.xlsx
  Commercial/
    TechPark_IT/
      ...
```

---

## Project Structure

```
constructiq/
├── constructiq/                    # Main Python package
│   ├── core/
│   │   ├── settings.py             # Typed config loader (YAML + env vars)
│   │   ├── logger.py               # Structured JSON + coloured console logging
│   │   └── models.py               # SQLAlchemy ORM schema (all tables)
│   │
│   ├── ingestion/
│   │   └── ingestion_engine.py     # Scan, hash, extract text, OCR
│   │
│   ├── ai/
│   │   └── ai_classifier.py        # Rule + ML + Ensemble classifiers, NLP
│   │
│   ├── storage/
│   │   ├── metadata_manager.py     # Place files, version, tag, audit
│   │   └── version_control.py      # VersionController façade, diff, rollback
│   │
│   ├── search/
│   │   └── search_engine.py        # Whoosh + FAISS (semantic) + Hybrid
│   │
│   ├── api/
│   │   ├── rbac_system.py          # JWT auth, permissions, UserService
│   │   └── api_service.py          # FastAPI app with all routers
│   │
│   └── dashboard/
│       └── dashboard_app.py        # Streamlit interactive dashboard
│
├── config/
│   └── settings.yaml               # Master configuration (classification rules)
│
├── scripts/
│   └── cli.py                      # CLI: seed / ingest / train / stats …
│
├── tests/
│   └── test_constructiq.py         # Comprehensive test suite
│
├── data/
│   ├── input/                      # Drop files here for ingestion
│   └── lake/                       # Structured DataLake (auto-created)
│
├── logs/                           # Rotating JSON + console logs
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## Quick Start

```bash
# 1. Clone / extract the project
cd constructiq

# 2. Create virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Seed the database with admin user
python scripts/cli.py seed

# 5. Generate sample construction files
python scripts/cli.py generate-sample-data

# 6. Ingest the sample files
python scripts/cli.py ingest --source ./data/input --project "Demo Project" --project-type Residential

# 7. Start the API server
uvicorn constructiq.api.api_service:app --host 0.0.0.0 --port 8000

# 8. Start the dashboard (new terminal)
streamlit run constructiq/dashboard/dashboard_app.py

# 9. Open browser
# Dashboard: http://localhost:8501
# API Docs:  http://localhost:8000/docs
# Login:     admin / Admin@1234
```

---

## Installation

### Prerequisites

| Requirement        | Version   | Notes                         |
|--------------------|-----------|-------------------------------|
| Python             | ≥ 3.10    | Required                      |
| Tesseract OCR      | ≥ 5.0     | Optional, for scanned PDFs    |
| PostgreSQL         | ≥ 14      | Optional, SQLite is default   |

### Install Tesseract (OCR)

```bash
# Ubuntu / Debian
sudo apt-get install tesseract-ocr

# macOS
brew install tesseract

# Windows
# Download installer from: https://github.com/UB-Mannheim/tesseract/wiki
# Add to PATH and set in config: ocr.tesseract_cmd
```

### Install Python Dependencies

```bash
pip install -r requirements.txt

# Optional: Enable semantic search (FAISS)
pip install faiss-cpu sentence-transformers numpy

# Optional: PostgreSQL support
pip install psycopg2-binary
```

---

## Configuration

All configuration lives in `config/settings.yaml`.  
Override any value with an environment variable using double-underscore notation:

```bash
# Examples
export CONSTRUCTIQ__APP__SECRET_KEY="your-secret-key-here"
export CONSTRUCTIQ__DATABASE__URL="postgresql+psycopg2://user:pass@localhost/constructiq"
export CONSTRUCTIQ__OCR__ENABLED="true"
export CONSTRUCTIQ__AI__CLASSIFIER_BACKEND="ensemble"
export CONSTRUCTIQ__SEARCH__SEMANTIC_SEARCH_ENABLED="true"
```

### Key Configuration Sections

```yaml
app:
  secret_key: "CHANGE_ME"           # JWT signing key
  base_data_lake_path: "./data/lake" # Where classified files are stored
  log_level: "INFO"

database:
  url: "sqlite:///./data/constructiq.db"  # Switch to PostgreSQL for production

ai:
  classifier_backend: "ensemble"    # rules | ml | ensemble
  summarization_enabled: true
  keyword_top_n: 25

search:
  backend: "whoosh"                 # whoosh | hybrid (for semantic)
  semantic_search_enabled: false    # Set true with faiss + sentence-transformers

ocr:
  enabled: true
  languages: ["eng"]
  dpi: 300
```

### Adding Custom Classification Rules

Edit `config/settings.yaml` under `disciplines`, `project_types`, `document_categories`, or `phases`:

```yaml
disciplines:
  MyCustomDiscipline:
    weight: 1.0
    keywords:
      - custom keyword one
      - custom phrase two
    path_keywords:
      - custom
    extensions: [".xyz"]
```

No code changes required — the rule engine reloads from config automatically.

---

## Running the Platform

### Option 1: Development (single terminal)

```bash
# Terminal 1 – API server
uvicorn constructiq.api.api_service:app --reload --port 8000

# Terminal 2 – Dashboard
streamlit run constructiq/dashboard/dashboard_app.py
```

### Option 2: Production with Gunicorn

```bash
pip install gunicorn
gunicorn constructiq.api.api_service:app \
  -w 4 -k uvicorn.workers.UvicornWorker \
  -b 0.0.0.0:8000 \
  --access-logfile ./logs/access.log
```

### Option 3: Docker Compose

```yaml
# docker-compose.yml (example)
version: "3.9"
services:
  api:
    build: .
    ports: ["8000:8000"]
    environment:
      CONSTRUCTIQ__DATABASE__URL: "postgresql+psycopg2://user:pass@db/constructiq"
      CONSTRUCTIQ__APP__SECRET_KEY: "change-me"
    depends_on: [db]

  dashboard:
    build: .
    command: streamlit run constructiq/dashboard/dashboard_app.py
    ports: ["8501:8501"]
    environment:
      CONSTRUCTIQ_API_URL: "http://api:8000"

  db:
    image: postgres:16
    environment:
      POSTGRES_USER: user
      POSTGRES_PASSWORD: pass
      POSTGRES_DB: constructiq
    volumes: ["pgdata:/var/lib/postgresql/data"]

volumes:
  pgdata:
```

---

## CLI Reference

```bash
python scripts/cli.py <command> [options]
```

| Command                | Description                                               |
|------------------------|-----------------------------------------------------------|
| `seed`                 | Create default admin user in the database                 |
| `ingest`               | Batch-ingest files from a directory                       |
| `rebuild-index`        | Rebuild the Whoosh full-text search index                 |
| `train`                | Train the ML classifier on labelled DB records            |
| `purge --days N`       | Hard-delete soft-deleted records older than N days        |
| `stats`                | Print aggregate statistics to the console                 |
| `generate-sample-data` | Create sample construction documents in `./data/input`    |

### Ingest Examples

```bash
# Basic ingest
python scripts/cli.py ingest --source /mnt/project_files --project "Chennai Heights"

# Ingest with type hint (still auto-classifies per file)
python scripts/cli.py ingest \
  --source ./data/input \
  --project "Chennai Heights" \
  --project-type Apartments \
  --copy    # Copy instead of moving originals
```

---

## API Reference

Full interactive docs available at: `http://localhost:8000/docs`

### Authentication

```bash
# Login
POST /auth/login
{"username": "admin", "password": "Admin@1234"}
→ {"access_token": "...", "refresh_token": "...", "role": "Admin"}

# Refresh token
POST /auth/refresh
{"refresh_token": "..."}
```

### File Operations

```bash
# Upload file
POST /files/upload
  Form: file, project_name, project_id?, discipline_override?,
        category_override?, phase_override?, change_note?

# List files (with filters)
GET /files?discipline=Civil&category=Drawings&phase=Planning&limit=100

# Download file (specific version)
GET /files/{id}/download?version=2

# Override classification
PATCH /files/{id}/classify
{"discipline": "Electrical", "category": "Drawings", "reason": "Manual review"}

# Soft delete
DELETE /files/{id}
```

### Version Control

```bash
# List version history
GET /files/{id}/versions

# Upload new version
POST /files/{id}/versions
  Form: file, change_note?

# Rollback to previous version
POST /files/{id}/versions/{target_version}/rollback

# Diff two versions
GET /files/{id}/versions/{v1}/diff/{v2}
```

### Search

```bash
# Full-text + filter search
POST /search
{
  "query":        "foundation drawing civil",
  "discipline":   "Civil",
  "category":     "Drawings",
  "phase":        "Planning",
  "file_extension": ".pdf",
  "limit":        50
}
```

### Statistics

```bash
GET /stats
→ {
    total_files, total_size_bytes, total_projects, total_users,
    ocr_files, ml_classified,
    by_discipline, by_category, by_project_type, by_phase,
    by_extension, recent_activity
  }
```

---

## Example Workflow

### Complete Ingest → Classify → Search → Version Flow

```python
import requests

BASE = "http://localhost:8000"

# 1. Login
token = requests.post(f"{BASE}/auth/login",
    json={"username": "admin", "password": "Admin@1234"}
).json()["access_token"]
H = {"Authorization": f"Bearer {token}"}

# 2. Create a project
project = requests.post(f"{BASE}/projects",
    json={"name": "Chennai Heights", "code": "CH001",
          "project_type": "Apartments", "location": "Chennai"},
    headers=H,
).json()
pid = project["id"]

# 3. Upload a file (auto-classified by AI)
with open("foundation_drawing.pdf", "rb") as f:
    record = requests.post(f"{BASE}/files/upload",
        files={"file": ("foundation_drawing.pdf", f, "application/pdf")},
        data={"project_name": "Chennai Heights", "project_id": str(pid)},
        headers=H,
    ).json()

print(f"File id={record['id']}")
print(f"  Discipline : {record['discipline']} (conf={record['discipline_confidence']:.2f})")
print(f"  Category   : {record['category']}")
print(f"  Phase      : {record['phase']}")
print(f"  Backend    : {record['classifier_backend']}")
print(f"  Summary    : {record['summary']}")

# 4. Search for it
results = requests.post(f"{BASE}/search",
    json={"query": "foundation drawing civil", "discipline": "Civil", "limit": 10},
    headers=H,
).json()
print(f"\nSearch results: {len(results)} hits")
for r in results:
    print(f"  [{r['score']:.3f}] {r['filename']} – {r['highlights'][:80]}")

# 5. Upload new version
with open("foundation_drawing_v2.pdf", "rb") as f:
    new_ver = requests.post(f"{BASE}/files/{record['id']}/versions",
        files={"file": ("foundation_drawing_v2.pdf", f, "application/pdf")},
        data={"change_note": "Incorporated structural review comments"},
        headers=H,
    ).json()
print(f"\nNew version: v{new_ver['version_number']}")

# 6. Get version history
history = requests.get(f"{BASE}/files/{record['id']}/versions", headers=H).json()
for v in history:
    print(f"  v{v['version_number']} – {v['change_summary']} – {v['created_at'][:10]}")

# 7. Rollback to v1
rolled = requests.post(
    f"{BASE}/files/{record['id']}/versions/1/rollback", headers=H
).json()
print(f"\nRolled back – now at v{rolled['current_version']}")

# 8. Diff v1 and v2
diff = requests.get(
    f"{BASE}/files/{record['id']}/versions/1/diff/2", headers=H
).json()
print(f"\nDiff: {diff['summary']}")
```

---

## Database Schema

### Core Tables

| Table               | Purpose                                       |
|---------------------|-----------------------------------------------|
| `projects`          | Top-level project containers                  |
| `file_records`      | Master file registry (one row per file)       |
| `file_versions`     | Full version history linked to file_records   |
| `tags`              | Freeform keyword tags                         |
| `file_tags`         | M2M: file_records ↔ tags                      |
| `users`             | Platform users with roles                     |
| `audit_logs`        | Immutable tamper-evident activity trail        |
| `document_relations`| Semantic links between file records            |

### Key Fields: `file_records`

| Field                  | Type    | Description                              |
|------------------------|---------|------------------------------------------|
| `file_hash`            | SHA-256 | Content hash for deduplication           |
| `discipline`           | Enum    | Civil / Mechanical / Electrical / HVAC / Plumbing |
| `project_type`         | Enum    | Residential / Commercial / Apartments …  |
| `category`             | Enum    | Drawings / Reports / Safety / Approvals … |
| `phase`                | Enum    | Planning / Design / Execution / Completion |
| `discipline_confidence`| Float   | AI confidence score 0.0–1.0              |
| `classifier_backend`   | String  | rules / ml / ensemble / manual_override  |
| `extracted_text`       | Text    | OCR/extracted text content               |
| `summary`              | Text    | AI-generated extractive summary          |
| `keywords`             | Text    | CSV of top-N keywords                    |
| `ocr_used`             | Boolean | Whether OCR was applied                  |
| `current_version`      | Integer | Latest version number                    |
| `is_deleted`           | Boolean | Soft-delete flag                         |

---

## AI Classification Engine

### Three Backends

#### 1. RuleClassifier
- Pure config-driven keyword scoring
- No ML dependencies required
- Weights: Extension (+60) > Filename (+30) > Path (+20) > Text (+5 × 8)
- Confidence normalised to 0.0–1.0

#### 2. MLClassifier
- TF-IDF (n-gram 1–2) + Logistic Regression per axis
- Falls back to RuleClassifier when text is too short or model not trained
- Train via API: `POST /admin/train-classifier` or CLI: `python scripts/cli.py train`
- Model persisted to `data/models/classifier.pkl`

#### 3. EnsembleClassifier (default)
- Weighted average: ML × 0.6 + Rules × 0.4
- When labels agree → pools confidences
- When labels disagree → picks higher weighted score
- Gracefully degrades to rules-only before ML training

### NLP Features

- **Keyword extraction**: TF-IDF on sentence-split text, falls back to frequency counting
- **Summarisation**: Extractive — top-N sentences by non-stopword density
- **OCR**: Tesseract via pytesseract, page-by-page with configurable DPI

---

## Search Engine

### Whoosh (default)
- Embedded, zero infrastructure
- Schema: filename, extracted_text, keywords, summary (full-text) + discipline/category/phase/extension (filter fields)
- HTML-highlighted snippets in results
- Rebuilt via `POST /admin/rebuild-index`

### Hybrid (Whoosh + FAISS)
- Enable in `settings.yaml`: `search.semantic_search_enabled: true`
- Sentence-Transformers: `all-MiniLM-L6-v2` (384-dim)
- Reciprocal Rank Fusion (RRF k=60) combines keyword and vector scores
- Install extras: `pip install faiss-cpu sentence-transformers numpy`

---

## RBAC & Security

### Roles

| Role           | upload | edit | delete | manage_users | view_audit | configure |
|----------------|--------|------|--------|--------------|------------|-----------|
| Admin          | ✅     | ✅   | ✅     | ✅           | ✅         | ✅        |
| ProjectManager | ✅     | ✅   | ✅     | ❌           | ✅         | ❌        |
| Engineer       | ✅     | ✅   | ❌     | ❌           | ❌         | ❌        |
| Viewer         | ❌     | ❌   | ❌     | ❌           | ❌         | ❌        |

### JWT Configuration

```yaml
jwt:
  algorithm: "HS256"
  access_token_expire_minutes: 480   # 8 hours
  refresh_token_expire_days: 7
```

**Production**: Replace `app.secret_key` with a strong random value:
```bash
python -c "import secrets; print(secrets.token_hex(32))"
```

---

## Version Control

- Every upload creates a new `FileVersion` row
- Content hash (SHA-256) prevents duplicate versions
- Rollback creates a NEW version (full chain preserved)
- Diff compares line counts for text files, hash/size for binary
- Soft delete → `is_deleted=True` + `deleted_at` timestamp
- Purge via `POST /admin/purge-deleted?older_than_days=30`

---

## Testing

```bash
# Run all tests
pytest tests/ -v

# With coverage
pytest tests/ -v --cov=constructiq --cov-report=term-missing --cov-report=html

# Run specific class
pytest tests/test_constructiq.py::TestClassifier -v

# Run specific test
pytest tests/test_constructiq.py::TestAPI::test_file_upload_and_classify -v
```

### Test Coverage Areas

| Class               | Tests                                             |
|---------------------|---------------------------------------------------|
| `TestSettings`      | Config loading, discipline rules, permissions     |
| `TestModels`        | ORM CRUD, enum serialisation, constraints         |
| `TestIngestion`     | Hash, text extract, keyword, OCR, dedup, scan     |
| `TestClassifier`    | Rule engine per discipline/category/phase/type    |
| `TestStorage`       | Path generation, dedup name, version history      |
| `TestRBAC`          | Password hash, JWT encode/decode, permissions     |
| `TestAPI`           | Full end-to-end: login, CRUD, upload, search, RBAC|

---

## Deployment

### Environment Variables for Production

```bash
CONSTRUCTIQ__APP__ENVIRONMENT=production
CONSTRUCTIQ__APP__SECRET_KEY=<32-byte-hex>
CONSTRUCTIQ__APP__DEBUG=false
CONSTRUCTIQ__DATABASE__URL=postgresql+psycopg2://user:pass@db:5432/constructiq
CONSTRUCTIQ__OCR__ENABLED=true
TESSERACT_CMD=/usr/bin/tesseract
CONSTRUCTIQ__AI__CLASSIFIER_BACKEND=ensemble
CONSTRUCTIQ__SEARCH__BACKEND=whoosh
```

### Nginx Reverse Proxy (example)

```nginx
server {
    listen 80;
    server_name constructiq.yourcompany.com;

    location /api/ {
        proxy_pass http://localhost:8000/;
        proxy_set_header Host $host;
    }

    location / {
        proxy_pass http://localhost:8501/;
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";
    }
}
```

### Alembic Database Migrations

```bash
# Initialise Alembic
alembic init migrations

# Create a migration
alembic revision --autogenerate -m "add_new_column"

# Apply migrations
alembic upgrade head
```

---

## Extending the Platform

### Add a New Discipline

1. Edit `config/settings.yaml`:
   ```yaml
   disciplines:
     FireFighting:
       weight: 1.0
       keywords: [fire, sprinkler, hydrant, suppression, alarm, detection]
       path_keywords: [fire, ff]
       extensions: []
   ```

2. Add enum value to `constructiq/core/models.py`:
   ```python
   class DisciplineEnum(str, enum.Enum):
       FireFighting = "FireFighting"
   ```

3. Rebuild index and retrain:
   ```bash
   python scripts/cli.py rebuild-index
   python scripts/cli.py train
   ```

### Add a Custom Classifier

Implement `BaseClassifier` from `constructiq/ai/ai_classifier.py`:

```python
class MyCustomClassifier(BaseClassifier):
    def classify(self, payload: FileIngestPayload, project_name=None):
        # Your logic here
        return ClassificationResult(discipline="Civil", ...)
```

Replace the singleton in `get_classifier()` or inject it into the API.

---

*Built for Chennai's construction industry – scalable to any domain.*
