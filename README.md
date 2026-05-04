# 🚀 ConstructIQ – AI-Powered Construction Data Platform

> Transform unstructured construction files into an intelligent, searchable, and structured data system.

---

## 📌 Overview

**ConstructIQ** is a modern Python-based platform designed to organize, classify, and manage large volumes of unstructured construction data. It leverages AI, automation, and scalable architecture to convert scattered files into a structured and searchable knowledge base.

Built for construction companies handling multi-discipline data such as Civil, Mechanical, Electrical, HVAC, and Plumbing.

---

## 🎯 Key Features

### 🧠 Intelligent File Processing
- Automatic file ingestion from unstructured directories
- Metadata extraction (name, type, size, timestamps)
- OCR support for scanned documents
- NLP-based keyword extraction and document understanding

---

### 📂 Smart Classification Engine
- Categorizes files by:
  - Project Type (Residential, Commercial, etc.)
  - Discipline (Civil, Electrical, etc.)
  - Document Type (Safety, Approvals, Drawings, etc.)
- Hybrid approach:
  - Rule-based classification
  - Machine Learning (extensible)

---

### 🗂️ Automated Folder Structuring
/DataLake/
/Project_Type/
/Project_Name/
/Discipline/
/Category/
/Phase/
/Version/

- Automatically organizes files into structured directories
- Duplicate detection using hashing
- Full traceability of file movements

---

### 🧾 Metadata & Knowledge Layer
- Centralized metadata storage
- Tagging and classification tracking
- Designed for future semantic search

---

### 🔄 Version Control System
- Automatic version tracking (v1, v2, ...)
- File change detection using hashing
- Rollback to previous versions
- Version history tracking

---

### 🔐 Role-Based Access Control (RBAC)
- Roles:
  - Admin
  - Project Manager
  - Engineer
  - Viewer
- Secure authentication (JWT/session-based)
- Permission-based file access
- Full audit logs

---

### 🔍 Advanced Search
- Full-text search
- Filter by:
  - Project type
  - Discipline
  - Category
  - Date
  - File type
- Optional semantic search (AI-powered)

---

### 📊 Interactive Dashboard
- Upload and manage files
- Visual insights (file distribution, stats)
- Search interface
- Version history viewer
- User & role management
- Activity logs

---

### 🔌 API-First Design
- REST APIs for:
  - File ingestion
  - Classification
  - Search
  - User management
- Built using FastAPI

---

## 🏗️ Tech Stack

- **Backend:** Python, FastAPI
- **Database:** PostgreSQL / SQLite
- **ORM:** SQLAlchemy
- **Dashboard:** Streamlit
- **AI/ML:** scikit-learn, NLP
- **OCR:** Tesseract
- **Search (Optional):** FAISS / Whoosh

---

## 📁 Project Structure
constructiq/
│
├── ingestion_engine.py
├── ai_classifier.py
├── metadata_manager.py
├── version_control.py
├── rbac_system.py
├── search_engine.py
├── api_service.py
├── dashboard_app.py
│
├── config/
│ ├── settings.yaml
│ └── classification_rules.json
│
├── database/
│ ├── models.py
│ └── db_init.py
│
├── logs/
├── data/
└── tests/


---

## ⚙️ Installation

```bash
# Clone repository
git clone https://github.com/your-username/constructiq.git
cd constructiq

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

---

## ▶️ Running the Application
### Start Backend API
```bash
uvicorn api_service:app --reload
```

### Launch Dashboard
```bash
streamlit run dashboard_app.py
```

---

## 🔄 Example Workflow
1. Upload or scan unstructured files
2. System extracts metadata and text
3. AI classifies files automatically
4. Files are moved into structured folders
5. Metadata stored in database
6. Users search, filter, and manage files via dashboard
7. Version control tracks all changes
---

## 📌 Configuration
* Modify classification rules:
 ```bash
config/classification_rules.json
```
* Update system settings:
```bash
config/settings.yaml
```

---
## 🔒 Security & Audit

* Role-based access control (RBAC)
* Secure authentication
* Full audit logs of user activity

---

## 🧪 Future Enhancements

* Semantic search with embeddings
* Cloud storage integration (AWS S3, Azure Blob)
* Real-time collaboration
* AI document summarization
* Auto-tagging using deep learning models

---
## 🐳 Docker Support (Optional)
```bash
docker build -t constructiq 
docker run -p 8000:8000 constructiq
```
---
## 🤝 Contributing
Contributions are welcome!
Feel free to open issues or submit pull requests.
---
## 📄 License
This project is licensed under the MIT License.
---
## 
+"_;1 Vision
ConstructIQ aims to evolve from a document management tool into a full-fledged construction data intelligence platform, enabling smarter decisions through structured data.
---

# Demo
https://www.youtube.com/watch?v=06-x0K3xUqo`