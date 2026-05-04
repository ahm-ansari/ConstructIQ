"""
tests/test_constructiq.py
━━━━━━━━━━━━━━━━━━━━━━━━
Comprehensive test suite for ConstructIQ.

Coverage
--------
  Unit  – settings, models, ingestion, AI classifier, versioning, RBAC
  Integration – full API workflow via FastAPI TestClient

Run
---
  pytest tests/ -v --tb=short
  pytest tests/ -v --cov=constructiq --cov-report=term-missing
"""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path
from typing import Generator
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session

# ── In-memory DB ──────────────────────────────────────────────────────────────
_TEST_DB_URL = "sqlite://"


# ═══════════════════════════════════════════════════════════════════════════
# Fixtures
# ═══════════════════════════════════════════════════════════════════════════

@pytest.fixture(scope="session")
def engine():
    from constructiq.core.models import Base, build_engine, init_db
    eng = build_engine(_TEST_DB_URL)
    init_db(eng)
    return eng


@pytest.fixture
def db(engine) -> Generator[Session, None, None]:
    SM = sessionmaker(bind=engine)
    session = SM()
    yield session
    session.rollback()
    session.close()


@pytest.fixture(scope="module")
def api_client():
    """TestClient with in-memory DB wired in."""
    from constructiq.api.api_service import create_app
    from constructiq.core.models import Base, build_engine, get_db, init_db
    from constructiq.api.rbac_system import hash_password
    from constructiq.core.models import User, RoleEnum

    eng = build_engine(_TEST_DB_URL)
    init_db(eng)
    SM = sessionmaker(bind=eng)

    def _override_db():
        s = SM()
        try:
            yield s
            s.commit()
        except Exception:
            s.rollback()
            raise
        finally:
            s.close()

    app = create_app()
    app.dependency_overrides[get_db] = _override_db

    # Seed admin
    s = SM()
    if not s.query(User).filter_by(username="admin").first():
        s.add(User(
            username="admin", email="admin@test.com", full_name="Admin",
            hashed_password=hash_password("Admin@1234"),
            role=RoleEnum.Admin,
        ))
        s.commit()
    s.close()

    return TestClient(app)


@pytest.fixture(scope="module")
def auth(api_client):
    r = api_client.post("/auth/login", json={"username": "admin", "password": "Admin@1234"})
    assert r.status_code == 200
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


# ═══════════════════════════════════════════════════════════════════════════
# Settings tests
# ═══════════════════════════════════════════════════════════════════════════

class TestSettings:
    def test_app_name(self):
        from constructiq.core.settings import get_settings
        assert get_settings().app.get("name") == "ConstructIQ"

    def test_discipline_rules_populated(self):
        from constructiq.core.settings import get_settings
        rules = get_settings().discipline_rules
        assert "Civil" in rules
        assert len(rules["Civil"]["keywords"]) > 0

    def test_role_permissions_completeness(self):
        from constructiq.core.settings import get_settings
        perms = get_settings().role_permissions
        for role in ("Admin", "ProjectManager", "Engineer", "Viewer"):
            assert role in perms
        assert "delete" in perms["Admin"]
        assert "delete" not in perms["Viewer"]

    def test_base_data_lake_created(self):
        from constructiq.core.settings import get_settings
        p = get_settings().base_data_lake
        assert p.exists()


# ═══════════════════════════════════════════════════════════════════════════
# Database model tests
# ═══════════════════════════════════════════════════════════════════════════

class TestModels:
    def test_project_creation(self, db):
        from constructiq.core.models import Project, ProjectTypeEnum
        p = Project(name="Test Project", code="TP001", project_type=ProjectTypeEnum.Residential)
        db.add(p); db.flush()
        assert p.id is not None
        assert p.is_active is True

    def test_user_creation(self, db):
        from constructiq.core.models import User, RoleEnum
        u = User(
            username="test_eng_1", email="eng1@test.com", full_name="Engineer One",
            hashed_password="hash", role=RoleEnum.Engineer,
        )
        db.add(u); db.flush()
        assert u.id is not None
        assert u.role == RoleEnum.Engineer

    def test_file_record_enums(self, db):
        from constructiq.core.models import (
            FileRecord, DisciplineEnum, ProjectTypeEnum, CategoryEnum, PhaseEnum
        )
        fr = FileRecord(
            original_filename="test.pdf", original_path="/tmp/test.pdf",
            stored_filename="test.pdf", stored_path="/lake/test.pdf",
            file_extension=".pdf", file_size_bytes=1024,
            file_hash="a" * 64, mime_type="application/pdf",
            discipline=DisciplineEnum.Civil,
            project_type=ProjectTypeEnum.Residential,
            category=CategoryEnum.Drawings,
            phase=PhaseEnum.Planning,
        )
        db.add(fr); db.flush()
        assert fr.discipline == DisciplineEnum.Civil
        assert fr.category   == CategoryEnum.Drawings

    def test_file_version_uniqueness(self, db):
        from constructiq.core.models import FileRecord, FileVersion, DisciplineEnum, ProjectTypeEnum, CategoryEnum, PhaseEnum
        import random
        suffix = random.randint(10000, 99999)
        fr = FileRecord(
            original_filename=f"v_test_{suffix}.pdf",
            original_path="/tmp/v.pdf", stored_filename=f"v_test_{suffix}.pdf",
            stored_path="/lake/v.pdf", file_extension=".pdf",
            file_size_bytes=512, file_hash="b" * 64, mime_type="application/pdf",
            discipline=DisciplineEnum.Unknown,
            project_type=ProjectTypeEnum.Others,
            category=CategoryEnum.Uncategorized,
            phase=PhaseEnum.Unknown,
        )
        db.add(fr); db.flush()
        fv = FileVersion(
            file_record_id=fr.id, version_number=1,
            stored_path="/lake/v.pdf", file_hash="b" * 64, file_size_bytes=512,
        )
        db.add(fv); db.flush()
        assert fv.id is not None


# ═══════════════════════════════════════════════════════════════════════════
# Ingestion tests
# ═══════════════════════════════════════════════════════════════════════════

class TestIngestion:
    def test_compute_hash_deterministic(self, tmp_path):
        from constructiq.ingestion.ingestion_engine import compute_hash
        f = tmp_path / "file.txt"
        f.write_text("Hello ConstructIQ!")
        h1 = compute_hash(f)
        h2 = compute_hash(f)
        assert h1 == h2
        assert h1 == hashlib.sha256(b"Hello ConstructIQ!").hexdigest()

    def test_extract_txt_file(self, tmp_path):
        from constructiq.ingestion.ingestion_engine import extract_text
        f = tmp_path / "notes.txt"
        f.write_text("Electrical panel MDB installation Level 3 complete.")
        text, ocr = extract_text(f)
        assert "Electrical" in text
        assert ocr is False

    def test_extract_csv_file(self, tmp_path):
        from constructiq.ingestion.ingestion_engine import extract_text
        f = tmp_path / "data.csv"
        f.write_text("column1,column2\ncivil,structural\nfoundation,concrete")
        text, _ = extract_text(f)
        assert "civil" in text.lower()

    def test_keyword_extraction_non_empty(self):
        from constructiq.ai.ai_classifier import extract_keywords
        text = (
            "Civil structural foundation drawing for residential project in Chennai. "
            "Concrete slab rebar footing pile excavation geotechnical survey report."
        )
        kws = extract_keywords(text, top_n=10)
        assert len(kws) > 0
        combined = " ".join(kws).lower()
        assert any(w in combined for w in ["foundation","civil","concrete","structural"])

    def test_summarisation_shorter_than_input(self):
        from constructiq.ai.ai_classifier import summarise
        long_text = (
            "The foundation design involves reinforced concrete piles of 600mm diameter. "
            "Geotechnical investigations confirmed a safe bearing capacity of 250 kN/m². "
            "Excavation shall proceed to a depth of 3.5m below finished floor level. "
            "All earthwork shall comply with IS 1904 and site-specific requirements. "
            "Dewatering shall be provided during construction of basement elements."
        )
        summary = summarise(long_text, max_sentences=2)
        assert len(summary) < len(long_text)
        assert len(summary) > 10

    def test_ingest_file_success(self, tmp_path):
        from constructiq.ingestion.ingestion_engine import ingest_file
        f = tmp_path / "drawing.txt"
        f.write_text("Civil structural foundation drawing residential Chennai.")
        payload = ingest_file(f, known_hashes=set())
        assert payload is not None
        assert payload.error is None
        assert len(payload.file_hash) == 64
        assert payload.file_size_bytes > 0

    def test_ingest_file_duplicate_detection(self, tmp_path):
        from constructiq.ingestion.ingestion_engine import ingest_file, compute_hash
        f = tmp_path / "dup.txt"
        f.write_text("Some content that will be duplicated")
        h = compute_hash(f)
        result = ingest_file(f, known_hashes={h})
        assert result is not None
        assert result.error == "duplicate"

    def test_scan_directory_filters_extensions(self, tmp_path):
        from constructiq.ingestion.ingestion_engine import scan_directory
        (tmp_path / "sub").mkdir()
        (tmp_path / "sub" / "plan.pdf").write_bytes(b"%PDF")
        (tmp_path / "sub" / "spec.docx").write_bytes(b"PK")
        (tmp_path / "sub" / "ignore.xyz").write_bytes(b"nope")
        found = list(scan_directory(tmp_path, supported_extensions={".pdf", ".docx"}))
        names = [f.name for f in found]
        assert "plan.pdf"  in names
        assert "spec.docx" in names
        assert "ignore.xyz" not in names


# ═══════════════════════════════════════════════════════════════════════════
# AI Classifier tests
# ═══════════════════════════════════════════════════════════════════════════

class TestClassifier:
    def _make(self, filename: str, text: str = "") -> "FileIngestPayload":
        from constructiq.ingestion.ingestion_engine import FileIngestPayload
        return FileIngestPayload(
            original_path=Path("/input") / filename,
            original_filename=filename,
            file_extension=Path(filename).suffix.lower(),
            file_size_bytes=1024,
            file_hash="c" * 64,
            mime_type="application/pdf",
            source_created_at=None, source_modified_at=None,
            extracted_text=text,
        )

    def test_civil_from_filename(self):
        from constructiq.ai.ai_classifier import RuleClassifier
        clf = RuleClassifier()
        r = clf.classify(self._make("foundation_drawing.pdf"))
        assert r.discipline == "Civil"
        assert r.discipline_conf > 0

    def test_electrical_from_text(self):
        from constructiq.ai.ai_classifier import RuleClassifier
        clf = RuleClassifier()
        text = "Electrical panel MDB switchgear LV cable conduit circuit transformer substation"
        r = clf.classify(self._make("sheet1.pdf", text))
        assert r.discipline == "Electrical"

    def test_hvac_from_text(self):
        from constructiq.ai.ai_classifier import RuleClassifier
        clf = RuleClassifier()
        text = "HVAC AHU FCU chilled water ductwork ventilation cooling VRF system"
        r = clf.classify(self._make("hvac_layout.pdf", text))
        assert r.discipline == "HVAC"

    def test_drawings_category_from_extension(self):
        from constructiq.ai.ai_classifier import RuleClassifier
        clf = RuleClassifier()
        r = clf.classify(self._make("site_layout.dwg"))
        assert r.category == "Drawings"

    def test_safety_category_from_text(self):
        from constructiq.ai.ai_classifier import RuleClassifier
        clf = RuleClassifier()
        text = "Health safety environment HSE risk assessment PPE hazard method statement permit to work"
        r = clf.classify(self._make("hse_plan.pdf", text))
        assert r.category == "Safety"

    def test_residential_project_type(self):
        from constructiq.ai.ai_classifier import RuleClassifier
        clf = RuleClassifier()
        text = "Residential villa bungalow row house independent dwelling Chennai township"
        r = clf.classify(self._make("villa_brief.pdf", text))
        assert r.project_type == "Residential"

    def test_planning_phase(self):
        from constructiq.ai.ai_classifier import RuleClassifier
        clf = RuleClassifier()
        text = "Feasibility study schematic concept design master plan preliminary DPR pre-design"
        r = clf.classify(self._make("feasibility.pdf", text))
        assert r.phase == "Planning"

    def test_keywords_returned(self):
        from constructiq.ai.ai_classifier import RuleClassifier
        clf = RuleClassifier()
        text = "Foundation pile raft concrete structural civil Chennai residential project drawings"
        r = clf.classify(self._make("test.pdf", text))
        assert isinstance(r.keywords, list)
        assert len(r.keywords) > 0

    def test_summary_generated(self):
        from constructiq.ai.ai_classifier import RuleClassifier
        clf = RuleClassifier()
        text = (
            "The project involves construction of a 20-storey residential tower in Chennai. "
            "Structural system uses reinforced concrete with pile foundation. "
            "MEP works include full HVAC, plumbing and electrical installations."
        )
        r = clf.classify(self._make("brief.pdf", text))
        assert isinstance(r.summary, str)

    def test_ensemble_classifier_returns_result(self):
        from constructiq.ai.ai_classifier import EnsembleClassifier
        clf = EnsembleClassifier()
        text = "Civil structural foundation drawing residential Chennai"
        r = clf.classify(self._make("drawing.pdf", text))
        assert r.discipline in ("Civil", "Unknown")
        assert r.backend_used in ("ensemble", "rules", "rules_fallback", "ml")


# ═══════════════════════════════════════════════════════════════════════════
# Storage / Path utilities
# ═══════════════════════════════════════════════════════════════════════════

class TestStorage:
    def test_build_structured_path(self):
        from constructiq.storage.metadata_manager import build_structured_path
        base = Path("/lake")
        p    = build_structured_path(base, "Residential", "SkyVista", "Civil", "Drawings", "Planning", 1)
        assert str(p) == "/lake/Residential/SkyVista/Civil/Drawings/Planning/v1"

    def test_sanitise_segment_removes_special_chars(self):
        from constructiq.storage.metadata_manager import _safe_segment
        assert _safe_segment('My/Project: 2024?') == "My_Project__2024_"
        assert _safe_segment("  spaces  ")        == "spaces"

    def test_deduplicate_name(self, tmp_path):
        from constructiq.storage.metadata_manager import _deduplicate_name
        (tmp_path / "plan.pdf").write_bytes(b"x")
        assert _deduplicate_name(tmp_path, "plan.pdf") == "plan_copy1.pdf"
        (tmp_path / "plan_copy1.pdf").write_bytes(b"x")
        assert _deduplicate_name(tmp_path, "plan.pdf") == "plan_copy2.pdf"

    def test_version_controller_get_history_empty(self, db):
        from constructiq.storage.version_control import VersionController
        from constructiq.core.models import FileRecord, DisciplineEnum, ProjectTypeEnum, CategoryEnum, PhaseEnum
        fr = FileRecord(
            original_filename="hist_test.pdf", original_path="/tmp/h.pdf",
            stored_filename="hist_test.pdf", stored_path="/lake/h.pdf",
            file_extension=".pdf", file_size_bytes=100, file_hash="d" * 64,
            mime_type="application/pdf",
            discipline=DisciplineEnum.Unknown, project_type=ProjectTypeEnum.Others,
            category=CategoryEnum.Uncategorized, phase=PhaseEnum.Unknown,
        )
        db.add(fr); db.flush()
        vc = VersionController(db)
        history = vc.get_history(fr.id)
        assert isinstance(history, list)


# ═══════════════════════════════════════════════════════════════════════════
# RBAC tests
# ═══════════════════════════════════════════════════════════════════════════

class TestRBAC:
    def test_hash_verify_roundtrip(self):
        from constructiq.api.rbac_system import hash_password, verify_password
        plain  = "Secure@Pass123"
        hashed = hash_password(plain)
        assert hashed != plain
        assert verify_password(plain, hashed) is True
        assert verify_password("wrong",  hashed) is False

    def test_access_token_roundtrip(self):
        from constructiq.api.rbac_system import create_access_token, decode_token
        token   = create_access_token(99, "alice", "Engineer")
        payload = decode_token(token)
        assert payload["sub"]      == "99"
        assert payload["username"] == "alice"
        assert payload["role"]     == "Engineer"
        assert payload["type"]     == "access"

    def test_refresh_token_type(self):
        from constructiq.api.rbac_system import create_refresh_token, decode_token
        token   = create_refresh_token(42)
        payload = decode_token(token)
        assert payload["type"] == "refresh"
        assert payload["sub"]  == "42"

    def test_permissions_admin_has_all(self):
        from constructiq.api.rbac_system import has_permission
        for perm in ("upload","view","edit","delete","download","manage_users",
                     "manage_roles","view_audit_logs","configure_system"):
            assert has_permission("Admin", perm) is True

    def test_permissions_viewer_limited(self):
        from constructiq.api.rbac_system import has_permission
        assert has_permission("Viewer", "view")     is True
        assert has_permission("Viewer", "download") is True
        assert has_permission("Viewer", "upload")   is False
        assert has_permission("Viewer", "delete")   is False

    def test_permissions_engineer(self):
        from constructiq.api.rbac_system import has_permission
        assert has_permission("Engineer", "upload") is True
        assert has_permission("Engineer", "edit")   is True
        assert has_permission("Engineer", "delete") is False


# ═══════════════════════════════════════════════════════════════════════════
# API integration tests
# ═══════════════════════════════════════════════════════════════════════════

class TestAPI:
    def test_health(self, api_client):
        r = api_client.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "healthy"

    def test_login_success(self, api_client):
        r = api_client.post("/auth/login", json={"username": "admin", "password": "Admin@1234"})
        assert r.status_code == 200
        d = r.json()
        assert "access_token" in d
        assert d["role"] == "Admin"

    def test_login_wrong_password(self, api_client):
        r = api_client.post("/auth/login", json={"username": "admin", "password": "wrong"})
        assert r.status_code == 401

    def test_me_endpoint(self, api_client, auth):
        r = api_client.get("/auth/me", headers=auth)
        assert r.status_code == 200
        assert r.json()["username"] == "admin"

    def test_unauthenticated_returns_403(self, api_client):
        r = api_client.get("/files")
        assert r.status_code == 403

    def test_create_project(self, api_client, auth):
        r = api_client.post("/projects", json={
            "name": "Chennai Heights", "code": "CH001",
            "project_type": "Apartments", "location": "Chennai",
            "client_name": "ABC Builders",
        }, headers=auth)
        assert r.status_code == 201
        assert r.json()["code"] == "CH001"

    def test_duplicate_project_code(self, api_client, auth):
        api_client.post("/projects", json={"name":"X","code":"DUP99","project_type":"Others"}, headers=auth)
        r = api_client.post("/projects", json={"name":"Y","code":"DUP99","project_type":"Others"}, headers=auth)
        assert r.status_code == 400

    def test_list_projects(self, api_client, auth):
        r = api_client.get("/projects", headers=auth)
        assert r.status_code == 200
        assert isinstance(r.json(), list)

    def test_get_stats(self, api_client, auth):
        r = api_client.get("/stats", headers=auth)
        assert r.status_code == 200
        d = r.json()
        assert "total_files"     in d
        assert "by_discipline"   in d
        assert "by_category"     in d
        assert "recent_activity" in d

    def test_create_user(self, api_client, auth):
        r = api_client.post("/users", json={
            "username": "eng_test_1", "email": "eng1@constructiq.com",
            "full_name": "Test Engineer", "password": "Eng@12345",
            "role": "Engineer",
        }, headers=auth)
        assert r.status_code == 201
        assert r.json()["role"] == "Engineer"

    def test_duplicate_username_rejected(self, api_client, auth):
        body = {"username":"dup_user","email":"dup@x.com","full_name":"D","password":"Abc@1234","role":"Viewer"}
        api_client.post("/users", json=body, headers=auth)
        body["email"] = "dup2@x.com"
        r = api_client.post("/users", json=body, headers=auth)
        assert r.status_code == 400

    def test_file_upload_and_classify(self, api_client, auth, tmp_path):
        f = tmp_path / "civil_drawing.txt"
        f.write_text(
            "Civil structural foundation drawing for residential project Chennai. "
            "Concrete slab rebar footing pile raft excavation geotechnical survey."
        )
        with open(f, "rb") as fh:
            r = api_client.post(
                "/files/upload",
                files={"file": ("civil_drawing.txt", fh, "text/plain")},
                data={"project_name": "TestProject"},
                headers=auth,
            )
        assert r.status_code == 201
        d = r.json()
        assert d["original_filename"] == "civil_drawing.txt"
        assert d["current_version"]   == 1

    def test_list_files(self, api_client, auth):
        r = api_client.get("/files", headers=auth)
        assert r.status_code == 200
        assert isinstance(r.json(), list)

    def test_search_empty_returns_list(self, api_client, auth):
        r = api_client.post("/search", json={"query": "", "limit": 10}, headers=auth)
        assert r.status_code == 200
        assert isinstance(r.json(), list)

    def test_search_with_query(self, api_client, auth):
        r = api_client.post("/search", json={"query": "civil foundation", "limit": 10}, headers=auth)
        assert r.status_code == 200

    def test_viewer_cannot_delete(self, api_client, auth):
        # Create viewer
        api_client.post("/users", json={
            "username": "viewer_test_1", "email": "vt1@x.com",
            "full_name": "Viewer T", "password": "View@1234", "role": "Viewer",
        }, headers=auth)
        login = api_client.post("/auth/login", json={"username": "viewer_test_1", "password": "View@1234"})
        if login.status_code == 200:
            viewer_auth = {"Authorization": f"Bearer {login.json()['access_token']}"}
            r = api_client.delete("/files/9999", headers=viewer_auth)
            assert r.status_code == 403

    def test_engineer_cannot_manage_users(self, api_client, auth):
        api_client.post("/users", json={
            "username": "eng_test_2", "email": "et2@x.com",
            "full_name": "Eng 2", "password": "Eng@12345", "role": "Engineer",
        }, headers=auth)
        login = api_client.post("/auth/login", json={"username": "eng_test_2", "password": "Eng@12345"})
        if login.status_code == 200:
            eng_auth = {"Authorization": f"Bearer {login.json()['access_token']}"}
            r = api_client.get("/users", headers=eng_auth)
            assert r.status_code == 403

    def test_rebuild_index(self, api_client, auth):
        r = api_client.post("/admin/rebuild-index", headers=auth)
        assert r.status_code == 200
        assert "rebuilt" in r.json().get("message", "").lower()

    def test_audit_logs_accessible_to_admin(self, api_client, auth):
        r = api_client.get("/admin/audit-logs", headers=auth)
        assert r.status_code == 200
        assert isinstance(r.json(), list)
