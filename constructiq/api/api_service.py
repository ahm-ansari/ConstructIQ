"""
constructiq/api/api_service.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
ConstructIQ REST API – FastAPI application.

Routers
-------
  /auth        Authentication & token management
  /users       User CRUD + role management (Admin)
  /projects    Project management
  /files       File upload, browse, download, classify, delete
  /versions    Version history, diff, rollback
  /search      Full-text + semantic search
  /stats       Dashboard aggregate statistics
  /admin       System administration (rebuild index, audit logs, purge)
"""

from __future__ import annotations

import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import (
    APIRouter, Body, Depends, File, Form, HTTPException,
    Query, Request, UploadFile, status,
)
from fastapi import FastAPI as _FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, EmailStr, Field
from sqlalchemy import func
from sqlalchemy.orm import Session

from constructiq.ai.ai_classifier import ClassificationResult, get_classifier
from constructiq.api.rbac_system import (
    UserService, create_access_token, create_refresh_token,
    exchange_refresh_token, get_current_user, require_permission,
)
from constructiq.core.logger import configure_logging, get_logger
from constructiq.core.models import (
    ActionEnum, AuditLog, CategoryEnum, DisciplineEnum,
    FileRecord, FileVersion, PhaseEnum, Project, ProjectTypeEnum,
    RoleEnum, User, get_db, init_db, build_engine,
)
from constructiq.core.settings import get_settings
from constructiq.ingestion.ingestion_engine import ingest_file
from constructiq.search.search_engine import SearchQuery, get_search_engine
from constructiq.storage.metadata_manager import MetadataManager
from constructiq.storage.version_control import VersionController

logger   = get_logger("api.service")
settings = get_settings()


# ═══════════════════════════════════════════════════════════════════════════
# Pydantic schemas
# ═══════════════════════════════════════════════════════════════════════════

class TokenOut(BaseModel):
    access_token:  str
    refresh_token: str
    token_type:    str = "bearer"
    role:          str
    username:      str


class LoginIn(BaseModel):
    username: str
    password: str


class RefreshIn(BaseModel):
    refresh_token: str


class UserCreateIn(BaseModel):
    username:   str   = Field(min_length=3, max_length=64)
    email:      EmailStr
    full_name:  str   = Field(min_length=1, max_length=255)
    password:   str   = Field(min_length=8)
    role:       RoleEnum = RoleEnum.Viewer
    department: Optional[str] = None


class UserOut(BaseModel):
    id:         int
    username:   str
    email:      str
    full_name:  str
    role:       str
    department: Optional[str]
    is_active:  bool
    last_login: Optional[datetime]
    created_at: datetime
    model_config = {"from_attributes": True}


class ProjectIn(BaseModel):
    name:         str = Field(min_length=1, max_length=255)
    code:         str = Field(min_length=1, max_length=64)
    project_type: ProjectTypeEnum
    description:  Optional[str] = None
    location:     Optional[str] = None
    client_name:  Optional[str] = None
    start_date:   Optional[datetime] = None
    end_date:     Optional[datetime] = None


class ProjectOut(BaseModel):
    id:           int
    name:         str
    code:         str
    project_type: str
    description:  Optional[str]
    location:     Optional[str]
    client_name:  Optional[str]
    is_active:    bool
    created_at:   datetime
    file_count:   int = 0
    model_config = {"from_attributes": True}


class FileRecordOut(BaseModel):
    id:                     int
    original_filename:      str
    file_extension:         str
    file_size_bytes:        int
    mime_type:              Optional[str]
    discipline:             str
    project_type:           str
    category:               str
    phase:                  str
    discipline_confidence:  Optional[float]
    category_confidence:    Optional[float]
    classifier_backend:     Optional[str]
    keywords:               Optional[str]
    summary:                Optional[str]
    current_version:        int
    ocr_used:               bool
    is_manually_classified: bool
    is_deleted:             bool
    created_at:             datetime
    stored_path:            str
    model_config = {"from_attributes": True}


class FileVersionOut(BaseModel):
    id:              int
    file_record_id:  int
    version_number:  int
    stored_path:     str
    file_hash:       str
    file_size_bytes: int
    change_summary:  Optional[str]
    created_at:      datetime
    model_config = {"from_attributes": True}


class ClassifyOverrideIn(BaseModel):
    discipline:   Optional[DisciplineEnum] = None
    project_type: Optional[ProjectTypeEnum] = None
    category:     Optional[CategoryEnum] = None
    phase:        Optional[PhaseEnum] = None
    reason:       Optional[str] = None


class SearchIn(BaseModel):
    query:          str   = ""
    discipline:     Optional[str] = None
    project_type:   Optional[str] = None
    category:       Optional[str] = None
    phase:          Optional[str] = None
    file_extension: Optional[str] = None
    project_id:     Optional[int] = None
    date_from:      Optional[datetime] = None
    date_to:        Optional[datetime] = None
    limit:          int   = Field(default=50, le=200)
    semantic:       bool  = False


class SearchResultOut(BaseModel):
    file_id:       int
    filename:      str
    discipline:    str
    project_type:  str
    category:      str
    phase:         str
    file_extension: str
    stored_path:   str
    score:         float
    highlights:    str
    summary:       str


class AuditLogOut(BaseModel):
    id:             int
    user_id:        Optional[int]
    file_record_id: Optional[int]
    action:         str
    detail:         Optional[str]
    ip_address:     Optional[str]
    created_at:     datetime
    model_config = {"from_attributes": True}


class VersionDiffOut(BaseModel):
    from_version:  int
    to_version:    int
    hash_changed:  bool
    size_delta:    int
    text_changed:  bool
    added_lines:   int
    removed_lines: int
    summary:       str


# ═══════════════════════════════════════════════════════════════════════════
# Router: Auth
# ═══════════════════════════════════════════════════════════════════════════

auth_router = APIRouter(prefix="/auth", tags=["Authentication"])


@auth_router.post("/login", response_model=TokenOut)
def login(payload: LoginIn, db: Session = Depends(get_db)):
    svc  = UserService(db)
    user = svc.authenticate(payload.username, payload.password)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid username or password")
    return TokenOut(
        access_token  = create_access_token(user.id, user.username, user.role.value),
        refresh_token = create_refresh_token(user.id),
        role          = user.role.value,
        username      = user.username,
    )


@auth_router.post("/refresh", response_model=TokenOut)
def refresh(payload: RefreshIn, db: Session = Depends(get_db)):
    new_access = exchange_refresh_token(payload.refresh_token, db)
    return TokenOut(
        access_token  = new_access,
        refresh_token = payload.refresh_token,
        role          = "",
        username      = "",
    )


@auth_router.get("/me", response_model=UserOut)
def me(current_user: User = Depends(get_current_user)):
    return current_user


# ═══════════════════════════════════════════════════════════════════════════
# Router: Users
# ═══════════════════════════════════════════════════════════════════════════

users_router = APIRouter(prefix="/users", tags=["Users"])


@users_router.post("", response_model=UserOut, status_code=201)
def create_user(
    payload: UserCreateIn,
    db:      Session = Depends(get_db),
    admin:   User    = Depends(require_permission("manage_users")),
):
    svc = UserService(db)
    try:
        user = svc.create(
            username   = payload.username,
            email      = payload.email,
            full_name  = payload.full_name,
            password   = payload.password,
            role       = payload.role,
            department = payload.department,
            created_by = admin.id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return user


@users_router.get("", response_model=List[UserOut])
def list_users(
    db: Session = Depends(get_db),
    _:  User    = Depends(require_permission("manage_users")),
):
    return UserService(db).list_all()


@users_router.patch("/{user_id}/role")
def change_role(
    user_id:  int,
    new_role: RoleEnum = Query(...),
    db:       Session  = Depends(get_db),
    admin:    User     = Depends(require_permission("manage_roles")),
):
    svc = UserService(db)
    try:
        updated = svc.update_role(admin, user_id, new_role)
    except (PermissionError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"message": f"Role updated to {updated.role.value}"}


@users_router.delete("/{user_id}")
def deactivate_user(
    user_id: int,
    db:      Session = Depends(get_db),
    admin:   User    = Depends(require_permission("manage_users")),
):
    try:
        UserService(db).deactivate(admin, user_id)
    except (PermissionError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"message": "User deactivated"}


# ═══════════════════════════════════════════════════════════════════════════
# Router: Projects
# ═══════════════════════════════════════════════════════════════════════════

projects_router = APIRouter(prefix="/projects", tags=["Projects"])


@projects_router.post("", response_model=ProjectOut, status_code=201)
def create_project(
    payload: ProjectIn,
    db:      Session = Depends(get_db),
    _:       User    = Depends(require_permission("upload")),
):
    if db.query(Project).filter_by(code=payload.code).first():
        raise HTTPException(400, f"Project code '{payload.code}' already exists")
    proj = Project(**payload.model_dump())
    db.add(proj)
    db.commit()
    db.refresh(proj)
    return _enrich_project(proj, db)


@projects_router.get("", response_model=List[ProjectOut])
def list_projects(
    db:        Session = Depends(get_db),
    _:         User    = Depends(require_permission("view")),
    is_active: bool    = True,
):
    return [_enrich_project(p, db) for p in db.query(Project).filter_by(is_active=is_active).all()]


@projects_router.get("/{project_id}", response_model=ProjectOut)
def get_project(
    project_id: int,
    db:         Session = Depends(get_db),
    _:          User    = Depends(require_permission("view")),
):
    p = db.query(Project).filter_by(id=project_id).first()
    if not p:
        raise HTTPException(404, "Project not found")
    return _enrich_project(p, db)


def _enrich_project(proj: Project, db: Session) -> ProjectOut:
    fc = db.query(func.count(FileRecord.id)).filter_by(project_id=proj.id, is_deleted=False).scalar() or 0
    out = ProjectOut.model_validate(proj)
    out.file_count = fc
    return out


# ═══════════════════════════════════════════════════════════════════════════
# Router: Files
# ═══════════════════════════════════════════════════════════════════════════

files_router = APIRouter(prefix="/files", tags=["Files"])


@files_router.post("/upload", response_model=FileRecordOut, status_code=201)
async def upload_file(
    request:             Request,
    file:                UploadFile       = File(...),
    project_id:          Optional[int]    = Form(None),
    project_name:        str              = Form("Unassigned"),
    discipline_override: Optional[str]    = Form(None),
    category_override:   Optional[str]    = Form(None),
    phase_override:      Optional[str]    = Form(None),
    move_file:           bool             = Form(True),
    change_note:         Optional[str]    = Form(None),
    db:                  Session          = Depends(get_db),
    current_user:        User             = Depends(require_permission("upload")),
):
    """
    Upload, classify, and store a file in the DataLake.

    The classification is fully automatic; use discipline_override /
    category_override / phase_override to force a particular label.
    """
    suffix = Path(file.filename or "upload").suffix or ".bin"

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = Path(tmp.name)

    try:
        # ── Collect known hashes for dedup ──────────────────────────────
        known = {r[0] for r in db.query(FileRecord.file_hash).filter_by(is_deleted=False)}

        # ── Ingest ──────────────────────────────────────────────────────
        payload = ingest_file(tmp_path, known_hashes=known)
        if payload is None:
            raise HTTPException(500, "File ingestion failed")
        if payload.error == "duplicate":
            raise HTTPException(409, "Duplicate file – identical content already exists")

        # Fix filename to the uploaded name
        payload.original_filename = file.filename or tmp_path.name

        # ── Classify ─────────────────────────────────────────────────
        clf_result = get_classifier().classify(payload, project_name=project_name)

        if discipline_override:
            clf_result.discipline   = discipline_override
        if category_override:
            clf_result.category     = category_override
        if phase_override:
            clf_result.phase        = phase_override
        if discipline_override or category_override or phase_override:
            clf_result.backend_used = "manual_override"

        # ── Store ────────────────────────────────────────────────────
        mm     = MetadataManager(db, user_id=current_user.id)
        record = mm.place_file(
            payload, clf_result, project_name,
            project_id=project_id,
            change_note=change_note,
            move=True,   # always move the temp file
        )
        db.commit()
        db.refresh(record)

        # ── Index for search ─────────────────────────────────────────
        get_search_engine().index_file(record)

        # ── Extra audit entry with request context ────────────────────
        ip = request.client.host if request.client else None
        db.add(AuditLog(
            user_id=current_user.id, file_record_id=record.id,
            action=ActionEnum.upload,
            detail=f"Uploaded via API: {file.filename}",
            ip_address=ip,
            user_agent=request.headers.get("user-agent"),
        ))
        db.commit()

        return record

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Upload error for %s: %s", file.filename, exc)
        raise HTTPException(500, str(exc))
    finally:
        tmp_path.unlink(missing_ok=True)


@files_router.get("", response_model=List[FileRecordOut])
def list_files(
    db:           Session       = Depends(get_db),
    _:            User          = Depends(require_permission("view")),
    project_id:   Optional[int] = None,
    discipline:   Optional[str] = None,
    category:     Optional[str] = None,
    phase:        Optional[str] = None,
    project_type: Optional[str] = None,
    is_deleted:   bool          = False,
    limit:        int           = Query(default=100, le=500),
    offset:       int           = 0,
):
    q = db.query(FileRecord).filter_by(is_deleted=is_deleted)
    if project_id:   q = q.filter_by(project_id=project_id)
    if discipline:   q = q.filter_by(discipline=discipline)
    if category:     q = q.filter_by(category=category)
    if phase:        q = q.filter_by(phase=phase)
    if project_type: q = q.filter_by(project_type=project_type)
    return q.order_by(FileRecord.created_at.desc()).offset(offset).limit(limit).all()


@files_router.get("/{file_id}", response_model=FileRecordOut)
def get_file(
    file_id:      int,
    db:           Session = Depends(get_db),
    current_user: User    = Depends(require_permission("view")),
):
    record = _get_file_or_404(file_id, db)
    db.add(AuditLog(
        user_id=current_user.id, file_record_id=record.id,
        action=ActionEnum.view, detail="Metadata viewed",
    ))
    db.commit()
    return record


@files_router.get("/{file_id}/download")
def download_file(
    file_id:      int,
    version:      Optional[int] = None,
    db:           Session       = Depends(get_db),
    current_user: User          = Depends(require_permission("download")),
):
    record = _get_file_or_404(file_id, db)

    if version is not None:
        fv = db.query(FileVersion).filter_by(file_record_id=file_id, version_number=version).first()
        if not fv:
            raise HTTPException(404, f"Version {version} not found")
        fpath = Path(fv.stored_path)
    else:
        fpath = Path(record.stored_path)

    if not fpath.exists():
        raise HTTPException(404, "Physical file not found on disk")

    db.add(AuditLog(
        user_id=current_user.id, file_record_id=record.id,
        action=ActionEnum.download,
        detail=f"Downloaded v{version or record.current_version}",
    ))
    db.commit()

    return FileResponse(
        path=str(fpath),
        filename=record.original_filename,
        media_type=record.mime_type or "application/octet-stream",
    )


@files_router.patch("/{file_id}/classify", response_model=FileRecordOut)
def override_classification(
    file_id:      int,
    payload:      ClassifyOverrideIn,
    db:           Session = Depends(get_db),
    current_user: User    = Depends(require_permission("edit")),
):
    record  = _get_file_or_404(file_id, db)
    changes = []

    if payload.discipline:
        record.discipline   = payload.discipline;   changes.append(f"discipline={payload.discipline.value}")
    if payload.project_type:
        record.project_type = payload.project_type; changes.append(f"project_type={payload.project_type.value}")
    if payload.category:
        record.category     = payload.category;     changes.append(f"category={payload.category.value}")
    if payload.phase:
        record.phase        = payload.phase;        changes.append(f"phase={payload.phase.value}")

    record.is_manually_classified = True

    db.add(AuditLog(
        user_id=current_user.id, file_record_id=record.id,
        action=ActionEnum.classification_override,
        detail=f"Manual override: {', '.join(changes)}. Reason: {payload.reason or 'n/a'}",
    ))
    db.commit()
    db.refresh(record)

    get_search_engine().index_file(record)
    return record


@files_router.delete("/{file_id}")
def delete_file(
    file_id:      int,
    db:           Session = Depends(get_db),
    current_user: User    = Depends(require_permission("delete")),
):
    record = _get_file_or_404(file_id, db)
    mm = MetadataManager(db, user_id=current_user.id)
    mm.soft_delete(file_id)
    db.commit()
    get_search_engine().remove_file(file_id)
    return {"message": "File soft-deleted", "file_id": file_id}


# ═══════════════════════════════════════════════════════════════════════════
# Router: Versions
# ═══════════════════════════════════════════════════════════════════════════

versions_router = APIRouter(prefix="/files/{file_id}/versions", tags=["Versions"])


@versions_router.get("", response_model=List[FileVersionOut])
def list_versions(
    file_id: int,
    db:      Session = Depends(get_db),
    _:       User    = Depends(require_permission("view")),
):
    _get_file_or_404(file_id, db)
    return VersionController(db).get_history(file_id)


@versions_router.post("", response_model=FileVersionOut, status_code=201)
async def add_version(
    file_id:      int,
    file:         UploadFile       = File(...),
    change_note:  Optional[str]    = Form(None),
    db:           Session          = Depends(get_db),
    current_user: User             = Depends(require_permission("edit")),
):
    _get_file_or_404(file_id, db)
    suffix = Path(file.filename or "upload").suffix or ".bin"

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = Path(tmp.name)

    try:
        vc = VersionController(db, user_id=current_user.id)
        _, fv = vc.upload_new_version(file_id, tmp_path, change_note=change_note, move=True)
        updated = db.query(FileRecord).filter_by(id=file_id).first()
        get_search_engine().index_file(updated)
        return fv
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    finally:
        tmp_path.unlink(missing_ok=True)


@versions_router.post("/{target_version}/rollback", response_model=FileRecordOut)
def rollback_version(
    file_id:        int,
    target_version: int,
    db:             Session = Depends(get_db),
    current_user:   User    = Depends(require_permission("edit")),
):
    _get_file_or_404(file_id, db)
    try:
        vc     = VersionController(db, user_id=current_user.id)
        record = vc.rollback(file_id, target_version)
        get_search_engine().index_file(record)
        return record
    except ValueError as exc:
        raise HTTPException(400, str(exc))


@versions_router.get("/{v1}/diff/{v2}", response_model=VersionDiffOut)
def diff_versions(
    file_id: int,
    v1:      int,
    v2:      int,
    db:      Session = Depends(get_db),
    _:       User    = Depends(require_permission("view")),
):
    _get_file_or_404(file_id, db)
    try:
        diff = VersionController(db).compare_versions(file_id, v1, v2)
        return VersionDiffOut(**diff.__dict__)
    except ValueError as exc:
        raise HTTPException(404, str(exc))


# ═══════════════════════════════════════════════════════════════════════════
# Router: Search
# ═══════════════════════════════════════════════════════════════════════════

search_router = APIRouter(prefix="/search", tags=["Search"])


@search_router.post("", response_model=List[SearchResultOut])
def search_files(
    payload: SearchIn,
    db:      Session = Depends(get_db),
    _:       User    = Depends(require_permission("view")),
):
    q = SearchQuery(
        query_text     = payload.query,
        discipline     = payload.discipline,
        project_type   = payload.project_type,
        category       = payload.category,
        phase          = payload.phase,
        file_extension = payload.file_extension,
        project_id     = payload.project_id,
        date_from      = payload.date_from,
        date_to        = payload.date_to,
        limit          = payload.limit,
    )
    hits = get_search_engine().search(q)

    # Enrich hits that come from FAISS (may only have file_id)
    enriched = []
    for h in hits:
        if not h.filename or h.filename.startswith("file_id:"):
            rec = db.query(FileRecord).filter_by(id=h.file_id).first()
            if rec:
                h.filename      = rec.original_filename
                h.discipline    = rec.discipline.value if rec.discipline else ""
                h.project_type  = rec.project_type.value if rec.project_type else ""
                h.category      = rec.category.value if rec.category else ""
                h.phase         = rec.phase.value if rec.phase else ""
                h.file_extension= rec.file_extension or ""
                h.stored_path   = rec.stored_path or ""
                h.summary       = rec.summary or ""
                h.keywords      = rec.keywords or ""
        enriched.append(SearchResultOut(
            file_id       = h.file_id,
            filename      = h.filename,
            discipline    = h.discipline,
            project_type  = h.project_type,
            category      = h.category,
            phase         = h.phase,
            file_extension= h.file_extension,
            stored_path   = h.stored_path,
            score         = h.score,
            highlights    = h.highlights,
            summary       = h.summary,
        ))
    return enriched


# ═══════════════════════════════════════════════════════════════════════════
# Router: Stats
# ═══════════════════════════════════════════════════════════════════════════

stats_router = APIRouter(prefix="/stats", tags=["Statistics"])


@stats_router.get("")
def get_stats(
    db: Session = Depends(get_db),
    _:  User    = Depends(require_permission("view")),
):
    base = db.query(FileRecord).filter_by(is_deleted=False)

    def _counts(col):
        return {
            row[0].value: row[1]
            for row in db.query(col, func.count(FileRecord.id))
            .filter_by(is_deleted=False)
            .group_by(col)
            .all()
        }

    recent = (
        db.query(AuditLog)
        .order_by(AuditLog.created_at.desc())
        .limit(20)
        .all()
    )

    return {
        "total_files":        base.count(),
        "total_size_bytes":   db.query(func.sum(FileRecord.file_size_bytes)).filter_by(is_deleted=False).scalar() or 0,
        "total_projects":     db.query(Project).filter_by(is_active=True).count(),
        "total_users":        db.query(User).filter_by(is_active=True).count(),
        "ocr_files":          base.filter_by(ocr_used=True).count(),
        "ml_classified":      base.filter(FileRecord.classifier_backend.in_(["ml", "ensemble"])).count(),
        "by_discipline":      _counts(FileRecord.discipline),
        "by_category":        _counts(FileRecord.category),
        "by_project_type":    _counts(FileRecord.project_type),
        "by_phase":           _counts(FileRecord.phase),
        "by_extension": {
            row[0]: row[1]
            for row in db.query(FileRecord.file_extension, func.count(FileRecord.id))
            .filter_by(is_deleted=False)
            .group_by(FileRecord.file_extension)
            .order_by(func.count(FileRecord.id).desc())
            .limit(15)
        },
        "recent_activity": [
            {
                "id": a.id, "action": a.action.value,
                "user_id": a.user_id, "file_record_id": a.file_record_id,
                "detail": a.detail, "created_at": a.created_at.isoformat(),
            }
            for a in recent
        ],
    }


# ═══════════════════════════════════════════════════════════════════════════
# Router: Admin
# ═══════════════════════════════════════════════════════════════════════════

admin_router = APIRouter(prefix="/admin", tags=["Admin"])


@admin_router.post("/rebuild-index")
def rebuild_index(
    db:           Session = Depends(get_db),
    current_user: User    = Depends(require_permission("rebuild_index")),
):
    n = get_search_engine().rebuild(db)
    db.add(AuditLog(
        user_id=current_user.id, file_record_id=None,
        action=ActionEnum.index_rebuild, detail=f"Rebuilt index: {n} docs",
    ))
    db.commit()
    return {"message": f"Index rebuilt with {n} documents"}


@admin_router.get("/audit-logs", response_model=List[AuditLogOut])
def get_audit_logs(
    db:      Session       = Depends(get_db),
    _:       User          = Depends(require_permission("view_audit_logs")),
    limit:   int           = Query(default=200, le=2000),
    user_id: Optional[int] = None,
):
    return UserService(db).get_audit_logs(limit=limit, user_id=user_id)


@admin_router.post("/purge-deleted")
def purge_deleted(
    older_than_days: int     = Query(default=30, ge=1),
    db:              Session = Depends(get_db),
    _:               User    = Depends(require_permission("configure_system")),
):
    count = VersionController(db).purge_deleted(older_than_days=older_than_days)
    return {"message": f"Purged {count} records older than {older_than_days} days"}


@admin_router.post("/train-classifier")
def train_classifier(
    db: Session = Depends(get_db),
    _:  User    = Depends(require_permission("configure_system")),
):
    """
    Train the ML classifier on all labelled FileRecords in the database.
    Returns per-axis accuracy scores.
    """
    from constructiq.ai.ai_classifier import EnsembleClassifier, get_classifier
    clf = get_classifier()
    if not hasattr(clf, "ml_classifier"):
        raise HTTPException(400, "Classifier backend is not 'ensemble' or 'ml'")

    records = db.query(FileRecord).filter_by(is_deleted=False).all()
    if len(records) < 10:
        raise HTTPException(400, f"Need at least 10 records to train; got {len(records)}")

    training_data = [
        (
            (rec.extracted_text or rec.keywords or rec.original_filename),
            {
                "discipline":   rec.discipline.value,
                "project_type": rec.project_type.value,
                "category":     rec.category.value,
                "phase":        rec.phase.value,
            },
        )
        for rec in records
        if rec.extracted_text or rec.keywords
    ]

    accuracy = clf.ml_classifier.train(training_data)
    return {"message": "Training complete", "accuracy": accuracy, "records_used": len(training_data)}


# ═══════════════════════════════════════════════════════════════════════════
# Shared helpers
# ═══════════════════════════════════════════════════════════════════════════

def _get_file_or_404(file_id: int, db: Session) -> FileRecord:
    record = db.query(FileRecord).filter_by(id=file_id).first()
    if not record:
        raise HTTPException(404, f"File id={file_id} not found")
    return record


# ═══════════════════════════════════════════════════════════════════════════
# Application factory
# ═══════════════════════════════════════════════════════════════════════════

def create_app() -> _FastAPI:
    configure_logging(level=settings.app.get("log_level", "INFO"))
    engine = build_engine(echo=settings.database.get("echo_sql", False))
    init_db(engine)

    app = _FastAPI(
        title       = "ConstructIQ API",
        description = "AI-Powered Construction Data Platform",
        version     = settings.app.get("version", "2.0.0"),
        docs_url    = "/docs",
        redoc_url   = "/redoc",
    )

    cors_origins = settings.api.get("cors_origins", ["*"])
    if not isinstance(cors_origins, list):
        cors_origins = [cors_origins]

    app.add_middleware(
        CORSMiddleware,
        allow_origins     = cors_origins,
        allow_credentials = True,
        allow_methods     = ["*"],
        allow_headers     = ["*"],
    )

    for router in [
        auth_router, users_router, projects_router, files_router,
        versions_router, search_router, stats_router, admin_router,
    ]:
        app.include_router(router)

    @app.get("/health", tags=["System"])
    def health():
        return {
            "status":    "healthy",
            "version":   settings.app.get("version", "2.0.0"),
            "timestamp": datetime.utcnow().isoformat(),
        }

    logger.info("ConstructIQ API ready ✓")
    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "constructiq.api.api_service:app",
        host    = settings.api.get("host", "0.0.0.0"),
        port    = int(settings.api.get("port", 8000)),
        reload  = bool(settings.api.get("reload", False)),
        workers = 1,
    )
