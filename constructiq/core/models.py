"""
constructiq/core/models.py
━━━━━━━━━━━━━━━━━━━━━━━━━
Complete SQLAlchemy ORM schema for ConstructIQ.

Tables
------
  projects          Top-level project containers
  file_records      Central file registry (master table)
  file_versions     Full version history per file
  file_tags         M2M association: file ↔ tag
  tags              Freeform keyword tags
  users             System users with roles
  audit_logs        Immutable tamper-evident activity trail
  document_relations Semantic relationships between files (parent/child/related)
"""

from __future__ import annotations

import enum
import os
from datetime import datetime
from typing import List, Optional

from sqlalchemy import (
    BigInteger, Boolean, Column, DateTime, Enum, Float,
    ForeignKey, Index, Integer, String, Text, UniqueConstraint,
    create_engine, event, text,
)
from sqlalchemy.orm import (
    DeclarativeBase, Mapped, mapped_column,
    relationship, sessionmaker,
)
from sqlalchemy.pool import StaticPool


# ═══════════════════════════════════════════════════════════════════════════
# Enumerations  (mirrors settings.yaml values)
# ═══════════════════════════════════════════════════════════════════════════

class DisciplineEnum(str, enum.Enum):
    Civil        = "Civil"
    Mechanical   = "Mechanical"
    Electrical   = "Electrical"
    HVAC         = "HVAC"
    Plumbing     = "Plumbing"
    Unknown      = "Unknown"


class ProjectTypeEnum(str, enum.Enum):
    Residential    = "Residential"
    Commercial     = "Commercial"
    Apartments     = "Apartments"
    Hotels         = "Hotels"
    Infrastructure = "Infrastructure"
    Others         = "Others"


class CategoryEnum(str, enum.Enum):
    Drawings        = "Drawings"
    Reports         = "Reports"
    Approvals       = "Approvals"
    Safety          = "Safety"
    Specifications  = "Specifications"
    Contracts       = "Contracts"
    Correspondence  = "Correspondence"
    FinalDraft      = "FinalDraft"
    Uncategorized   = "Uncategorized"


class PhaseEnum(str, enum.Enum):
    Planning     = "Planning"
    Design       = "Design"
    Procurement  = "Procurement"
    Execution    = "Execution"
    Completion   = "Completion"
    Unknown      = "Unknown"


class RoleEnum(str, enum.Enum):
    Admin          = "Admin"
    ProjectManager = "ProjectManager"
    Engineer       = "Engineer"
    Viewer         = "Viewer"


class ActionEnum(str, enum.Enum):
    upload                  = "upload"
    view                    = "view"
    edit                    = "edit"
    delete                  = "delete"
    download                = "download"
    restore                 = "restore"
    login                   = "login"
    logout                  = "logout"
    search                  = "search"
    user_created            = "user_created"
    user_modified           = "user_modified"
    classification_override = "classification_override"
    index_rebuild           = "index_rebuild"


class RelationTypeEnum(str, enum.Enum):
    parent_of  = "parent_of"
    child_of   = "child_of"
    related_to = "related_to"
    supersedes = "supersedes"
    revision_of = "revision_of"


# ═══════════════════════════════════════════════════════════════════════════
# Declarative Base
# ═══════════════════════════════════════════════════════════════════════════

class Base(DeclarativeBase):
    pass


# ═══════════════════════════════════════════════════════════════════════════
# Models
# ═══════════════════════════════════════════════════════════════════════════

class Project(Base):
    """Top-level project entity."""

    __tablename__ = "projects"

    id:           Mapped[int]  = mapped_column(Integer, primary_key=True, autoincrement=True)
    name:         Mapped[str]  = mapped_column(String(255), nullable=False)
    code:         Mapped[str]  = mapped_column(String(64),  nullable=False, unique=True)
    project_type: Mapped[ProjectTypeEnum] = mapped_column(Enum(ProjectTypeEnum), nullable=False)
    description:  Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    location:     Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    client_name:  Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    start_date:   Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    end_date:     Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    is_active:    Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_by:   Mapped[Optional[int]] = mapped_column(Integer, ForeignKey("users.id"), nullable=True)
    created_at:   Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at:   Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)

    files: Mapped[List["FileRecord"]] = relationship("FileRecord", back_populates="project", cascade="all, delete-orphan")

    def __repr__(self) -> str:
        return f"<Project code={self.code!r} type={self.project_type}>"


class FileRecord(Base):
    """
    Central file registry.  Every ingested file has exactly one FileRecord.
    Version history is tracked in FileVersion rows linked here.
    """

    __tablename__ = "file_records"
    __table_args__ = (
        Index("ix_fr_project_id",    "project_id"),
        Index("ix_fr_discipline",    "discipline"),
        Index("ix_fr_category",      "category"),
        Index("ix_fr_phase",         "phase"),
        Index("ix_fr_file_hash",     "file_hash"),
        Index("ix_fr_created_at",    "created_at"),
        Index("ix_fr_project_type",  "project_type"),
    )

    id:                      Mapped[int]  = mapped_column(Integer, primary_key=True, autoincrement=True)
    project_id:              Mapped[Optional[int]] = mapped_column(Integer, ForeignKey("projects.id"), nullable=True)

    # ── Source file info ────────────────────────────────────────────────────
    original_filename:       Mapped[str]  = mapped_column(String(512), nullable=False)
    original_path:           Mapped[str]  = mapped_column(Text, nullable=False)

    # ── Stored location (after classification + move) ────────────────────────
    stored_filename:         Mapped[str]  = mapped_column(String(512), nullable=False)
    stored_path:             Mapped[str]  = mapped_column(Text, nullable=False)

    # ── File metadata ───────────────────────────────────────────────────────
    file_extension:          Mapped[str]  = mapped_column(String(32),  nullable=False)
    file_size_bytes:         Mapped[int]  = mapped_column(BigInteger,  nullable=False, default=0)
    file_hash:               Mapped[str]  = mapped_column(String(64),  nullable=False)    # SHA-256
    mime_type:               Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    source_created_at:       Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    source_modified_at:      Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)

    # ── AI-extracted content ────────────────────────────────────────────────
    extracted_text:          Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    summary:                 Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    keywords:                Mapped[Optional[str]] = mapped_column(Text, nullable=True)   # CSV

    # ── Classification ──────────────────────────────────────────────────────
    discipline:              Mapped[DisciplineEnum]   = mapped_column(Enum(DisciplineEnum),   default=DisciplineEnum.Unknown,       nullable=False)
    project_type:            Mapped[ProjectTypeEnum]  = mapped_column(Enum(ProjectTypeEnum),  default=ProjectTypeEnum.Others,       nullable=False)
    category:                Mapped[CategoryEnum]     = mapped_column(Enum(CategoryEnum),     default=CategoryEnum.Uncategorized,   nullable=False)
    phase:                   Mapped[PhaseEnum]        = mapped_column(Enum(PhaseEnum),        default=PhaseEnum.Unknown,            nullable=False)
    discipline_confidence:   Mapped[Optional[float]]  = mapped_column(Float, nullable=True)   # 0.0–1.0
    category_confidence:     Mapped[Optional[float]]  = mapped_column(Float, nullable=True)
    classifier_backend:      Mapped[Optional[str]]    = mapped_column(String(32), nullable=True)  # rules|ml|ensemble
    is_manually_classified:  Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    ocr_used:                Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    # ── Version control ─────────────────────────────────────────────────────
    current_version:         Mapped[int]  = mapped_column(Integer, default=1, nullable=False)
    is_deleted:              Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    deleted_at:              Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)

    # ── Timestamps & ownership ──────────────────────────────────────────────
    created_at:              Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at:              Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)
    ingested_by:             Mapped[Optional[int]] = mapped_column(Integer, ForeignKey("users.id"), nullable=True)

    # ── Relationships ───────────────────────────────────────────────────────
    project:    Mapped[Optional["Project"]]       = relationship("Project", back_populates="files")
    versions:   Mapped[List["FileVersion"]]        = relationship("FileVersion", back_populates="file_record", cascade="all, delete-orphan", order_by="FileVersion.version_number")
    tags:       Mapped[List["Tag"]]                = relationship("Tag", secondary="file_tags", back_populates="files")
    audit_logs: Mapped[List["AuditLog"]]           = relationship("AuditLog", back_populates="file_record")
    uploader:   Mapped[Optional["User"]]           = relationship("User", foreign_keys=[ingested_by])
    relations_as_source: Mapped[List["DocumentRelation"]] = relationship("DocumentRelation", foreign_keys="DocumentRelation.source_file_id", back_populates="source_file")
    relations_as_target: Mapped[List["DocumentRelation"]] = relationship("DocumentRelation", foreign_keys="DocumentRelation.target_file_id", back_populates="target_file")

    def __repr__(self) -> str:
        return f"<FileRecord id={self.id} name={self.original_filename!r} v{self.current_version}>"


class FileVersion(Base):
    """Historical version snapshot of a FileRecord."""

    __tablename__ = "file_versions"
    __table_args__ = (
        UniqueConstraint("file_record_id", "version_number", name="uq_file_version"),
        Index("ix_fv_file_record_id", "file_record_id"),
    )

    id:              Mapped[int]  = mapped_column(Integer, primary_key=True, autoincrement=True)
    file_record_id:  Mapped[int]  = mapped_column(Integer, ForeignKey("file_records.id"), nullable=False)
    version_number:  Mapped[int]  = mapped_column(Integer, nullable=False)
    stored_path:     Mapped[str]  = mapped_column(Text, nullable=False)
    file_hash:       Mapped[str]  = mapped_column(String(64), nullable=False)
    file_size_bytes: Mapped[int]  = mapped_column(BigInteger, nullable=False, default=0)
    change_summary:  Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    diff_summary:    Mapped[Optional[str]] = mapped_column(Text, nullable=True)  # AI-generated diff
    created_at:      Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)
    created_by:      Mapped[Optional[int]] = mapped_column(Integer, ForeignKey("users.id"), nullable=True)

    file_record: Mapped["FileRecord"] = relationship("FileRecord", back_populates="versions")
    author:      Mapped[Optional["User"]] = relationship("User", foreign_keys=[created_by])

    def __repr__(self) -> str:
        return f"<FileVersion file_id={self.file_record_id} v{self.version_number}>"


class Tag(Base):
    """Freeform keyword tag (many-to-many with FileRecord)."""

    __tablename__ = "tags"

    id:         Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name:       Mapped[str] = mapped_column(String(128), nullable=False, unique=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)

    files: Mapped[List["FileRecord"]] = relationship("FileRecord", secondary="file_tags", back_populates="tags")


class FileTag(Base):
    """Association table: FileRecord ↔ Tag."""

    __tablename__ = "file_tags"

    file_record_id: Mapped[int] = mapped_column(Integer, ForeignKey("file_records.id"), primary_key=True)
    tag_id:         Mapped[int] = mapped_column(Integer, ForeignKey("tags.id"),         primary_key=True)
    added_at:       Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)


class User(Base):
    """Platform user with RBAC role."""

    __tablename__ = "users"

    id:              Mapped[int]  = mapped_column(Integer, primary_key=True, autoincrement=True)
    username:        Mapped[str]  = mapped_column(String(128), nullable=False, unique=True)
    email:           Mapped[str]  = mapped_column(String(255), nullable=False, unique=True)
    full_name:       Mapped[str]  = mapped_column(String(255), nullable=False)
    hashed_password: Mapped[str]  = mapped_column(String(255), nullable=False)
    role:            Mapped[RoleEnum] = mapped_column(Enum(RoleEnum), nullable=False, default=RoleEnum.Viewer)
    department:      Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    is_active:       Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    last_login:      Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    created_at:      Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at:      Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)

    audit_logs: Mapped[List["AuditLog"]] = relationship("AuditLog", back_populates="user", foreign_keys="AuditLog.user_id")

    def __repr__(self) -> str:
        return f"<User username={self.username!r} role={self.role}>"


class AuditLog(Base):
    """
    Immutable audit trail.  Rows must NEVER be updated or deleted
    programmatically – they are the tamper-evident record of all actions.
    """

    __tablename__ = "audit_logs"
    __table_args__ = (
        Index("ix_al_user_id",        "user_id"),
        Index("ix_al_file_record_id", "file_record_id"),
        Index("ix_al_action",         "action"),
        Index("ix_al_created_at",     "created_at"),
    )

    id:             Mapped[int]  = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id:        Mapped[Optional[int]] = mapped_column(Integer, ForeignKey("users.id"),         nullable=True)
    file_record_id: Mapped[Optional[int]] = mapped_column(Integer, ForeignKey("file_records.id"),  nullable=True)
    action:         Mapped[ActionEnum] = mapped_column(Enum(ActionEnum), nullable=False)
    detail:         Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    ip_address:     Mapped[Optional[str]] = mapped_column(String(64),  nullable=True)
    user_agent:     Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    created_at:     Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)

    user:        Mapped[Optional["User"]]       = relationship("User", back_populates="audit_logs", foreign_keys=[user_id])
    file_record: Mapped[Optional["FileRecord"]] = relationship("FileRecord", back_populates="audit_logs")

    def __repr__(self) -> str:
        return f"<AuditLog id={self.id} action={self.action} user_id={self.user_id}>"


class DocumentRelation(Base):
    """
    Semantic relationship between two file records.

    Examples: drawing supersedes another, report is child of project file,
    electrical drawing is related to civil foundation plan.
    """

    __tablename__ = "document_relations"

    id:              Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    source_file_id:  Mapped[int] = mapped_column(Integer, ForeignKey("file_records.id"), nullable=False)
    target_file_id:  Mapped[int] = mapped_column(Integer, ForeignKey("file_records.id"), nullable=False)
    relation_type:   Mapped[RelationTypeEnum] = mapped_column(Enum(RelationTypeEnum), nullable=False)
    created_by:      Mapped[Optional[int]] = mapped_column(Integer, ForeignKey("users.id"), nullable=True)
    created_at:      Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)

    source_file: Mapped["FileRecord"] = relationship("FileRecord", foreign_keys=[source_file_id], back_populates="relations_as_source")
    target_file: Mapped["FileRecord"] = relationship("FileRecord", foreign_keys=[target_file_id], back_populates="relations_as_target")


# ═══════════════════════════════════════════════════════════════════════════
# Database factory
# ═══════════════════════════════════════════════════════════════════════════

def build_engine(db_url: Optional[str] = None, echo: bool = False):
    """
    Create a SQLAlchemy engine.

    For SQLite: enables WAL mode + foreign keys via event hooks.
    For PostgreSQL: standard connection pool.
    """
    url = db_url or os.getenv("CONSTRUCTIQ__DATABASE__URL", "sqlite:///./data/constructiq.db")
    kwargs: dict = {"echo": echo}

    if url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
        kwargs["poolclass"]    = StaticPool

    engine = create_engine(url, **kwargs)

    if url.startswith("sqlite"):
        @event.listens_for(engine, "connect")
        def _sqlite_pragmas(dbapi_conn, _rec):
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL")
            cur.execute("PRAGMA foreign_keys=ON")
            cur.execute("PRAGMA synchronous=NORMAL")
            cur.close()

    return engine


def make_session_factory(engine=None):
    if engine is None:
        engine = build_engine()
    return sessionmaker(autocommit=False, autoflush=False, bind=engine)


def init_db(engine=None) -> None:
    """Create all tables (idempotent)."""
    if engine is None:
        engine = build_engine()
    Base.metadata.create_all(bind=engine)


# ── FastAPI dependency ────────────────────────────────────────────────────────

_engine        = None
_SessionLocal  = None


def get_db():
    """FastAPI dependency: yields a scoped DB session."""
    global _engine, _SessionLocal
    if _SessionLocal is None:
        _engine       = build_engine()
        init_db(_engine)
        _SessionLocal = make_session_factory(_engine)

    db = _SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()
