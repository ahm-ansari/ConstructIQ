"""
constructiq/storage/metadata_manager.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Metadata and storage management for ConstructIQ.

Responsibilities
----------------
• Generate structured folder hierarchy (DataLake)
• Move / copy ingested files into classified locations
• Detect and handle duplicates via SHA-256
• Persist FileRecord and FileVersion rows
• Manage tags
• Maintain full version history and enable rollbacks
• Write all actions to AuditLog
"""

from __future__ import annotations

import hashlib
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from sqlalchemy.orm import Session

from constructiq.ai.ai_classifier import ClassificationResult
from constructiq.core.logger import get_logger
from constructiq.core.models import (
    ActionEnum, AuditLog, CategoryEnum, DisciplineEnum,
    FileRecord, FileVersion, PhaseEnum, ProjectTypeEnum, Tag,
)
from constructiq.core.settings import get_settings
from constructiq.ingestion.ingestion_engine import FileIngestPayload

logger   = get_logger("storage.metadata_manager")
settings = get_settings()


# ═══════════════════════════════════════════════════════════════════════════
# Path utilities
# ═══════════════════════════════════════════════════════════════════════════

def _safe_segment(name: str) -> str:
    """Sanitise a string for use as a filesystem path segment."""
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name)
    name = re.sub(r"\s+", "_", name.strip())
    return name or "Unknown"


def build_structured_path(
    base: Path,
    project_type: str,
    project_name: str,
    discipline: str,
    category: str,
    phase: str,
    version: int,
) -> Path:
    """
    Return the canonical directory for a versioned classified file.

    Structure
    ---------
    <base>/
      <ProjectType>/
        <ProjectName>/
          <Discipline>/
            <Category>/
              <Phase>/
                v<N>/
    """
    return (
        base
        / _safe_segment(project_type)
        / _safe_segment(project_name)
        / _safe_segment(discipline)
        / _safe_segment(category)
        / _safe_segment(phase)
        / f"v{version}"
    )


def _deduplicate_name(dest_dir: Path, filename: str) -> str:
    """If filename exists in dest_dir, append _copy1, _copy2, etc."""
    stem   = Path(filename).stem
    suffix = Path(filename).suffix
    candidate = filename
    n = 1
    while (dest_dir / candidate).exists():
        candidate = f"{stem}_copy{n}{suffix}"
        n += 1
    return candidate


def _file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65_536):
            h.update(chunk)
    return h.hexdigest()


def _infer_project_name(stored_path: str, base: Path) -> str:
    """Extract project name component from an existing stored path."""
    try:
        parts = Path(stored_path).relative_to(base).parts
        return parts[1] if len(parts) > 1 else "Unknown"
    except ValueError:
        return "Unknown"


# ═══════════════════════════════════════════════════════════════════════════
# Metadata Manager
# ═══════════════════════════════════════════════════════════════════════════

class MetadataManager:
    """
    Orchestrates file placement, DB persistence, tagging, versioning,
    and audit logging.

    Parameters
    ----------
    db      : Active SQLAlchemy session (caller-owned; this class never commits).
    user_id : ID of the acting user for audit logs (None for system jobs).
    """

    def __init__(self, db: Session, user_id: Optional[int] = None) -> None:
        self._db      = db
        self._user_id = user_id
        self._base    = settings.base_data_lake

    # ──────────────────────────────────────────────────────────────────────
    # Public interface
    # ──────────────────────────────────────────────────────────────────────

    def place_file(
        self,
        payload: FileIngestPayload,
        clf: ClassificationResult,
        project_name: str,
        project_id:   Optional[int] = None,
        change_note:  Optional[str] = None,
        move: bool = True,
    ) -> FileRecord:
        """
        Place an ingested + classified file into the DataLake, persist metadata,
        and return the created (or existing) FileRecord.

        Deduplication
        -------------
        If a FileRecord with the same SHA-256 already exists and is not deleted,
        we return it immediately (no duplicate storage).

        Versioning
        ----------
        If a non-deleted record with the same original_filename exists, the new
        file is placed as version N+1; otherwise it becomes version 1.
        """
        # ── Exact-hash dedup ─────────────────────────────────────────────────
        existing = (
            self._db.query(FileRecord)
            .filter_by(file_hash=payload.file_hash, is_deleted=False)
            .first()
        )
        if existing:
            logger.info(
                "Exact duplicate (hash=%s…) → returning existing record id=%d",
                payload.file_hash[:8], existing.id,
            )
            self._audit(existing.id, ActionEnum.upload, "Duplicate suppressed – same hash")
            return existing

        # ── Determine version ────────────────────────────────────────────────
        prev = (
            self._db.query(FileRecord)
            .filter_by(original_filename=payload.original_filename, is_deleted=False)
            .order_by(FileRecord.current_version.desc())
            .first()
        )
        version = (prev.current_version + 1) if prev else 1

        # ── Build destination path ───────────────────────────────────────────
        dest_dir = build_structured_path(
            self._base,
            clf.project_type,
            project_name,
            clf.discipline,
            clf.category,
            clf.phase,
            version,
        )
        dest_dir.mkdir(parents=True, exist_ok=True)

        stored_name = _deduplicate_name(dest_dir, payload.original_filename)
        dest_path   = dest_dir / stored_name

        # ── Physical file operation ──────────────────────────────────────────
        op = shutil.move if move else shutil.copy2
        op(str(payload.original_path), str(dest_path))
        logger.info(
            "%s → %s (v%d)", payload.original_filename, dest_path, version
        )

        # ── Persist FileRecord ───────────────────────────────────────────────
        record = FileRecord(
            project_id              = project_id,
            original_filename       = payload.original_filename,
            original_path           = str(payload.original_path),
            stored_filename         = stored_name,
            stored_path             = str(dest_path),
            file_extension          = payload.file_extension,
            file_size_bytes         = payload.file_size_bytes,
            file_hash               = payload.file_hash,
            mime_type               = payload.mime_type,
            source_created_at       = payload.source_created_at,
            source_modified_at      = payload.source_modified_at,
            extracted_text          = payload.extracted_text,
            summary                 = clf.summary,
            keywords                = ",".join(clf.keywords),
            discipline              = DisciplineEnum(clf.discipline),
            project_type            = ProjectTypeEnum(clf.project_type),
            category                = CategoryEnum(clf.category),
            phase                   = PhaseEnum(clf.phase),
            discipline_confidence   = clf.discipline_conf,
            category_confidence     = clf.category_conf,
            classifier_backend      = clf.backend_used,
            ocr_used                = payload.ocr_used,
            current_version         = version,
            ingested_by             = self._user_id,
        )
        self._db.add(record)
        self._db.flush()   # populate record.id

        # ── Persist FileVersion (v1) ─────────────────────────────────────────
        fv = FileVersion(
            file_record_id  = record.id,
            version_number  = version,
            stored_path     = str(dest_path),
            file_hash       = payload.file_hash,
            file_size_bytes = payload.file_size_bytes,
            change_summary  = change_note or ("Initial ingestion" if version == 1 else f"Version {version}"),
            created_by      = self._user_id,
        )
        self._db.add(fv)

        # ── Auto-tag from keywords ───────────────────────────────────────────
        if clf.keywords:
            self._apply_tags(record, clf.keywords[:10])

        self._audit(record.id, ActionEnum.upload, f"v{version} placed at {dest_path}")
        self._db.flush()
        return record

    def add_version(
        self,
        file_record_id: int,
        new_file_path: Path,
        change_note: Optional[str] = None,
        move: bool = True,
    ) -> Tuple[FileRecord, FileVersion]:
        """
        Add a new version to an existing FileRecord.

        Raises ValueError if the hash is unchanged (no-op upload).
        """
        record = self._get_record(file_record_id)
        new_hash = _file_hash(new_file_path)

        if new_hash == record.file_hash:
            raise ValueError("Uploaded file is identical to the current version (same hash)")

        new_version = record.current_version + 1
        pname       = _infer_project_name(record.stored_path, self._base)

        dest_dir = build_structured_path(
            self._base,
            record.project_type.value,
            pname,
            record.discipline.value,
            record.category.value,
            record.phase.value,
            new_version,
        )
        dest_dir.mkdir(parents=True, exist_ok=True)

        stored_name = _deduplicate_name(dest_dir, new_file_path.name)
        dest_path   = dest_dir / stored_name

        op = shutil.move if move else shutil.copy2
        op(str(new_file_path), str(dest_path))
        fsize = dest_path.stat().st_size

        fv = FileVersion(
            file_record_id  = record.id,
            version_number  = new_version,
            stored_path     = str(dest_path),
            file_hash       = new_hash,
            file_size_bytes = fsize,
            change_summary  = change_note or f"Version {new_version}",
            created_by      = self._user_id,
        )
        self._db.add(fv)

        record.current_version  = new_version
        record.file_hash        = new_hash
        record.stored_path      = str(dest_path)
        record.stored_filename  = stored_name
        record.file_size_bytes  = fsize

        self._audit(record.id, ActionEnum.edit, f"New version v{new_version} at {dest_path}")
        self._db.flush()
        return record, fv

    def rollback(self, file_record_id: int, target_version: int) -> FileRecord:
        """
        Roll back to a specific historical version.

        Creates a NEW version row that is a copy of the target version,
        preserving the full audit trail.
        """
        record    = self._get_record(file_record_id)
        target_fv = (
            self._db.query(FileVersion)
            .filter_by(file_record_id=file_record_id, version_number=target_version)
            .first()
        )
        if not target_fv:
            raise ValueError(f"Version {target_version} not found for file id={file_record_id}")

        new_version = record.current_version + 1
        src_path    = Path(target_fv.stored_path)
        dest_dir    = src_path.parent.parent / f"v{new_version}"
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_path   = dest_dir / src_path.name

        shutil.copy2(str(src_path), str(dest_path))

        fv = FileVersion(
            file_record_id  = record.id,
            version_number  = new_version,
            stored_path     = str(dest_path),
            file_hash       = target_fv.file_hash,
            file_size_bytes = target_fv.file_size_bytes,
            change_summary  = f"Rollback to v{target_version}",
            created_by      = self._user_id,
        )
        self._db.add(fv)

        record.current_version  = new_version
        record.file_hash        = target_fv.file_hash
        record.stored_path      = str(dest_path)
        record.file_size_bytes  = target_fv.file_size_bytes

        self._audit(record.id, ActionEnum.restore, f"Rolled back to v{target_version} → new v{new_version}")
        self._db.flush()
        return record

    def soft_delete(self, file_record_id: int) -> FileRecord:
        record = self._get_record(file_record_id)
        record.is_deleted = True
        record.deleted_at = datetime.utcnow()
        self._audit(record.id, ActionEnum.delete, "Soft deleted")
        self._db.flush()
        return record

    def list_versions(self, file_record_id: int) -> List[FileVersion]:
        return (
            self._db.query(FileVersion)
            .filter_by(file_record_id=file_record_id)
            .order_by(FileVersion.version_number)
            .all()
        )

    def add_tags(self, file_record_id: int, tag_names: List[str]) -> FileRecord:
        """Add tags to a file (upsert tags, then associate)."""
        record = self._get_record(file_record_id)
        self._apply_tags(record, tag_names)
        self._db.flush()
        return record

    # ──────────────────────────────────────────────────────────────────────
    # Private helpers
    # ──────────────────────────────────────────────────────────────────────

    def _get_record(self, file_record_id: int) -> FileRecord:
        record = self._db.query(FileRecord).filter_by(id=file_record_id).first()
        if not record:
            raise ValueError(f"FileRecord id={file_record_id} not found")
        return record

    def _apply_tags(self, record: FileRecord, tag_names: List[str]) -> None:
        existing_tag_names = {t.name for t in record.tags}
        for name in tag_names:
            name = name.lower().strip()
            if not name or name in existing_tag_names:
                continue
            tag = self._db.query(Tag).filter_by(name=name).first()
            if not tag:
                tag = Tag(name=name)
                self._db.add(tag)
                self._db.flush()
            record.tags.append(tag)
            existing_tag_names.add(name)

    def _audit(self, file_id: int, action: ActionEnum, detail: str) -> None:
        self._db.add(AuditLog(
            user_id        = self._user_id,
            file_record_id = file_id,
            action         = action,
            detail         = detail,
        ))
