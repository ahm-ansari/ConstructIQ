"""
constructiq/storage/version_control.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
High-level version control facade for ConstructIQ.

Delegates physical file operations and DB writes to MetadataManager;
this module provides a clean, intent-revealing API for the rest of the system.

Public surface
--------------
  VersionController.upload_new_version(...)
  VersionController.rollback(...)
  VersionController.get_history(...)
  VersionController.compare_versions(...)
  VersionController.purge_deleted(...)
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Optional

from sqlalchemy.orm import Session

from constructiq.core.logger import get_logger
from constructiq.core.models import FileRecord, FileVersion
from constructiq.core.settings import get_settings
from constructiq.storage.metadata_manager import MetadataManager

logger   = get_logger("storage.version_control")
settings = get_settings()


# ═══════════════════════════════════════════════════════════════════════════
# Data classes
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class VersionInfo:
    """Lightweight version snapshot for API / UI consumption."""
    file_record_id: int
    version_number: int
    stored_path:    str
    file_hash:      str
    file_size_bytes: int
    change_summary: Optional[str]
    created_at:     datetime
    author_id:      Optional[int]


@dataclass
class VersionDiff:
    """
    Summary of differences between two versions.
    (Text-level diff requires text extraction; binary files get hash comparison.)
    """
    from_version:   int
    to_version:     int
    hash_changed:   bool
    size_delta:     int         # bytes, positive = grew
    text_changed:   bool        # only meaningful when both versions have text
    added_lines:    int = 0
    removed_lines:  int = 0
    summary:        str = ""


# ═══════════════════════════════════════════════════════════════════════════
# Version Controller
# ═══════════════════════════════════════════════════════════════════════════

class VersionController:
    """
    Thin, intent-revealing façade over MetadataManager for versioning tasks.
    """

    def __init__(self, db: Session, user_id: Optional[int] = None) -> None:
        self._db      = db
        self._mm      = MetadataManager(db, user_id=user_id)
        self._user_id = user_id

    def upload_new_version(
        self,
        file_record_id: int,
        new_file_path:  Path,
        change_note:    Optional[str] = None,
        move: bool = True,
    ) -> tuple[FileRecord, FileVersion]:
        """
        Upload a new version of an existing file.

        Raises ValueError if the content is unchanged (same hash).
        """
        record, fv = self._mm.add_version(
            file_record_id,
            new_file_path,
            change_note=change_note,
            move=move,
        )
        self._db.commit()
        logger.info(
            "New version v%d created for file_id=%d", record.current_version, record.id
        )
        return record, fv

    def rollback(self, file_record_id: int, target_version: int) -> FileRecord:
        """
        Rollback file_record_id to target_version.
        A NEW version row is created preserving the full chain.
        """
        record = self._mm.rollback(file_record_id, target_version)
        self._db.commit()
        logger.info(
            "Rolled back file_id=%d to v%d (new v=%d)",
            file_record_id, target_version, record.current_version,
        )
        return record

    def get_history(self, file_record_id: int) -> List[VersionInfo]:
        """Return all versions of a file as lightweight VersionInfo objects."""
        versions = self._mm.list_versions(file_record_id)
        return [
            VersionInfo(
                file_record_id  = fv.file_record_id,
                version_number  = fv.version_number,
                stored_path     = fv.stored_path,
                file_hash       = fv.file_hash,
                file_size_bytes = fv.file_size_bytes,
                change_summary  = fv.change_summary,
                created_at      = fv.created_at,
                author_id       = fv.created_by,
            )
            for fv in versions
        ]

    def compare_versions(
        self,
        file_record_id: int,
        from_version:   int,
        to_version:     int,
    ) -> VersionDiff:
        """
        Compare two versions of a file.

        For text-extractable formats, performs line-level diff.
        For binary formats, reports size and hash changes only.
        """
        fv_from = self._get_version(file_record_id, from_version)
        fv_to   = self._get_version(file_record_id, to_version)

        hash_changed = fv_from.file_hash != fv_to.file_hash
        size_delta   = fv_to.file_size_bytes - fv_from.file_size_bytes

        # Try text diff
        added = removed = 0
        text_changed = False
        summary = ""

        try:
            from_path = Path(fv_from.stored_path)
            to_path   = Path(fv_to.stored_path)

            from_text = _try_read_text(from_path)
            to_text   = _try_read_text(to_path)

            if from_text is not None and to_text is not None:
                text_changed = from_text != to_text
                if text_changed:
                    added, removed = _line_diff(from_text, to_text)
                    summary = (
                        f"Version {from_version} → {to_version}: "
                        f"+{added} lines, -{removed} lines, "
                        f"size delta {size_delta:+d} bytes"
                    )
                else:
                    summary = "Content unchanged (same text)"
            else:
                summary = (
                    f"Binary diff: hash_changed={hash_changed}, "
                    f"size_delta={size_delta:+d} bytes"
                )
        except Exception as exc:
            logger.debug("Diff error for file_id=%d: %s", file_record_id, exc)
            summary = f"Diff unavailable: {exc}"

        return VersionDiff(
            from_version  = from_version,
            to_version    = to_version,
            hash_changed  = hash_changed,
            size_delta    = size_delta,
            text_changed  = text_changed,
            added_lines   = added,
            removed_lines = removed,
            summary       = summary,
        )

    def purge_deleted(self, older_than_days: Optional[int] = None) -> int:
        """
        Hard-delete FileRecords that have been soft-deleted for longer than
        `older_than_days` days (default: from settings).

        Returns the number of records purged.
        """
        days   = older_than_days or int(settings.versioning.get("keep_deleted_days", 30))
        cutoff = datetime.utcnow() - timedelta(days=days)
        count  = 0

        records = (
            self._db.query(FileRecord)
            .filter(FileRecord.is_deleted == True)
            .filter(FileRecord.deleted_at <= cutoff)
            .all()
        )

        for r in records:
            logger.info("Purging file_id=%d (%s)", r.id, r.original_filename)
            self._db.delete(r)
            count += 1

        self._db.commit()
        logger.info("Purged %d soft-deleted records older than %d days", count, days)
        return count

    # ── Private helpers ────────────────────────────────────────────────────

    def _get_version(self, file_record_id: int, version_number: int) -> FileVersion:
        fv = (
            self._db.query(FileVersion)
            .filter_by(file_record_id=file_record_id, version_number=version_number)
            .first()
        )
        if not fv:
            raise ValueError(
                f"Version {version_number} not found for file_id={file_record_id}"
            )
        return fv


# ═══════════════════════════════════════════════════════════════════════════
# Diff helpers
# ═══════════════════════════════════════════════════════════════════════════

def _try_read_text(path: Path) -> Optional[str]:
    """Attempt to read a file as UTF-8 text; return None for binary files."""
    text_exts = {".txt", ".csv", ".pdf", ".docx", ".xlsx"}
    if path.suffix.lower() not in text_exts:
        return None
    try:
        return path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return None


def _line_diff(from_text: str, to_text: str) -> tuple[int, int]:
    """Count added and removed lines between two text strings."""
    from_lines = set(from_text.splitlines())
    to_lines   = set(to_text.splitlines())
    added   = len(to_lines   - from_lines)
    removed = len(from_lines - to_lines)
    return added, removed
