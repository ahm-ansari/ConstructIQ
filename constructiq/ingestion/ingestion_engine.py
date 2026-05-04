"""
constructiq/ingestion/ingestion_engine.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Production-grade file ingestion engine for ConstructIQ.

Responsibilities
----------------
• Recursively scan directories and yield supported files
• Compute SHA-256 hashes for deduplication
• Extract text from PDF / DOCX / XLSX / images / plain text
• Run Tesseract OCR on scanned PDFs and images
• Build FileIngestPayload objects consumed by the classifier and storage layer

Design notes
------------
• All heavy imports are guarded with try/except – the engine degrades
  gracefully if optional deps (pdfplumber, docx, OCR) are absent.
• Text extraction is capped to prevent memory blowout on huge files.
• Retry logic uses exponential back-off for transient I/O failures.
"""

from __future__ import annotations

import hashlib
import mimetypes
import os
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, Generator, List, Optional, Set, Tuple

from constructiq.core.logger import get_logger
from constructiq.core.settings import get_settings

logger   = get_logger("ingestion.engine")
settings = get_settings()

# ── Max chars to store from extracted text ───────────────────────────────────
_TEXT_CAP = 120_000

# ── Optional heavy imports ────────────────────────────────────────────────────

try:
    import pdfplumber
    _HAS_PDF = True
except ImportError:
    _HAS_PDF = False
    logger.warning("pdfplumber not installed – PDF native text extraction disabled")

try:
    from docx import Document as _DocxDocument
    _HAS_DOCX = True
except ImportError:
    _HAS_DOCX = False

try:
    import openpyxl
    _HAS_XLSX = True
except ImportError:
    _HAS_XLSX = False

try:
    import pytesseract
    from PIL import Image as _PilImage
    _tesseract_cmd = os.getenv("TESSERACT_CMD") or settings.ocr.get("tesseract_cmd", "tesseract")
    pytesseract.pytesseract.tesseract_cmd = _tesseract_cmd
    _HAS_OCR = True
except ImportError:
    _HAS_OCR = False
    logger.warning("pytesseract / Pillow not installed – OCR disabled")


# ═══════════════════════════════════════════════════════════════════════════
# Data structures
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class FileIngestPayload:
    """
    All raw data extracted from one file.
    Passed downstream to the AI classifier and storage layer.
    """
    original_path:      Path
    original_filename:  str
    file_extension:     str
    file_size_bytes:    int
    file_hash:          str
    mime_type:          str
    source_created_at:  Optional[datetime]
    source_modified_at: Optional[datetime]
    extracted_text:     str = ""
    ocr_used:           bool = False
    error:              Optional[str] = None       # "duplicate" | error message | None


@dataclass
class IngestionSummary:
    """Batch-level result statistics."""
    total_scanned:    int = 0
    total_ingested:   int = 0
    total_duplicates: int = 0
    total_skipped:    int = 0
    total_errors:     int = 0
    errors:           List[Tuple[str, str]] = field(default_factory=list)


# ═══════════════════════════════════════════════════════════════════════════
# Hashing
# ═══════════════════════════════════════════════════════════════════════════

def compute_hash(path: Path, algorithm: str = "sha256", chunk: int = 65_536) -> str:
    h = hashlib.new(algorithm)
    with path.open("rb") as fh:
        while data := fh.read(chunk):
            h.update(data)
    return h.hexdigest()


# ═══════════════════════════════════════════════════════════════════════════
# Text extraction helpers
# ═══════════════════════════════════════════════════════════════════════════

def _extract_pdf(path: Path) -> Tuple[str, bool]:
    """Extract text from PDF; fall back to OCR for image-only pages."""
    if not _HAS_PDF:
        return "", False

    ocr_used   = False
    parts: List[str] = []
    ocr_enabled = settings.ocr.get("enabled", False)
    page_limit  = int(settings.ocr.get("page_limit", 50))
    langs       = "+".join(settings.ocr.get("languages", ["eng"]))
    dpi         = int(settings.ocr.get("dpi", 300))

    try:
        with pdfplumber.open(str(path)) as pdf:
            for page_num, page in enumerate(pdf.pages[:page_limit], 1):
                native = page.extract_text() or ""
                if native.strip():
                    parts.append(native)
                elif ocr_enabled and _HAS_OCR:
                    try:
                        img      = page.to_image(resolution=dpi).original
                        ocr_text = pytesseract.image_to_string(img, lang=langs)
                        if ocr_text.strip():
                            parts.append(ocr_text)
                            ocr_used = True
                    except Exception as exc:
                        logger.debug("OCR page %d of %s: %s", page_num, path.name, exc)
    except Exception as exc:
        logger.warning("PDF extraction failed %s: %s", path, exc)

    return "\n".join(parts), ocr_used


def _extract_docx(path: Path) -> str:
    if not _HAS_DOCX:
        return ""
    try:
        doc = _DocxDocument(str(path))
        return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    except Exception as exc:
        logger.warning("DOCX extraction %s: %s", path, exc)
        return ""


def _extract_xlsx(path: Path) -> str:
    if not _HAS_XLSX:
        return ""
    try:
        wb    = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
        lines = []
        for ws in wb.worksheets:
            for row in ws.iter_rows(values_only=True):
                line = " ".join(str(v) for v in row if v is not None)
                if line.strip():
                    lines.append(line)
        wb.close()
        return "\n".join(lines)
    except Exception as exc:
        logger.warning("XLSX extraction %s: %s", path, exc)
        return ""


def _extract_image(path: Path) -> Tuple[str, bool]:
    ocr_enabled = settings.ocr.get("enabled", False)
    if not (ocr_enabled and _HAS_OCR):
        return "", False
    langs = "+".join(settings.ocr.get("languages", ["eng"]))
    try:
        img  = _PilImage.open(str(path))
        text = pytesseract.image_to_string(img, lang=langs)
        return text, bool(text.strip())
    except Exception as exc:
        logger.warning("Image OCR %s: %s", path, exc)
        return "", False


def _extract_text_file(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return ""


def extract_text(path: Path) -> Tuple[str, bool]:
    """
    Dispatch text extraction by file type.

    Returns
    -------
    (extracted_text, ocr_used)
    """
    ext = path.suffix.lower()
    ocr_used = False

    if ext == ".pdf":
        text, ocr_used = _extract_pdf(path)
    elif ext in {".docx", ".doc"}:
        text = _extract_docx(path)
    elif ext in {".xlsx", ".xls"}:
        text = _extract_xlsx(path)
    elif ext in {".txt", ".csv"}:
        text = _extract_text_file(path)
    elif ext in {".jpg", ".jpeg", ".png", ".tiff", ".tif", ".bmp"}:
        text, ocr_used = _extract_image(path)
    else:
        text = ""

    return text[:_TEXT_CAP], ocr_used


# ═══════════════════════════════════════════════════════════════════════════
# Directory scanner
# ═══════════════════════════════════════════════════════════════════════════

def scan_directory(
    root: Path,
    supported_extensions: Optional[Set[str]] = None,
    max_size_mb: int = 500,
) -> Generator[Path, None, None]:
    """
    Recursively walk root and yield paths that pass extension + size filters.
    Follows no symlinks to prevent loops.
    """
    if supported_extensions is None:
        raw = settings.ingestion.get("supported_extensions", [])
        supported_extensions = {e.lower() for e in (raw if isinstance(raw, list) else [])}

    max_bytes = max_size_mb * 1024 * 1024

    for dirpath, _dirs, filenames in os.walk(str(root), followlinks=False):
        for fname in filenames:
            fpath = Path(dirpath) / fname
            if fpath.suffix.lower() not in supported_extensions:
                continue
            try:
                sz = fpath.stat().st_size
                if sz > max_bytes:
                    logger.warning("Skipping oversized file (%d MB): %s", sz // 1048576, fpath)
                    continue
            except OSError as exc:
                logger.warning("Cannot stat %s: %s", fpath, exc)
                continue
            yield fpath


# ═══════════════════════════════════════════════════════════════════════════
# Core ingest function
# ═══════════════════════════════════════════════════════════════════════════

def ingest_file(
    path: Path,
    known_hashes: Optional[Set[str]] = None,
    retries: int = 3,
    retry_delay: float = 2.0,
) -> Optional[FileIngestPayload]:
    """
    Process one file and return its FileIngestPayload.

    Returns None only for fatal, unrecoverable I/O failures.
    Returns payload with error="duplicate" if hash already known.
    """
    if known_hashes is None:
        known_hashes = set()

    # ── Stat with retry ──────────────────────────────────────────────────────
    stat = None
    for attempt in range(1, retries + 1):
        try:
            stat = path.stat()
            break
        except OSError as exc:
            if attempt == retries:
                logger.error("Cannot access %s after %d attempts: %s", path, retries, exc)
                return None
            time.sleep(retry_delay * (2 ** (attempt - 1)))

    if stat is None:
        return None

    # ── Hash + dedup ─────────────────────────────────────────────────────────
    file_hash = compute_hash(path)
    if file_hash in known_hashes:
        logger.debug("Duplicate (hash=%s): %s", file_hash[:8], path)
        return FileIngestPayload(
            original_path=path,
            original_filename=path.name,
            file_extension=path.suffix.lower(),
            file_size_bytes=stat.st_size,
            file_hash=file_hash,
            mime_type="",
            source_created_at=None,
            source_modified_at=None,
            error="duplicate",
        )

    # ── MIME type ────────────────────────────────────────────────────────────
    mime, _ = mimetypes.guess_type(str(path))
    mime = mime or "application/octet-stream"

    # ── Timestamps ───────────────────────────────────────────────────────────
    try:
        src_created  = datetime.fromtimestamp(stat.st_ctime)
        src_modified = datetime.fromtimestamp(stat.st_mtime)
    except Exception:
        src_created = src_modified = None

    # ── Text extraction (with retry) ─────────────────────────────────────────
    extracted_text = ""
    ocr_used       = False
    for attempt in range(1, retries + 1):
        try:
            extracted_text, ocr_used = extract_text(path)
            break
        except Exception as exc:
            if attempt == retries:
                logger.warning("Text extraction failed %s: %s", path, exc)
            else:
                time.sleep(retry_delay * (2 ** (attempt - 1)))

    payload = FileIngestPayload(
        original_path      = path,
        original_filename  = path.name,
        file_extension     = path.suffix.lower(),
        file_size_bytes    = stat.st_size,
        file_hash          = file_hash,
        mime_type          = mime,
        source_created_at  = src_created,
        source_modified_at = src_modified,
        extracted_text     = extracted_text,
        ocr_used           = ocr_used,
    )

    logger.info(
        "Ingested: %s | %.1f KB | hash=%s… | ocr=%s",
        path.name, stat.st_size / 1024, file_hash[:8], ocr_used,
    )
    return payload


# ═══════════════════════════════════════════════════════════════════════════
# Batch ingestion
# ═══════════════════════════════════════════════════════════════════════════

def ingest_directory(
    source_dir: Path,
    known_hashes: Optional[Set[str]] = None,
) -> Tuple[List[FileIngestPayload], IngestionSummary]:
    """
    Ingest all supported files under source_dir.

    Returns
    -------
    (list of successful FileIngestPayload objects, IngestionSummary)
    """
    if known_hashes is None:
        known_hashes = set()

    cfg       = settings.ingestion
    max_mb    = int(cfg.get("max_file_size_mb", 500))
    retries   = int(cfg.get("retry_attempts", 3))
    delay     = float(cfg.get("retry_delay_seconds", 2.0))
    batch_sz  = int(cfg.get("batch_size", 50))

    summary   = IngestionSummary()
    results:   List[FileIngestPayload] = []

    batch: List[Path] = []

    for fpath in scan_directory(source_dir, max_size_mb=max_mb):
        summary.total_scanned += 1
        batch.append(fpath)

        if len(batch) >= batch_sz:
            _flush_batch(batch, known_hashes, retries, delay, summary, results)
            batch.clear()

    if batch:
        _flush_batch(batch, known_hashes, retries, delay, summary, results)

    logger.info(
        "Ingestion complete ▸ scanned=%d ingested=%d dupes=%d errors=%d",
        summary.total_scanned, summary.total_ingested,
        summary.total_duplicates, summary.total_errors,
    )
    return results, summary


def _flush_batch(
    batch: List[Path],
    known_hashes: Set[str],
    retries: int,
    delay: float,
    summary: IngestionSummary,
    results: List[FileIngestPayload],
) -> None:
    for fp in batch:
        payload = ingest_file(fp, known_hashes=known_hashes, retries=retries, retry_delay=delay)
        if payload is None:
            summary.total_errors += 1
            summary.errors.append((str(fp), "ingest returned None"))
        elif payload.error == "duplicate":
            summary.total_duplicates += 1
        elif payload.error:
            summary.total_errors += 1
            summary.errors.append((str(fp), payload.error))
        else:
            known_hashes.add(payload.file_hash)
            results.append(payload)
            summary.total_ingested += 1
