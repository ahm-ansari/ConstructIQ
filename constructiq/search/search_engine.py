"""
constructiq/search/search_engine.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
AI-powered search engine for ConstructIQ.

Backends
--------
  WhooshSearchEngine  – keyword + filter search (embedded, zero infra)
  SemanticSearchEngine – FAISS vector search using sentence-transformers
  HybridSearchEngine  – blends Whoosh scores with FAISS similarity

All backends share the same SearchQuery / SearchResult interface so
the caller is decoupled from the underlying implementation.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from constructiq.core.logger import get_logger
from constructiq.core.settings import get_settings

logger   = get_logger("search.engine")
settings = get_settings()

# ── Optional deps ─────────────────────────────────────────────────────────────
try:
    from whoosh import index as _whoosh_index
    from whoosh.fields import (
        BOOLEAN, DATETIME, ID, KEYWORD, NUMERIC, TEXT, Schema,
    )
    from whoosh.highlight import ContextFragmenter, HtmlFormatter
    from whoosh.qparser import AndGroup, MultifieldParser
    from whoosh.query import And, DateRange, Every, Term
    _HAS_WHOOSH = True
except ImportError:
    _HAS_WHOOSH = False
    logger.warning("Whoosh not installed – keyword search disabled")

try:
    import numpy as np
    import faiss
    from sentence_transformers import SentenceTransformer
    _HAS_FAISS = True
except ImportError:
    _HAS_FAISS = False
    # Semantic search silently disabled


# ═══════════════════════════════════════════════════════════════════════════
# Query / Result contracts
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class SearchQuery:
    """Unified search request object."""
    query_text:     str   = ""
    discipline:     Optional[str] = None
    project_type:   Optional[str] = None
    category:       Optional[str] = None
    phase:          Optional[str] = None
    file_extension: Optional[str] = None
    project_id:     Optional[int] = None
    date_from:      Optional[datetime] = None
    date_to:        Optional[datetime] = None
    limit:          int   = 50
    include_deleted: bool = False


@dataclass
class SearchResult:
    """One search hit."""
    file_id:       int
    filename:      str
    discipline:    str   = ""
    project_type:  str   = ""
    category:      str   = ""
    phase:         str   = ""
    file_extension: str  = ""
    stored_path:   str   = ""
    created_at:    Optional[datetime] = None
    score:         float = 0.0
    highlights:    str   = ""
    summary:       str   = ""
    keywords:      str   = ""


# ═══════════════════════════════════════════════════════════════════════════
# Abstract base
# ═══════════════════════════════════════════════════════════════════════════

class BaseSearchEngine(ABC):
    @abstractmethod
    def index_file(self, file_record) -> None: ...

    @abstractmethod
    def remove_file(self, file_id: int) -> None: ...

    @abstractmethod
    def search(self, query: SearchQuery) -> List[SearchResult]: ...

    @abstractmethod
    def rebuild(self, db_session) -> int: ...


# ═══════════════════════════════════════════════════════════════════════════
# Whoosh schema
# ═══════════════════════════════════════════════════════════════════════════

def _make_whoosh_schema():
    return Schema(
        file_id        = ID(stored=True, unique=True),
        filename       = TEXT(stored=True, phrase=True),
        extracted_text = TEXT(stored=False),
        summary        = TEXT(stored=True),
        keywords       = KEYWORD(stored=True, commas=True, scorable=True),
        discipline     = ID(stored=True),
        project_type   = ID(stored=True),
        category       = ID(stored=True),
        phase          = ID(stored=True),
        file_extension = ID(stored=True),
        project_id     = NUMERIC(stored=True, numtype=int),
        file_size      = NUMERIC(stored=True, numtype=int),
        created_at     = DATETIME(stored=True),
        stored_path    = ID(stored=True),
        is_deleted     = BOOLEAN(stored=True),
    )


# ═══════════════════════════════════════════════════════════════════════════
# Whoosh search engine
# ═══════════════════════════════════════════════════════════════════════════

class WhooshSearchEngine(BaseSearchEngine):
    """
    Embedded full-text search backed by Whoosh.

    Thread safety: Whoosh writers are not thread-safe.  For multi-process
    deployments, use AsyncWriter or switch to Elasticsearch.
    """

    def __init__(self, index_dir: Optional[Path] = None) -> None:
        self._dir = index_dir or settings.search_index_dir
        self._ix  = None
        if _HAS_WHOOSH:
            self._ix = self._open_or_create()

    def _open_or_create(self):
        self._dir.mkdir(parents=True, exist_ok=True)
        if _whoosh_index.exists_in(str(self._dir)):
            try:
                ix = _whoosh_index.open_dir(str(self._dir))
                logger.info("Whoosh index opened at %s", self._dir)
                return ix
            except Exception as exc:
                logger.warning("Index corrupt (%s) – recreating", exc)
        ix = _whoosh_index.create_in(str(self._dir), _make_whoosh_schema())
        logger.info("Whoosh index created at %s", self._dir)
        return ix

    # ── Indexing ───────────────────────────────────────────────────────────

    def index_file(self, file_record) -> None:
        if not _HAS_WHOOSH or self._ix is None:
            return
        try:
            writer = self._ix.writer()
            writer.update_document(
                file_id        = str(file_record.id),
                filename       = file_record.original_filename,
                extracted_text = file_record.extracted_text or "",
                summary        = file_record.summary or "",
                keywords       = file_record.keywords or "",
                discipline     = (file_record.discipline.value
                                  if file_record.discipline else ""),
                project_type   = (file_record.project_type.value
                                  if file_record.project_type else ""),
                category       = (file_record.category.value
                                  if file_record.category else ""),
                phase          = (file_record.phase.value
                                  if file_record.phase else ""),
                file_extension = file_record.file_extension or "",
                project_id     = file_record.project_id or 0,
                file_size      = file_record.file_size_bytes or 0,
                created_at     = file_record.created_at or datetime.utcnow(),
                stored_path    = file_record.stored_path or "",
                is_deleted     = file_record.is_deleted or False,
            )
            writer.commit()
        except Exception as exc:
            logger.error("Failed to index file_id=%s: %s", file_record.id, exc)

    def remove_file(self, file_id: int) -> None:
        if not _HAS_WHOOSH or self._ix is None:
            return
        try:
            writer = self._ix.writer()
            writer.delete_by_term("file_id", str(file_id))
            writer.commit()
        except Exception as exc:
            logger.error("Failed to remove file_id=%d from index: %s", file_id, exc)

    def rebuild(self, db_session) -> int:
        if not _HAS_WHOOSH or self._ix is None:
            return 0
        from constructiq.core.models import FileRecord
        writer = self._ix.writer()
        count  = 0
        try:
            for rec in db_session.query(FileRecord).all():
                writer.update_document(
                    file_id        = str(rec.id),
                    filename       = rec.original_filename,
                    extracted_text = rec.extracted_text or "",
                    summary        = rec.summary or "",
                    keywords       = rec.keywords or "",
                    discipline     = rec.discipline.value if rec.discipline else "",
                    project_type   = rec.project_type.value if rec.project_type else "",
                    category       = rec.category.value if rec.category else "",
                    phase          = rec.phase.value if rec.phase else "",
                    file_extension = rec.file_extension or "",
                    project_id     = rec.project_id or 0,
                    file_size      = rec.file_size_bytes or 0,
                    created_at     = rec.created_at or datetime.utcnow(),
                    stored_path    = rec.stored_path or "",
                    is_deleted     = rec.is_deleted or False,
                )
                count += 1
            writer.commit()
            logger.info("Index rebuilt: %d documents", count)
        except Exception as exc:
            writer.cancel()
            logger.error("Index rebuild failed: %s", exc)
        return count

    # ── Search ─────────────────────────────────────────────────────────────

    def search(self, query: SearchQuery) -> List[SearchResult]:
        if not _HAS_WHOOSH or self._ix is None:
            return []

        results: List[SearchResult] = []

        try:
            with self._ix.searcher() as searcher:
                # ── Build text query ──────────────────────────────────────
                if query.query_text.strip():
                    parser = MultifieldParser(
                        ["filename", "keywords", "summary", "extracted_text"],
                        schema=self._ix.schema,
                        group=AndGroup,
                    )
                    main_q = parser.parse(query.query_text)
                else:
                    main_q = Every()

                # ── Build filters ─────────────────────────────────────────
                filters = []
                if not query.include_deleted:
                    filters.append(Term("is_deleted", False))
                if query.discipline:
                    filters.append(Term("discipline",   query.discipline))
                if query.project_type:
                    filters.append(Term("project_type", query.project_type))
                if query.category:
                    filters.append(Term("category",     query.category))
                if query.phase:
                    filters.append(Term("phase",        query.phase))
                if query.file_extension:
                    ext = query.file_extension
                    if not ext.startswith("."):
                        ext = f".{ext}"
                    filters.append(Term("file_extension", ext.lower()))
                if query.date_from or query.date_to:
                    filters.append(DateRange("created_at", query.date_from, query.date_to))

                combined = And([main_q] + filters) if filters else main_q

                # ── Execute ───────────────────────────────────────────────
                hits = searcher.search(combined, limit=query.limit, terms=True)
                hits.fragmenter = ContextFragmenter(
                    maxchars=int(settings.search.get("highlight_max_chars", 300)),
                    surround=60,
                )
                hits.formatter = HtmlFormatter(tagname="mark")

                for hit in hits:
                    highlight = ""
                    try:
                        highlight = (hit.highlights("extracted_text")
                                     or hit.highlights("summary")
                                     or hit.highlights("filename"))
                    except Exception:
                        pass

                    results.append(SearchResult(
                        file_id        = int(hit["file_id"]),
                        filename       = hit["filename"],
                        discipline     = hit.get("discipline", ""),
                        project_type   = hit.get("project_type", ""),
                        category       = hit.get("category", ""),
                        phase          = hit.get("phase", ""),
                        file_extension = hit.get("file_extension", ""),
                        stored_path    = hit.get("stored_path", ""),
                        created_at     = hit.get("created_at"),
                        score          = round(float(hit.score), 4),
                        highlights     = highlight,
                        summary        = hit.get("summary", ""),
                        keywords       = hit.get("keywords", ""),
                    ))

        except Exception as exc:
            logger.error("Search error (query=%r): %s", query.query_text, exc)

        return results


# ═══════════════════════════════════════════════════════════════════════════
# Semantic search engine (FAISS + sentence-transformers)
# ═══════════════════════════════════════════════════════════════════════════

class SemanticSearchEngine(BaseSearchEngine):
    """
    Vector similarity search using FAISS.

    Requires:  pip install faiss-cpu sentence-transformers
    The embedding model is loaded once and cached in memory.
    The FAISS index is persisted to disk and rebuilt on demand.
    """

    def __init__(self) -> None:
        self._model       = None
        self._faiss_idx   = None
        self._id_map:  List[int] = []      # position → file_record_id
        self._dim:     int = 384           # all-MiniLM-L6-v2 dimension
        self._index_path = settings.faiss_index_path

        if _HAS_FAISS:
            self._load_model()
            self._load_index()

    def _load_model(self) -> None:
        model_name = settings.search.get("embedding_model", "all-MiniLM-L6-v2")
        try:
            self._model = SentenceTransformer(model_name)
            logger.info("Embedding model '%s' loaded", model_name)
        except Exception as exc:
            logger.error("Could not load embedding model: %s", exc)

    def _load_index(self) -> None:
        idx_file  = self._index_path / "faiss.index"
        ids_file  = self._index_path / "id_map.npy"
        if idx_file.exists() and ids_file.exists():
            try:
                self._faiss_idx = faiss.read_index(str(idx_file))
                self._id_map    = np.load(str(ids_file)).tolist()
                logger.info("FAISS index loaded – %d vectors", self._faiss_idx.ntotal)
                return
            except Exception as exc:
                logger.warning("FAISS index load failed: %s", exc)
        # Create empty flat L2 index
        self._faiss_idx = faiss.IndexFlatL2(self._dim)
        self._id_map    = []

    def _save_index(self) -> None:
        if self._faiss_idx is None:
            return
        self._index_path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._faiss_idx, str(self._index_path / "faiss.index"))
        np.save(str(self._index_path / "id_map.npy"), np.array(self._id_map))

    def _embed(self, text: str) -> Optional["np.ndarray"]:
        if self._model is None or not text.strip():
            return None
        try:
            vec = self._model.encode([text], convert_to_numpy=True, normalize_embeddings=True)
            return vec.astype("float32")
        except Exception as exc:
            logger.warning("Embedding failed: %s", exc)
            return None

    def index_file(self, file_record) -> None:
        if not _HAS_FAISS or self._faiss_idx is None:
            return
        text = " ".join(filter(None, [
            file_record.original_filename,
            file_record.summary or "",
            file_record.keywords or "",
            (file_record.extracted_text or "")[:2000],
        ]))
        vec = self._embed(text)
        if vec is None:
            return
        self._faiss_idx.add(vec)
        self._id_map.append(file_record.id)
        self._save_index()

    def remove_file(self, file_id: int) -> None:
        # FAISS flat index doesn't support deletion; mark in id_map as -1
        if file_id in self._id_map:
            idx = self._id_map.index(file_id)
            self._id_map[idx] = -1   # tombstone

    def search(self, query: SearchQuery) -> List[SearchResult]:
        if not _HAS_FAISS or self._faiss_idx is None or not query.query_text:
            return []

        vec = self._embed(query.query_text)
        if vec is None:
            return []

        k = min(query.limit * 2, max(self._faiss_idx.ntotal, 1))
        distances, indices = self._faiss_idx.search(vec, k)

        results = []
        for dist, pos in zip(distances[0], indices[0]):
            if pos < 0 or pos >= len(self._id_map):
                continue
            fid = self._id_map[pos]
            if fid == -1:   # tombstoned
                continue
            score = float(1.0 / (1.0 + dist))   # convert L2 distance to similarity
            results.append(SearchResult(
                file_id  = fid,
                filename = f"file_id:{fid}",   # caller enriches from DB
                score    = round(score, 4),
            ))
            if len(results) >= query.limit:
                break

        return results

    def rebuild(self, db_session) -> int:
        if not _HAS_FAISS:
            return 0
        from constructiq.core.models import FileRecord
        self._faiss_idx = faiss.IndexFlatL2(self._dim)
        self._id_map    = []
        count = 0
        for rec in db_session.query(FileRecord).filter_by(is_deleted=False).all():
            self.index_file(rec)
            count += 1
        logger.info("FAISS index rebuilt: %d vectors", count)
        return count


# ═══════════════════════════════════════════════════════════════════════════
# Hybrid engine  (Whoosh + FAISS with score fusion)
# ═══════════════════════════════════════════════════════════════════════════

class HybridSearchEngine(BaseSearchEngine):
    """
    Reciprocal Rank Fusion of Whoosh keyword results and FAISS semantic results.

    Falls back to Whoosh-only when FAISS is unavailable.
    """

    def __init__(self) -> None:
        self._whoosh   = WhooshSearchEngine()
        self._semantic = SemanticSearchEngine() if _HAS_FAISS else None

    def index_file(self, file_record) -> None:
        self._whoosh.index_file(file_record)
        if self._semantic:
            self._semantic.index_file(file_record)

    def remove_file(self, file_id: int) -> None:
        self._whoosh.remove_file(file_id)
        if self._semantic:
            self._semantic.remove_file(file_id)

    def rebuild(self, db_session) -> int:
        n = self._whoosh.rebuild(db_session)
        if self._semantic:
            self._semantic.rebuild(db_session)
        return n

    def search(self, query: SearchQuery) -> List[SearchResult]:
        whoosh_hits = self._whoosh.search(query)

        if self._semantic is None or not query.query_text.strip():
            return whoosh_hits

        sem_hits = self._semantic.search(query)

        # ── Reciprocal Rank Fusion ────────────────────────────────────────
        RRF_K = 60
        fused: Dict[int, float] = {}

        for rank, r in enumerate(whoosh_hits):
            fused[r.file_id] = fused.get(r.file_id, 0.0) + 1.0 / (RRF_K + rank + 1)

        for rank, r in enumerate(sem_hits):
            fused[r.file_id] = fused.get(r.file_id, 0.0) + 1.0 / (RRF_K + rank + 1)

        # Build merged result set (preserve metadata from Whoosh where available)
        whoosh_map = {r.file_id: r for r in whoosh_hits}
        merged = []
        for fid, rrf_score in sorted(fused.items(), key=lambda x: -x[1]):
            if fid in whoosh_map:
                r = whoosh_map[fid]
                r.score = round(rrf_score, 4)
                merged.append(r)
            else:
                merged.append(SearchResult(
                    file_id = fid,
                    filename = f"file_id:{fid}",
                    score   = round(rrf_score, 4),
                ))

        return merged[: query.limit]


# ═══════════════════════════════════════════════════════════════════════════
# Singleton factory
# ═══════════════════════════════════════════════════════════════════════════

_engine_instance: Optional[BaseSearchEngine] = None


def get_search_engine() -> BaseSearchEngine:
    """
    Return the singleton search engine (lazy init).

    Backend is driven by settings.search.backend:
      "whoosh"        → WhooshSearchEngine
      "hybrid"        → HybridSearchEngine (Whoosh + FAISS)
      "elasticsearch" → stub (extend as needed)
    """
    global _engine_instance
    if _engine_instance is None:
        semantic_enabled = settings.search.get("semantic_search_enabled", False)
        backend          = settings.search.get("backend", "whoosh")

        if semantic_enabled or backend == "hybrid":
            _engine_instance = HybridSearchEngine()
            logger.info("Search engine: Hybrid (Whoosh + FAISS)")
        else:
            _engine_instance = WhooshSearchEngine()
            logger.info("Search engine: Whoosh (keyword)")

    return _engine_instance
