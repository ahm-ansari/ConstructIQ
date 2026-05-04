"""
constructiq/ai/ai_classifier.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
AI-powered classification engine for ConstructIQ.

Architecture
------------
Three pluggable classifier backends that can be combined:

  1. RuleClassifier   – config-driven keyword scoring (zero deps, always available)
  2. MLClassifier     – scikit-learn TF-IDF + LogisticRegression (trained on-demand)
  3. EnsembleClassifier – blends Rule + ML scores via weighted average

Classification axes (independent for each file)
  • Discipline   → Civil / Mechanical / Electrical / HVAC / Plumbing
  • Project Type → Residential / Commercial / Apartments / Hotels / …
  • Category     → Drawings / Reports / Safety / Approvals / …
  • Phase        → Planning / Design / Procurement / Execution / Completion

NLP helpers
  • Keyword extraction   – TF-IDF frequency + RAKE-style phrase scoring
  • Document summarisation – extractive (top-N sentences by score)
"""

from __future__ import annotations

import pickle
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from constructiq.core.logger import get_logger
from constructiq.core.settings import get_settings
from constructiq.ingestion.ingestion_engine import FileIngestPayload

logger   = get_logger("ai.classifier")
settings = get_settings()

# ── Optional ML deps ─────────────────────────────────────────────────────────
try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import LabelEncoder
    _HAS_SKLEARN = True
except ImportError:
    _HAS_SKLEARN = False
    logger.warning("scikit-learn not installed – ML classifier unavailable")


# ═══════════════════════════════════════════════════════════════════════════
# Result container
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class ClassificationResult:
    """Full AI output for one file."""
    discipline:         str   = "Unknown"
    discipline_conf:    float = 0.0          # 0.0 – 1.0
    project_type:       str   = "Others"
    project_type_conf:  float = 0.0
    category:           str   = "Uncategorized"
    category_conf:      float = 0.0
    phase:              str   = "Unknown"
    phase_conf:         float = 0.0
    keywords:           List[str] = field(default_factory=list)
    summary:            str   = ""
    backend_used:       str   = "rules"


# ═══════════════════════════════════════════════════════════════════════════
# NLP helpers
# ═══════════════════════════════════════════════════════════════════════════

_STOPWORDS = frozenset({
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of",
    "with", "by", "from", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could", "should",
    "may", "might", "shall", "this", "that", "these", "those", "it", "its", "as",
    "not", "no", "if", "than", "then", "so", "page", "date", "rev", "sheet",
    "drawing", "number", "project", "name", "file", "document", "dwg", "pdf",
})


def extract_keywords(text: str, top_n: int = 25) -> List[str]:
    """
    Extract top-N keywords using TF-IDF when sklearn is available,
    otherwise falls back to a token-frequency approach.
    """
    if not text.strip():
        return []

    if _HAS_SKLEARN:
        try:
            sentences = [s.strip() for s in re.split(r"[.\n]", text) if len(s.strip()) > 15]
            if len(sentences) < 2:
                return _freq_keywords(text, top_n)

            vec    = TfidfVectorizer(
                max_features = top_n * 3,
                stop_words   = "english",
                ngram_range  = (1, 2),
                min_df       = 1,
                sublinear_tf = True,
            )
            mat    = vec.fit_transform(sentences)
            scores = mat.sum(axis=0).A1
            names  = vec.get_feature_names_out()
            idx    = scores.argsort()[::-1]
            return [names[i] for i in idx[:top_n]]
        except Exception:
            pass

    return _freq_keywords(text, top_n)


def _freq_keywords(text: str, top_n: int) -> List[str]:
    """Simple token-frequency fallback keyword extractor."""
    tokens = re.findall(r"[a-zA-Z]{3,}", text.lower())
    freq: Dict[str, int] = {}
    for t in tokens:
        if t not in _STOPWORDS:
            freq[t] = freq.get(t, 0) + 1
    return [w for w, _ in sorted(freq.items(), key=lambda x: -x[1])[:top_n]]


def summarise(text: str, max_sentences: int = 3) -> str:
    """
    Extractive summarisation: score sentences by keyword density
    and return the top-N most informative ones in original order.
    """
    if not text.strip():
        return ""

    # Split into sentences
    raw_sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    sentences = [s.strip() for s in raw_sentences if len(s.strip()) > 30]
    if not sentences:
        return text[:300]

    if len(sentences) <= max_sentences:
        return " ".join(sentences[:max_sentences])

    # Score by word richness (non-stopword density)
    def _score(s: str) -> float:
        words  = re.findall(r"[a-zA-Z]{3,}", s.lower())
        useful = sum(1 for w in words if w not in _STOPWORDS)
        return useful / max(len(words), 1)

    scored = sorted(enumerate(sentences), key=lambda x: -_score(x[1]))
    top_idx = sorted(i for i, _ in scored[:max_sentences])
    return " ".join(sentences[i] for i in top_idx)


# ═══════════════════════════════════════════════════════════════════════════
# Keyword scorer (shared by rule classifiers)
# ═══════════════════════════════════════════════════════════════════════════

class _KeywordScorer:
    """
    Score text against a config rules dict using weighted pattern matching.

    Scoring weights
    ---------------
      Extension match     +60
      Filename keyword    +30 per hit
      Path keyword        +20 per hit
      Text keyword        +5  per hit (capped at 8 hits → max +40)
    """

    def __init__(self, rules: Dict[str, dict]) -> None:
        self._rules = rules
        self._patterns: Dict[str, List[re.Pattern]] = {}
        self._path_patterns: Dict[str, List[re.Pattern]] = {}
        for label, data in rules.items():
            self._patterns[label] = [
                re.compile(r"\b" + re.escape(kw.lower()) + r"\b")
                for kw in data.get("keywords", [])
            ]
            self._path_patterns[label] = [
                re.compile(r"\b" + re.escape(kw.lower()) + r"\b")
                for kw in data.get("path_keywords", [])
            ]

    def score_all(
        self,
        text: str,
        filename: str,
        extension: str,
        path_parts: List[str],
    ) -> Dict[str, float]:
        lc_text     = text.lower()
        lc_filename = filename.lower()
        lc_ext      = extension.lower()
        lc_path     = " ".join(p.lower() for p in path_parts)

        scores: Dict[str, float] = {}

        for label, data in self._rules.items():
            s = 0.0
            weight = float(data.get("weight", 1.0))

            # Extension bonus
            ext_list = [e.lower() for e in data.get("extensions", [])]
            if ext_list and lc_ext in ext_list:
                s += 60

            # Keyword patterns
            text_hits = 0
            for pat in self._patterns.get(label, []):
                if pat.search(lc_filename):
                    s += 30
                if text_hits < 8 and pat.search(lc_text):
                    s += 5
                    text_hits += 1

            # Path patterns
            for pat in self._path_patterns.get(label, []):
                if pat.search(lc_path):
                    s += 20

            scores[label] = s * weight

        return scores

    def best(
        self,
        text: str,
        filename: str,
        extension: str,
        path_parts: List[str],
        default: str,
    ) -> Tuple[str, float]:
        """Return (best_label, confidence 0.0–1.0)."""
        scores = self.score_all(text, filename, extension, path_parts)
        if not scores:
            return default, 0.0

        ranked = sorted(scores.items(), key=lambda x: -x[1])
        top_label, top_score = ranked[0]

        if top_score <= 0:
            return default, 0.0

        second = ranked[1][1] if len(ranked) > 1 else 0.0
        # Normalise to [0, 1] – crude but effective
        max_possible = 60 + 30 + 40 + 20 * 3    # ≈ 210
        raw_conf = (top_score / max_possible) * 0.7 + ((top_score - second) / max_possible) * 0.3
        return top_label, min(1.0, round(raw_conf, 3))


# ═══════════════════════════════════════════════════════════════════════════
# Base classifier interface
# ═══════════════════════════════════════════════════════════════════════════

class BaseClassifier(ABC):
    """All classifiers implement this interface."""

    @abstractmethod
    def classify(
        self,
        payload: FileIngestPayload,
        project_name: Optional[str] = None,
    ) -> ClassificationResult:
        ...

    def bulk_classify(
        self,
        payloads: List[FileIngestPayload],
        project_name: Optional[str] = None,
    ) -> List[Tuple[FileIngestPayload, ClassificationResult]]:
        return [(p, self.classify(p, project_name)) for p in payloads]


# ═══════════════════════════════════════════════════════════════════════════
# Rule-based classifier
# ═══════════════════════════════════════════════════════════════════════════

class RuleClassifier(BaseClassifier):
    """
    Pure config-driven classifier.  Zero ML deps required.
    Reads rules from settings.yaml at construction time.
    """

    def __init__(self) -> None:
        self._disc_scorer   = _KeywordScorer(settings.discipline_rules)
        self._type_scorer   = _KeywordScorer(settings.project_type_rules)
        self._cat_scorer    = _KeywordScorer(settings.category_rules)
        self._phase_scorer  = _KeywordScorer(settings.phase_rules)
        top_n    = int(settings.ai.get("keyword_top_n", 25))
        max_sent = int(settings.ai.get("summary_max_sentences", 3))
        self._top_n    = top_n
        self._max_sent = max_sent

    def classify(
        self,
        payload: FileIngestPayload,
        project_name: Optional[str] = None,
    ) -> ClassificationResult:
        text   = payload.extracted_text or ""
        fname  = payload.original_filename
        ext    = payload.file_extension
        parts  = list(payload.original_path.parts)
        if project_name:
            parts.append(project_name)

        disc,  disc_conf  = self._disc_scorer.best(text, fname, ext, parts, "Unknown")
        ptype, ptype_conf = self._type_scorer.best(text, fname, ext, parts, "Others")
        cat,   cat_conf   = self._cat_scorer.best(text, fname, ext, parts, "Uncategorized")
        phase, phase_conf = self._phase_scorer.best(text, fname, ext, parts, "Unknown")

        kws     = extract_keywords(text, self._top_n)
        summary = summarise(text, self._max_sent) if settings.ai.get("summarization_enabled", True) else ""

        result = ClassificationResult(
            discipline        = disc,
            discipline_conf   = disc_conf,
            project_type      = ptype,
            project_type_conf = ptype_conf,
            category          = cat,
            category_conf     = cat_conf,
            phase             = phase,
            phase_conf        = phase_conf,
            keywords          = kws,
            summary           = summary,
            backend_used      = "rules",
        )
        logger.debug(
            "Rule classified: %s → disc=%s(%.2f) cat=%s(%.2f)",
            fname, disc, disc_conf, cat, cat_conf,
        )
        return result


# ═══════════════════════════════════════════════════════════════════════════
# ML classifier  (scikit-learn)
# ═══════════════════════════════════════════════════════════════════════════

class MLClassifier(BaseClassifier):
    """
    TF-IDF + Logistic Regression multi-label classifier.

    Trains on labelled data (list of FileIngestPayload + ClassificationResult)
    and can persist/load a model file via pickle.

    When the model has insufficient training data or low confidence,
    it transparently falls back to the RuleClassifier.
    """

    def __init__(self) -> None:
        self._rule_fallback = RuleClassifier()
        self._models: Dict[str, Any] = {}       # axis → fitted Pipeline
        self._threshold = float(settings.ai.get("ml_confidence_threshold", 0.55))
        self._min_text  = int(settings.ai.get("min_text_length_for_ml", 50))
        self._model_path = settings.ml_model_path
        self._load_models()

    def _load_models(self) -> None:
        if self._model_path.exists():
            try:
                with open(self._model_path, "rb") as fh:
                    self._models = pickle.load(fh)
                logger.info("ML models loaded from %s", self._model_path)
            except Exception as exc:
                logger.warning("Could not load ML models: %s", exc)
                self._models = {}

    def save_models(self) -> None:
        self._model_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._model_path, "wb") as fh:
            pickle.dump(self._models, fh)
        logger.info("ML models saved to %s", self._model_path)

    def train(
        self,
        training_data: List[Tuple[str, Dict[str, str]]],
    ) -> Dict[str, float]:
        """
        Train one Pipeline per axis.

        Parameters
        ----------
        training_data : list of (text, labels_dict)
            labels_dict keys: discipline, project_type, category, phase

        Returns
        -------
        dict of axis → training accuracy
        """
        if not _HAS_SKLEARN:
            raise RuntimeError("scikit-learn not installed")

        axes = ["discipline", "project_type", "category", "phase"]
        texts  = [t for t, _ in training_data]
        accuracy: Dict[str, float] = {}

        for axis in axes:
            labels = [labels.get(axis, "Unknown") for _, labels in training_data]
            if len(set(labels)) < 2:
                logger.warning("Axis '%s' has only one unique label – skipping", axis)
                continue

            pipe = Pipeline([
                ("tfidf", TfidfVectorizer(
                    ngram_range = (1, 2),
                    max_features = 5000,
                    sublinear_tf = True,
                    stop_words = "english",
                )),
                ("clf", LogisticRegression(
                    C = 1.0,
                    max_iter = 500,
                    class_weight = "balanced",
                    multi_class = "multinomial",
                    solver = "lbfgs",
                )),
            ])
            pipe.fit(texts, labels)
            train_acc = pipe.score(texts, labels)
            self._models[axis] = pipe
            accuracy[axis] = train_acc
            logger.info("Trained %s classifier – accuracy=%.3f", axis, train_acc)

        self.save_models()
        return accuracy

    def _predict_axis(self, axis: str, text: str) -> Tuple[str, float]:
        if axis not in self._models:
            return "Unknown", 0.0
        pipe = self._models[axis]
        try:
            proba = pipe.predict_proba([text])[0]
            best_idx = proba.argmax()
            return pipe.classes_[best_idx], float(proba[best_idx])
        except Exception:
            return "Unknown", 0.0

    def classify(
        self,
        payload: FileIngestPayload,
        project_name: Optional[str] = None,
    ) -> ClassificationResult:
        text = payload.extracted_text or ""

        # Fall back to rules if text too short or no models loaded
        if len(text) < self._min_text or not self._models:
            result = self._rule_fallback.classify(payload, project_name)
            result.backend_used = "rules_fallback"
            return result

        disc,  disc_conf  = self._predict_axis("discipline",   text)
        ptype, ptype_conf = self._predict_axis("project_type", text)
        cat,   cat_conf   = self._predict_axis("category",     text)
        phase, phase_conf = self._predict_axis("phase",        text)

        # For low-confidence predictions, blend with rule output
        rule_result = self._rule_fallback.classify(payload, project_name)

        def _blend(ml_label, ml_conf, rule_label, rule_conf, axis):
            if ml_conf >= self._threshold:
                return ml_label, ml_conf
            if rule_conf > ml_conf:
                return rule_label, rule_conf
            return ml_label, ml_conf

        disc,  disc_conf  = _blend(disc,  disc_conf,  rule_result.discipline,   rule_result.discipline_conf,   "discipline")
        ptype, ptype_conf = _blend(ptype, ptype_conf, rule_result.project_type, rule_result.project_type_conf, "project_type")
        cat,   cat_conf   = _blend(cat,   cat_conf,   rule_result.category,     rule_result.category_conf,     "category")
        phase, phase_conf = _blend(phase, phase_conf, rule_result.phase,        rule_result.phase_conf,        "phase")

        return ClassificationResult(
            discipline        = disc,
            discipline_conf   = disc_conf,
            project_type      = ptype,
            project_type_conf = ptype_conf,
            category          = cat,
            category_conf     = cat_conf,
            phase             = phase,
            phase_conf        = phase_conf,
            keywords          = rule_result.keywords,
            summary           = rule_result.summary,
            backend_used      = "ml",
        )


# ═══════════════════════════════════════════════════════════════════════════
# Ensemble classifier (Rule + ML fusion)
# ═══════════════════════════════════════════════════════════════════════════

class EnsembleClassifier(BaseClassifier):
    """
    Weighted ensemble of RuleClassifier and MLClassifier.

    When the ML model is unavailable, transparently degrades to rules-only.
    """

    def __init__(self, rule_weight: float = 0.4, ml_weight: float = 0.6) -> None:
        self._rule  = RuleClassifier()
        self._ml    = MLClassifier()
        self._rw    = rule_weight
        self._mw    = ml_weight

    def classify(
        self,
        payload: FileIngestPayload,
        project_name: Optional[str] = None,
    ) -> ClassificationResult:
        r = self._rule.classify(payload, project_name)
        m = self._ml.classify(payload, project_name)

        def _fuse(r_label, r_conf, m_label, m_conf) -> Tuple[str, float]:
            """Weighted vote – if labels agree, pool confidences."""
            if r_label == m_label:
                fused_conf = min(1.0, r_conf * self._rw + m_conf * self._mw)
                return r_label, fused_conf
            # Labels disagree: pick the one with higher weighted confidence
            r_weighted = r_conf * self._rw
            m_weighted = m_conf * self._mw
            if m_weighted >= r_weighted:
                return m_label, m_conf
            return r_label, r_conf

        disc,  dc = _fuse(r.discipline,   r.discipline_conf,   m.discipline,   m.discipline_conf)
        ptype, pc = _fuse(r.project_type, r.project_type_conf, m.project_type, m.project_type_conf)
        cat,   cc = _fuse(r.category,     r.category_conf,     m.category,     m.category_conf)
        phase, hc = _fuse(r.phase,        r.phase_conf,        m.phase,        m.phase_conf)

        return ClassificationResult(
            discipline        = disc,  discipline_conf   = dc,
            project_type      = ptype, project_type_conf = pc,
            category          = cat,   category_conf     = cc,
            phase             = phase, phase_conf        = hc,
            keywords          = r.keywords,
            summary           = r.summary,
            backend_used      = "ensemble",
        )

    @property
    def ml_classifier(self) -> MLClassifier:
        return self._ml


# ═══════════════════════════════════════════════════════════════════════════
# Factory / singleton
# ═══════════════════════════════════════════════════════════════════════════

_classifier_instance: Optional[BaseClassifier] = None


def get_classifier() -> BaseClassifier:
    """
    Return the singleton classifier (lazy init).

    Backend is selected by settings.ai.classifier_backend:
      "rules"    → RuleClassifier
      "ml"       → MLClassifier
      "ensemble" → EnsembleClassifier  (default)
    """
    global _classifier_instance
    if _classifier_instance is None:
        backend = settings.ai.get("classifier_backend", "ensemble")
        if backend == "rules":
            _classifier_instance = RuleClassifier()
        elif backend == "ml":
            _classifier_instance = MLClassifier()
        else:
            _classifier_instance = EnsembleClassifier()
        logger.info("Classifier initialised – backend=%s", backend)
    return _classifier_instance
