"""Pre-computed or inline MiniLM embedding similarity scoring."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from feature_extractor import build_candidate_text
from jd_parser import JD_INTENT

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_EMBEDDINGS_DIR = Path("embeddings")


class SemanticMatcher:
    """Load precomputed embeddings or encode candidates inline for small pools."""

    def __init__(self, embeddings_dir: str | Path = DEFAULT_EMBEDDINGS_DIR):
        self.embeddings_dir = Path(embeddings_dir)
        self.mode = "inline"
        self._model = None
        self._embeddings: np.ndarray | None = None
        self._id_to_idx: dict[str, int] = {}
        self._jd_embedding: np.ndarray | None = None
        self._inline_cache: dict[str, np.ndarray] = {}

        emb_path = self.embeddings_dir / "candidate_embeddings.npy"
        ids_path = self.embeddings_dir / "candidate_ids.json"
        jd_path = self.embeddings_dir / "jd_embedding.npy"

        if emb_path.exists() and ids_path.exists() and jd_path.exists():
            self._embeddings = np.load(emb_path)
            with open(ids_path, encoding="utf-8") as handle:
                ids = json.load(handle)
            self._id_to_idx = {cid: i for i, cid in enumerate(ids)}
            self._jd_embedding = np.load(jd_path).reshape(1, -1)
            self.mode = "precomputed"

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(MODEL_NAME)
        return self._model

    def _ensure_jd_embedding(self) -> np.ndarray:
        if self._jd_embedding is None:
            try:
                jd_text = " ".join(
                    JD_INTENT["technical_domains"] + JD_INTENT["required_skills"]
                )
                self._jd_embedding = self.model.encode([jd_text])[0].reshape(1, -1)
            except Exception:
                self._jd_embedding = np.zeros((1, 384))
        return self._jd_embedding

    def _lexical_fallback(self, candidate_text: str) -> float:
        """Keyword overlap fallback when sentence-transformers is unavailable."""
        jd_tokens = set(
            token.lower()
            for token in (
                JD_INTENT["technical_domains"] + JD_INTENT["required_skills"]
            )
            for token in token.replace("/", " ").split()
        )
        text_tokens = set(candidate_text.lower().split())
        if not jd_tokens:
            return 0.5
        overlap = len(jd_tokens & text_tokens) / len(jd_tokens)
        return float(min(1.0, 0.3 + overlap * 0.7))

    def score(self, candidate_id: str, candidate_text: str | None = None) -> float:
        if self.mode == "precomputed":
            idx = self._id_to_idx.get(candidate_id)
            if idx is None:
                return 0.5
            vec = self._embeddings[idx].reshape(1, -1)
            sim = cosine_similarity(vec, self._jd_embedding)[0][0]
            return float(np.clip(sim, 0.0, 1.0))

        if candidate_text is None:
            return 0.5

        if candidate_id not in self._inline_cache:
            try:
                self._inline_cache[candidate_id] = self.model.encode([candidate_text])[0]
            except Exception:
                return self._lexical_fallback(candidate_text)

        vec = self._inline_cache[candidate_id].reshape(1, -1)
        jd_vec = self._ensure_jd_embedding()
        sim = cosine_similarity(vec, jd_vec)[0][0]
        return float(np.clip(sim, 0.0, 1.0))

    def score_candidate(self, candidate: dict) -> float:
        return self.score(candidate["candidate_id"], build_candidate_text(candidate))
