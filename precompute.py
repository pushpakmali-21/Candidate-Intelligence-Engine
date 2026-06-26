"""Offline embedding pre-computation for the full candidate pool."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from feature_extractor import build_candidate_text, stream_candidates
from jd_parser import JD_INTENT
from semantic_matcher import MODEL_NAME

DEFAULT_OUTPUT = Path("embeddings")


def precompute(candidates_path: str, output_dir: str = "embeddings") -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    model = SentenceTransformer(MODEL_NAME)
    candidate_ids: list[str] = []
    texts: list[str] = []

    for candidate in stream_candidates(candidates_path):
        candidate_ids.append(candidate["candidate_id"])
        texts.append(build_candidate_text(candidate))

    print(f"Embedding {len(texts)} candidates...")
    embeddings = model.encode(texts, batch_size=256, show_progress_bar=True)

    np.save(output / "candidate_embeddings.npy", embeddings)
    with open(output / "candidate_ids.json", "w", encoding="utf-8") as handle:
        json.dump(candidate_ids, handle)

    jd_text = " ".join(JD_INTENT["technical_domains"] + JD_INTENT["required_skills"])
    jd_embedding = model.encode([jd_text])[0]
    np.save(output / "jd_embedding.npy", jd_embedding)

    print(f"Done. Saved embeddings to {output}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Precompute candidate embeddings")
    parser.add_argument(
        "--candidates",
        default="India_runs_data_and_ai_challenge/candidates.jsonl",
        help="Path to candidates JSONL",
    )
    parser.add_argument(
        "--output-dir",
        default="embeddings",
        help="Directory for embedding artifacts",
    )
    args = parser.parse_args()
    precompute(args.candidates, args.output_dir)
