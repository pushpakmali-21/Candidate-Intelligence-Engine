"""CLI entry point for candidate ranking."""

from __future__ import annotations

import argparse
import csv
import heapq
from pathlib import Path

from feature_extractor import build_candidate_text, extract_features, stream_candidates
from honeypot import is_honeypot
from jd_parser import JD_INTENT
from reasoning import generate_reasoning
from scorer import compute_base_score
from semantic_matcher import SemanticMatcher
from signals import behavioral_multiplier


def rank_candidates(
    candidates_path: str,
    output_path: str,
    *,
    top_k: int = 100,
    heap_size: int = 150,
    embeddings_dir: str = "embeddings",
) -> list[dict]:
    matcher = SemanticMatcher(embeddings_dir=embeddings_dir)
    heap: list[tuple[float, str, dict]] = []

    for raw in stream_candidates(candidates_path):
        if is_honeypot(raw):
            continue

        features = extract_features(raw)
        candidate_text = build_candidate_text(raw)
        base = compute_base_score(features, JD_INTENT, matcher, candidate_text)
        multiplier = behavioral_multiplier(features)
        final = base * multiplier

        heapq.heappush(heap, (final, features["candidate_id"], features))
        if len(heap) > heap_size:
            heapq.heappop(heap)

    ranked = sorted(heap, key=lambda item: (-item[0], item[1]))[:top_k]

    rows = []
    for rank, (score, _cid, features) in enumerate(ranked, start=1):
        reasoning = generate_reasoning(features, rank, score, JD_INTENT)
        rows.append(
            {
                "candidate_id": features["candidate_id"],
                "rank": rank,
                "score": round(score, 4),
                "reasoning": reasoning,
            }
        )

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["candidate_id", "rank", "score", "reasoning"]
        )
        writer.writeheader()
        writer.writerows(rows)

    return rows


def main(candidates_path: str, output_path: str, embeddings_dir: str = "embeddings") -> None:
    rows = rank_candidates(candidates_path, output_path, embeddings_dir=embeddings_dir)
    print(f"Written {len(rows)} rows to {output_path}")
    if rows:
        print(f"Top: {rows[0]['candidate_id']} (score={rows[0]['score']})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rank candidates for Redrob hackathon")
    parser.add_argument("--candidates", required=True, help="Path to candidates JSONL/JSON")
    parser.add_argument("--out", required=True, help="Output CSV path")
    parser.add_argument(
        "--embeddings-dir",
        default="embeddings",
        help="Directory with precomputed embeddings (optional)",
    )
    args = parser.parse_args()
    main(args.candidates, args.out, embeddings_dir=args.embeddings_dir)
