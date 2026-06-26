"""Streaming candidate loader and feature extraction."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Iterator


def build_candidate_text(candidate: dict) -> str:
    """Build embedding text from nested candidate schema."""
    parts = []
    profile = candidate.get("profile", {})

    if profile.get("current_title"):
        parts.append(profile["current_title"])
    if profile.get("headline"):
        parts.append(profile["headline"])
    if profile.get("summary"):
        parts.append(profile["summary"][:300])

    for role in candidate.get("career_history", [])[:3]:
        if role.get("title"):
            parts.append(role["title"])
        if role.get("description"):
            parts.append(role["description"][:200])

    skill_names = [s["name"] for s in candidate.get("skills", []) if s.get("name")]
    if skill_names:
        parts.append(", ".join(skill_names))

    return " ".join(filter(None, parts))[:512]


def stream_candidates(path: str) -> Iterator[dict]:
    """Stream candidates from JSONL, gzipped JSONL, or JSON array file."""
    file_path = Path(path)

    if file_path.suffix.lower() == ".json":
        with open(file_path, "rt", encoding="utf-8") as handle:
            data = json.load(handle)
        if isinstance(data, list):
            for candidate in data:
                yield candidate
            return
        if isinstance(data, dict) and "candidate_id" in data:
            yield data
            return
        raise ValueError(f"Unsupported JSON structure in {path}")

    open_fn = gzip.open if path.endswith(".gz") else open
    with open_fn(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def extract_features(candidate: dict) -> dict:
    """Flatten nested candidate schema into a scoring dict."""
    profile = candidate.get("profile", {})
    sig = candidate.get("redrob_signals", {})
    return {
        "candidate_id": candidate["candidate_id"],
        "current_title": profile.get("current_title", ""),
        "current_company": profile.get("current_company", ""),
        "total_experience_years": profile.get("years_of_experience", 0),
        "location": profile.get("location", ""),
        "headline": profile.get("headline", ""),
        "summary": profile.get("summary", ""),
        "skills": candidate.get("skills", []),
        "career_history": candidate.get("career_history", []),
        "education": candidate.get("education", []),
        "certifications": candidate.get("certifications", []),
        "signals": sig,
    }
