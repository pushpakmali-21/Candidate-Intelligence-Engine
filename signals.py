"""Behavioral signal multiplier."""

from __future__ import annotations

import datetime


def days_since(date_str: str | None) -> int:
    if not date_str:
        return 365
    try:
        parsed = datetime.date.fromisoformat(date_str)
        return (datetime.date.today() - parsed).days
    except ValueError:
        return 365


def behavioral_multiplier(features: dict) -> float:
    sig = features["signals"]
    score = 1.0

    if not sig.get("open_to_work_flag", True):
        score *= 0.80
    if sig.get("willing_to_relocate", False):
        score *= 1.03

    inactive_days = days_since(sig.get("last_active_date"))
    if inactive_days <= 14:
        score *= 1.10
    elif inactive_days <= 60:
        score *= 1.0
    elif inactive_days <= 180:
        score *= 0.85
    else:
        score *= 0.70

    response_rate = sig.get("recruiter_response_rate", 0.5)
    if response_rate >= 0.7:
        score *= 1.08
    elif response_rate < 0.2:
        score *= 0.80

    avg_response_hours = sig.get("avg_response_time_hours", 48)
    if avg_response_hours <= 4:
        score *= 1.03

    completion_rate = sig.get("interview_completion_rate", 0.5)
    if completion_rate < 0.4:
        score *= 0.85

    offer_rate = sig.get("offer_acceptance_rate", -1)
    if offer_rate >= 0 and offer_rate < 0.3:
        score *= 0.92

    saved = sig.get("saved_by_recruiters_30d", 0)
    if saved >= 5:
        score *= 1.05
    elif saved >= 2:
        score *= 1.02

    github = sig.get("github_activity_score", -1)
    if github >= 70:
        score *= 1.08
    elif github >= 30:
        score *= 1.03

    endorsements = sig.get("endorsements_received", 0)
    if endorsements >= 50:
        score *= 1.05
    elif endorsements >= 20:
        score *= 1.02

    if sig.get("verified_email") and sig.get("verified_phone"):
        score *= 1.02

    completeness = sig.get("profile_completeness_score", 50)
    if completeness >= 90:
        score *= 1.02
    elif completeness < 50:
        score *= 0.95

    return max(0.55, min(1.20, score))
