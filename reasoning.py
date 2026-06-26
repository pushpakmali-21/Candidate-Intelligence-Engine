"""Per-candidate reasoning string generation."""

from __future__ import annotations

from signals import days_since


def generate_reasoning(features: dict, rank: int, final_score: float, jd_intent: dict) -> str:
    sig = features["signals"]
    strengths = []
    concerns = []

    title = features.get("current_title", "")
    company = features.get("current_company", "")
    if title:
        strengths.append(f"{title} at {company}" if company else title)

    assessments = sig.get("skill_assessment_scores", {})
    best = max(assessments.items(), key=lambda item: item[1], default=None) if assessments else None
    if best and best[1] >= 70:
        strengths.append(f"verified {best[0]} ({int(best[1])}/100)")

    yoe = features.get("total_experience_years", 0)
    if yoe > 0:
        strengths.append(f"{yoe:.0f} yrs experience")

    relevant_role = next(
        (
            role
            for role in features.get("career_history", [])
            if any(
                kw in role.get("description", "").lower()
                for kw in ["search", "rank", "recommend", "retrieval", "matching", "ranking"]
            )
        ),
        None,
    )
    if relevant_role:
        strengths.append(
            f"built {relevant_role['title'].lower()} at {relevant_role['company']}"
        )

    for edu in features.get("education", []):
        if edu.get("tier") == "tier_1":
            strengths.append(f"Tier-1 education ({edu.get('institution', '')})")
            break

    notice = sig.get("notice_period_days", 0)
    if notice > 90:
        concerns.append(f"{notice}-day notice period")
    if sig.get("recruiter_response_rate", 1.0) < 0.25:
        concerns.append(f"low response rate ({sig['recruiter_response_rate']:.0%})")
    inactive = days_since(sig.get("last_active_date"))
    if inactive > 120:
        concerns.append(f"inactive {inactive} days")

    location = features.get("location", "")
    target_cities = jd_intent.get("location_cities", [])
    if location and not any(city in location.lower() for city in target_cities):
        if not sig.get("willing_to_relocate", False):
            concerns.append(f"based in {location.split(',')[0]} (not Pune/Noida)")

    text = "; ".join(strengths[:3])
    if concerns:
        if rank <= 20:
            text += f" — minor concern: {concerns[0]}"
        elif rank <= 60:
            text += f" — concern: {', '.join(concerns[:2])}"
        else:
            text += f" — notable gaps: {', '.join(concerns)}"

    return text[:300]
