"""Impossible profile detection — runs before any scoring."""


def is_honeypot(candidate: dict) -> bool:
    """Detect impossible or fabricated profiles."""
    profile = candidate.get("profile", {})
    skills = candidate.get("skills", [])
    career = candidate.get("career_history", [])
    sig = candidate.get("redrob_signals", {})
    assessments = sig.get("skill_assessment_scores", {})

    for skill in skills:
        if skill.get("proficiency") in ("expert", "advanced"):
            if skill.get("duration_months", 1) == 0:
                return True

    declared_yoe = profile.get("years_of_experience", 0)
    summed_months = sum(r.get("duration_months", 0) for r in career)
    summed_years = summed_months / 12.0
    if declared_yoe > 0 and abs(declared_yoe - summed_years) > 5:
        return True

    total_skill_endorsements = sum(s.get("endorsements", 0) for s in skills)
    if (
        len(skills) >= 10
        and total_skill_endorsements == 0
        and all(assessments.get(s.get("name", ""), 0) == 0 for s in skills)
    ):
        return True

    return False
