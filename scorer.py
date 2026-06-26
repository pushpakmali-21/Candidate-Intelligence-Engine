"""Hybrid six-component scoring engine."""

from __future__ import annotations

from skill_taxonomy import expand_skill

RELEVANT_ASSESSMENT_TOPICS = {
    "nlp", "faiss", "pinecone", "recommendation systems",
    "fine-tuning llms", "data science", "feature engineering",
    "forecasting", "mlflow", "peft", "prompt engineering",
}

RETRIEVAL_KEYWORDS = {
    "search", "retrieval", "recommendation", "ranking", "matching",
    "personalization", "discovery", "marketplace algorithm",
    "information retrieval", "candidate ranking", "reranking",
    "semantic search", "dense retrieval", "bm25", "ann",
    "vector search", "hybrid retrieval", "search engine",
    "recommender system", "relevance", "learning to rank",
}

PRODUCT_COMPANIES = {
    "google", "amazon", "meta", "microsoft", "apple", "flipkart",
    "swiggy", "zomato", "uber", "ola", "razorpay", "phonepe",
    "meesho", "zepto", "blinkit", "cred", "groww", "zerodha",
    "atlassian", "stripe", "notion", "figma", "redrob",
    "dunzo", "nykaa", "myntra", "paytm", "sharechat", "slice",
}

SERVICE_COMPANIES = {
    "tcs", "infosys", "wipro", "cognizant", "capgemini",
    "hcl", "tech mahindra", "mphasis", "hexaware", "accenture",
    "ibm", "dxc", "unisys", "mindtree", "ltimindtree",
}

WEIGHTS = {
    "technical_fit": 0.25,
    "semantic_similarity": 0.25,
    "retrieval_ranking_fit": 0.20,
    "product_company_fit": 0.15,
    "career_trajectory": 0.10,
    "logistics_fit": 0.05,
}


def technical_fit(features: dict, jd_intent: dict) -> float:
    sig = features["signals"]
    assessments = sig.get("skill_assessment_scores", {})

    candidate_skills = {}
    for skill in features["skills"]:
        name = skill["name"].lower()
        for synonym in expand_skill(name):
            candidate_skills[synonym] = skill

    required = jd_intent["required_skills"]
    nice = jd_intent["nice_to_have_skills"]
    score = 0.0

    for skill_name in required:
        expanded = expand_skill(skill_name)
        matched = expanded & set(candidate_skills.keys())
        if matched:
            skill = candidate_skills[next(iter(matched))]
            prof_bonus = {
                "expert": 0.2,
                "advanced": 0.1,
                "intermediate": 0.0,
                "beginner": -0.1,
            }.get(skill.get("proficiency", "intermediate"), 0.0)
            endorse_bonus = min(0.1, skill.get("endorsements", 0) / 100)
            score += min(1.0, 0.5 + prof_bonus + endorse_bonus)

    for skill_name in nice:
        if expand_skill(skill_name) & set(candidate_skills.keys()):
            score += 0.5

    assess_bonus = sum(
        min(value / 100.0, 1.0) * 0.3
        for key, value in assessments.items()
        if key.lower() in RELEVANT_ASSESSMENT_TOPICS and value >= 50
    )
    score += min(0.3, assess_bonus)

    max_possible = len(required) + 0.5 * len(nice) + 0.3
    return min(1.0, score / max_possible) if max_possible > 0 else 0.0


def retrieval_ranking_fit(features: dict) -> float:
    text_sources = []
    for role in features.get("career_history", []):
        text_sources.append(role.get("title", "").lower())
        text_sources.append(role.get("description", "").lower())
    text_sources.append(features.get("headline", "").lower())
    text_sources.append(features.get("summary", "").lower())

    full_text = " ".join(text_sources)
    hits = sum(1 for kw in RETRIEVAL_KEYWORDS if kw in full_text)

    if hits >= 3:
        return 1.0
    if hits == 2:
        return 0.75
    if hits == 1:
        return 0.45
    return 0.0


def product_company_fit(features: dict) -> float:
    product_yoe = 0.0
    service_yoe = 0.0

    for role in features.get("career_history", []):
        company = role.get("company", "").lower()
        tenure_years = role.get("duration_months", 0) / 12.0
        if any(product in company for product in PRODUCT_COMPANIES):
            product_yoe += tenure_years
        elif any(service in company for service in SERVICE_COMPANIES):
            service_yoe += tenure_years

    total = product_yoe + service_yoe
    if total == 0:
        return 0.5
    ratio = product_yoe / total
    return min(1.0, ratio + 0.1)


def career_trajectory(features: dict, jd_intent: dict) -> float:
    title_tier = jd_intent["target_title_tier"]
    career = features.get("career_history", [])

    if not career:
        return 0.3

    current_tier = 0
    current_title = features.get("current_title", "")
    for pattern, tier in title_tier.items():
        if pattern.lower() in current_title.lower():
            current_tier = max(current_tier, tier)

    relevant_roles = sum(
        1
        for role in career
        if any(
            pattern.lower() in role.get("title", "").lower()
            for pattern, tier in title_tier.items()
            if tier >= 3
        )
    )
    consistency = min(1.0, relevant_roles / max(len(career), 1))

    yoe = features.get("total_experience_years", 1)
    velocity_bonus = 0.1 if (current_tier >= 4 and yoe <= 7) else 0.0

    base = (current_tier / 5.0) * 0.6 + consistency * 0.4
    return min(1.0, base + velocity_bonus)


def logistics_fit(features: dict, jd_intent: dict) -> float:
    sig = features["signals"]
    location = features.get("location", "").lower()

    target_cities = jd_intent.get("location_cities", [])
    reloc_cities = jd_intent.get("open_to_relocate_cities", [])
    willing_relocate = sig.get("willing_to_relocate", False)
    work_mode_pref = sig.get("preferred_work_mode", "flexible")

    in_target = any(city in location for city in target_cities)
    in_reloc = any(city in location for city in reloc_cities)

    if in_target:
        location_score = 1.0
    elif in_reloc and willing_relocate:
        location_score = 0.85
    elif willing_relocate:
        location_score = 0.70
    elif work_mode_pref in ("remote", "flexible"):
        location_score = 0.60
    else:
        location_score = 0.3

    notice = sig.get("notice_period_days", 30)
    if notice <= 30:
        notice_score = 1.0
    elif notice <= 60:
        notice_score = 0.8
    elif notice <= 90:
        notice_score = 0.6
    else:
        notice_score = 0.4

    return 0.6 * location_score + 0.4 * notice_score


def compute_base_score(features: dict, jd_intent: dict, matcher, candidate_text: str | None = None) -> float:
    semantic = matcher.score(features["candidate_id"], candidate_text)

    components = {
        "technical_fit": technical_fit(features, jd_intent),
        "semantic_similarity": semantic,
        "retrieval_ranking_fit": retrieval_ranking_fit(features),
        "product_company_fit": product_company_fit(features),
        "career_trajectory": career_trajectory(features, jd_intent),
        "logistics_fit": logistics_fit(features, jd_intent),
    }

    return sum(WEIGHTS[name] * value for name, value in components.items())
