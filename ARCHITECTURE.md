# Redrob Candidate Ranker — Architecture

## Executive Summary

The Redrob Candidate Ranker is a CPU-only hybrid retrieval-and-ranking system that selects the top 100 candidates from a pool of 100,000 for a **Senior AI Engineer — Founding Team** role. It is designed to maximize NDCG@10 (50% of the composite score) by matching recruiter *intent* rather than JD keyword overlap.

The system combines six weighted scoring components—technical fit, semantic similarity, retrieval/ranking career evidence, product-company history, career trajectory, and logistics—with a behavioral signal multiplier. Semantic embeddings are pre-computed offline (`all-MiniLM-L6-v2`); the ranking step streams candidates line-by-line, filters honeypots first, and maintains a min-heap of the top 150 to stay within a ~90-second, ~1.2 GB budget. Output is a validated CSV with per-candidate reasoning for Stage 4 manual review and Stage 5 interview defense.

---

## Part 1: Blueprint

### 1. Problem Statement

Redrob AI is hiring a founding-team **Senior AI Engineer** to own candidate–JD matching, retrieval, and ranking at scale. The hackathon task is to rank 100,000 anonymized candidate profiles against a fixed job description and produce a **top-100 CSV** with scores and reasoning.

The ranking must reflect what a senior recruiter would prioritize: candidates who have **shipped** retrieval, search, recommendation, or matching systems at product companies—not profiles that merely list buzzwords like "RAG" or "LangChain" without career evidence.

**Optimization target** (hidden ground truth, revealed after submissions close):

| Metric | Weight | Implication |
|--------|--------|-------------|
| NDCG@10 | 50% | Top 10 must be near-perfect |
| NDCG@50 | 30% | Top 50 must be solid |
| MAP | 15% | Precision across relevance tiers |
| P@10 | 5% | At least ~8/10 top picks should be tier 3+ relevant |

**Additional hard constraint:** ~80 honeypot profiles exist in the dataset. More than 10% honeypots in the top 100 causes **Stage 3 disqualification**, regardless of composite score.

---

### 2. Constraints and Non-Goals

#### Compute constraints (ranking step)

| Constraint | Limit |
|------------|-------|
| Total runtime | ≤ 5 minutes wall-clock |
| Memory | ≤ 16 GB RAM |
| Compute | CPU only — no GPU during ranking |
| Network | Off — no external API calls during ranking |
| Disk (intermediate state) | ≤ 5 GB |

Pre-computation (embedding generation) may exceed the 5-minute window but must be documented and reproducible from the repository.

#### Non-goals

- **No per-candidate LLM calls** during ranking — cannot scale to 100K within budget
- **No GPU inference** during the ranking step
- **No network dependencies** during ranking (no OpenAI, Anthropic, Cohere, etc.)
- **No full-dataset in-memory load** — 100K Python dicts would exceed RAM budget
- **No keyword-only matching** — fails on keyword stuffers and misses strong plain-language candidates

---

### 3. Evaluation Alignment (Stages 1–5)

| Stage | What happens | How our architecture addresses it |
|-------|--------------|-------------------------------------|
| **1. Format validation** | Auto-validator on CSV | `validate_submission.py`; exactly 100 rows, monotonic scores, unique ranks, tie-break by `candidate_id` ascending |
| **2. Scoring** | Composite vs hidden ground truth | Hybrid model optimized for NDCG@10: retrieval/ranking career evidence (0.20), semantic similarity (0.25), anti-stuffer technical fit (0.25) |
| **3. Reproduction + honeypots** | Code rerun in sandbox; honeypot rate check | Single `rank.py` command; offline embeddings documented; explicit honeypot gate before scoring; target 0% honeypot rate |
| **4. Manual review** | Reasoning quality, methodology, git history | Template-free `reasoning.py` referencing real `career_history` facts; this document + phased commits |
| **5. Defend-your-work interview** | 30-min architecture walkthrough | Blueprint decisions below are interview-ready talking points |

---

### 4. Design Philosophy

Most submissions will follow a naive pipeline:

```
JD Keywords → Skill Matching → Ranking
```

This fails because it rewards keyword stuffers (HR Managers listing "Python" and "RAG"), misses strong candidates who describe retrieval work in plain language, and cannot distinguish honeypots with impossible skill timelines.

Our system follows:

```
JD Meaning → Semantic Understanding → Career Evidence → Behavior Validation → Ranking
```

**Explicit anti-patterns we penalize or exclude:**

| Anti-pattern | Mechanism |
|--------------|-----------|
| Keyword stuffers | Endorsement-weighted technical fit + career evidence requirement |
| Honeypots (expert skill, 0 months use) | `honeypot.py` gate — skip before scoring |
| LangChain-only / no shipped systems | Retrieval/ranking fit scans `career_history[].description` |
| Pure research / no product shipping | Product company fit + shipping-mindset in JD intent |
| Inactive / unresponsive candidates | Behavioral multiplier demotes dealbreakers |
| Wrong location without relocation | Logistics fit targets Pune/Noida per JD |

---

### 5. Solution Overview

The ranker is a **two-phase system**:

1. **Offline pre-compute** — embed all 100K candidate profiles and the JD intent text with `all-MiniLM-L6-v2`; save to `embeddings/`
2. **Online ranking** — stream `candidates.jsonl`, filter honeypots, score each candidate with six base components, apply behavioral multiplier, keep top 150 in a min-heap, sort to top 100, generate reasoning, write CSV

**Final score formula:**

```
final_score = base_score × behavioral_multiplier
```

Where `base_score ∈ [0, 1]` is a weighted sum of six components and `behavioral_multiplier ∈ [0.55, 1.20]`.

**JD intent highlights** (from `jd_parser.py`):

- Location: **Pune / Noida** (hybrid); relocation from Tier-1 cities acceptable
- Experience: **5–9 years** (sweet spot 6–8)
- Company type: product strongly preferred over services
- Highest signal: shipped end-to-end ranking / search / recommendation systems

---

### 6. Key Design Decisions

Each decision follows **Decision → Rationale → Trade-off**.

#### 6.1 JD intent extraction over keyword lists

- **Decision:** Encode recruiter intent as semantic domains (`retrieval`, `ranking`, `embeddings`, etc.) plus structured constraints (YoE, location, company type), not a flat keyword list.
- **Rationale:** A candidate who built a "marketplace recommendation engine" is a stronger fit than one who listed "RAG" with no project evidence. Intent extraction rewards the former.
- **Trade-off:** Requires manual JD interpretation upfront; less "automatic" than TF-IDF keyword extraction.

#### 6.2 Skill taxonomy graph

- **Decision:** Maintain a synonym graph (`faiss` ≈ `pinecone` ≈ `weaviate` ≈ `qdrant`) and expand skills at scoring time.
- **Rationale:** Equivalent technologies should not penalize candidates who used a different stack than the JD mentions.
- **Trade-off:** Taxonomy must be curated; unknown synonyms won't match until added.

#### 6.3 Offline MiniLM pre-computation

- **Decision:** Pre-compute all candidate embeddings offline; at ranking time, load numpy arrays and compute cosine similarity via lookup.
- **Rationale:** MiniLM on CPU embeds ~500–1000 profiles/second. 100K candidates take 100–200 seconds—consuming the entire 5-minute budget before any scoring.
- **Trade-off:** Repository must ship embeddings (~300 MB) or document `precompute.py`; `pre_computation_required: true` in metadata.

#### 6.4 Honeypot gate before scoring

- **Decision:** Run `is_honeypot()` as the first check on every candidate; skip immediately if true.
- **Rationale:** Honeypots can have strong skill matches and active behavioral signals. Explicit detection (expert skill + 0 `duration_months`, YoE/tenure gap > 5 years) guarantees 0% honeypot rate vs hoping low scores.
- **Trade-off:** Rules-based; may miss novel honeypot patterns organizers add in future datasets.

#### 6.5 Six-component hybrid base score

- **Decision:** Combine structured skill fit (0.25), free-text semantic similarity (0.25), career evidence (0.20), company type (0.15), trajectory (0.10), logistics (0.05).
- **Rationale:** Structured and free-text evidence are complementary—not redundant. A candidate with strong role descriptions but few listed skills scores high on semantic, lower on technical; that is correct behavior.
- **Trade-off:** Weights require tuning via top-10 spot-checks; no validation set during competition.

#### 6.6 Behavioral multiplier (not additive)

- **Decision:** Apply 23 Redrob signals as a multiplicative modifier in `[0.55, 1.20]` after base score.
- **Rationale:** A perfect-on-paper candidate inactive 8 months with 4% response rate cannot be hired. A 0.70× multiplier on 0.95 base → 0.665 correctly demotes them. Additive penalties cannot express dealbreaker semantics without knowing penalty size in advance.
- **Trade-off:** Multiplier compounding can over-penalize edge cases; clamped at 0.55 floor.

#### 6.7 Streaming + min-heap (top 150)

- **Decision:** Stream JSONL line-by-line; maintain a min-heap of 150 `(score, candidate_id, features)` tuples.
- **Rationale:** 100K Python dicts in memory ≈ 3–5 GB object overhead. Streaming + heap keeps peak RAM under ~1.5 GB (embeddings + heap).
- **Trade-off:** Cannot re-rank globally without second pass; heap size 150 provides buffer before final sort to 100.

#### 6.8 Pune/Noida logistics (not Bangalore-primary)

- **Decision:** Primary location targets are Pune and Noida per JD; Bangalore is relocation-eligible only.
- **Rationale:** JD explicitly states "Pune/Noida, India (Hybrid)." Hardcoding Bangalore as primary would silently penalize Pune-based strong candidates.
- **Trade-off:** Bangalore has large talent pool; we accept lower logistics scores for non-relocating Bangalore candidates.

#### 6.9 Career evidence from `career_history[].description`

- **Decision:** Scan role titles and descriptions for retrieval/ranking domain keywords. No `projects` array exists in schema.
- **Rationale:** All career evidence lives in `career_history[i].description`—richer than project names because it includes team size, scale, and business impact.
- **Trade-off:** Keyword scan in descriptions is less precise than structured project metadata would be.

#### 6.10 Assessment scores use ML topic names

- **Decision:** Match `skill_assessment_scores` keys against a curated topic set (`NLP`, `FAISS`, `Recommendation Systems`), not candidate skill names.
- **Rationale:** Assessment keys are platform topic names, not free-form mirrors of `skills[].name`. Direct skill-name lookup would almost always miss.
- **Trade-off:** Curated topic list may not cover every relevant assessment.

---

### 7. Success Criteria

Before submission, all of the following must pass:

- [ ] `python validate_submission.py submission.csv` — zero errors
- [ ] Exactly 100 rows, ranks 1–100 each exactly once
- [ ] Scores monotonically non-increasing; ties broken by `candidate_id` ascending
- [ ] All `candidate_id` values exist in `candidates.jsonl` (manual check — validator does not verify)
- [ ] `reasoning` non-empty, varied, references real `career_history` facts
- [ ] Reasoning tone matches rank (rank 5 stronger than rank 90)
- [ ] Ranking step completes in < 5 minutes on CPU, no network calls
- [ ] Honeypot rate in top 100 confirmed 0% by spot-check
- [ ] Sandbox URL live; accepts JSON array and JSONL; produces downloadable CSV
- [ ] `submission_metadata.yaml` complete with `pre_computation_required: true`
- [ ] Top candidates are Senior/Lead ML or AI Engineer profiles (not Marketing/HR)

---

## Part 2: System Architecture

### 1. Context Diagram

```mermaid
flowchart TB
    subgraph inputs [Inputs]
        JD[JobDescription]
        Pool[candidates.jsonl_100K]
        Embeddings[PrecomputedEmbeddings]
    end

    subgraph ranker [RedrobRanker_CPU]
        Pipeline[RankingPipeline]
    end

    subgraph outputs [Outputs]
        CSV[submission.csv_top100]
        Sandbox[StreamlitSandbox]
    end

    JD --> Pipeline
    Pool --> Pipeline
    Embeddings --> Pipeline
    Pipeline --> CSV
    Pipeline --> Sandbox
```

**External actors:**

- **Organizer** — provides candidate pool, JD, evaluation ground truth
- **Developer** — runs precompute once, then `rank.py` for submission
- **Stage 3 sandbox** — reproduces ranking in Docker (5 min, 16 GB, CPU, no network)

---

### 2. Container / Module Map

```mermaid
flowchart LR
    subgraph offline [Offline_Precompute]
        precompute[precompute.py]
    end

    subgraph core [Ranking_Core]
        rank[rank.py]
        jd[jd_parser.py]
        tax[skill_taxonomy.py]
        feat[feature_extractor.py]
        hp[honeypot.py]
        score[scorer.py]
        sem[semantic_matcher.py]
        sig[signals.py]
        reason[reasoning.py]
    end

    precompute --> sem
    rank --> hp --> feat --> score
    jd --> score
    tax --> score
    sem --> score
    feat --> sig
    score --> reason
```

**Dependency layers:**

| Layer | Modules | Role |
|-------|---------|------|
| L0 — Constants | `jd_parser`, `skill_taxonomy` | No runtime I/O; pure configuration |
| L1 — Data access | `feature_extractor`, `semantic_matcher` | Stream candidates; load embeddings |
| L2 — Filters | `honeypot` | Early exit for impossible profiles |
| L3 — Scoring | `scorer`, `signals` | Base score + multiplier |
| L4 — Output | `reasoning`, `rank` | Top-100 selection, CSV write |
| Offline | `precompute` | Batch embedding generation |

---

### 3. Data Architecture

#### 3.1 Candidate schema (confirmed nested structure)

All field access uses the nested paths from `candidate_schema.json`. There is **no flat schema**, **no `projects` array**, and **no `work_experience` key**.

```
candidate
├── candidate_id                        "CAND_0000001"
├── profile
│   ├── headline, summary
│   ├── location                        "Pune, Maharashtra"  (City, State string)
│   ├── years_of_experience             float 0–50  (NOT total_experience_years)
│   ├── current_title, current_company, current_industry
│   └── ...
├── career_history[]                    NOT work_experience
│   ├── company                         NOT company_name
│   ├── title, description              ← primary career evidence
│   ├── duration_months                 int months  (NOT years_at_company)
│   └── ...
├── skills[]
│   ├── name, proficiency
│   ├── endorsements                    per-skill int count
│   └── duration_months                 int months  (NOT years_used)
├── education[]
│   └── tier                            "tier_1"|"tier_2"|"tier_3"|"tier_4"|"unknown"
├── certifications[], languages[]
└── redrob_signals{}                    23 behavioral signals (flat dict)
```

#### 3.2 Embedding artifacts

```
embeddings/
├── candidate_embeddings.npy   # shape: (100000, 384) — float32
├── candidate_ids.json         # ordered list; index i maps to row i in .npy
└── jd_embedding.npy           # shape: (384,) — encoded JD intent text
```

**Candidate text blob** (for embedding, max ~512 chars):

1. `profile.current_title`, `profile.headline`
2. `profile.summary` (first 300 chars)
3. Last 3 `career_history` entries: `title` + `description` (200 chars each)
4. Comma-separated `skills[].name`

**JD text blob:** concatenation of `JD_INTENT.technical_domains` + `JD_INTENT.required_skills`

#### 3.3 Output schema (submission CSV)

| Column | Type | Rules |
|--------|------|-------|
| `candidate_id` | string | `CAND_XXXXXXX`; must exist in pool |
| `rank` | int | 1–100, each exactly once |
| `score` | float | Non-increasing by rank; `[0, 1]` expected |
| `reasoning` | string | 1–2 sentences; candidate-specific facts |

---

### 4. Processing Pipeline

```mermaid
sequenceDiagram
    participant Rank as rank.py
    participant Stream as feature_extractor
    participant HP as honeypot
    participant Score as scorer
    participant Sem as semantic_matcher
    participant Sig as signals
    participant Heap as minHeap_top150

    Rank->>Sem: load embeddings once
    Rank->>Stream: stream_candidates path
    loop each of 100K candidates
        Rank->>HP: is_honeypot raw
        alt honeypot detected
            Rank-->>Rank: skip candidate
        else valid profile
            Rank->>Stream: extract_features
            Rank->>Score: compute_base_score
            Score->>Sem: cosine_similarity candidate_id
            Rank->>Sig: behavioral_multiplier features
            Rank->>Rank: final = base times multiplier
            Rank->>Heap: heappush final score
            Note over Heap: pop if size greater than 150
        end
    end
    Rank->>Rank: sort desc by score tiebreak candidate_id asc
    Rank->>Rank: take top 100
    Rank->>Rank: generate_reasoning per row
    Rank->>Rank: write submission.csv
```

**Pipeline invariants:**

1. Honeypot check is always first — no scoring computation on impossible profiles
2. One candidate in memory at a time (plus heap of 150 feature dicts)
3. Embeddings loaded once at startup — O(1) lookup per candidate
4. Tie-break: lower `candidate_id` wins at equal score (per submission spec)

---

### 5. Scoring Model Specification

#### 5.1 Base score (weighted sum)

```
base_score = 0.25 × technical_fit
           + 0.25 × semantic_similarity
           + 0.20 × retrieval_ranking_fit
           + 0.15 × product_company_fit
           + 0.10 × career_trajectory
           + 0.05 × logistics_fit
```

| Component | Weight | Primary inputs | Score range |
|-----------|--------|----------------|-------------|
| **Technical fit** | 0.25 | `skills[]` expanded via taxonomy; `skill_assessment_scores` (topic names); per-skill `endorsements`, `proficiency` | [0, 1] |
| **Semantic similarity** | 0.25 | Precomputed MiniLM embedding vs JD embedding; cosine similarity | [0, 1] |
| **Retrieval/ranking fit** | 0.20 | Keyword hits in `career_history[].title`, `career_history[].description`, headline, summary | 0 / 0.45 / 0.75 / 1.0 by hit count |
| **Product company fit** | 0.15 | Ratio of product vs service tenure from `career_history[].company`, `duration_months` | [0, 1] |
| **Career trajectory** | 0.10 | Current title tier vs `target_title_tier`; domain consistency across roles; promotion velocity | [0, 1] |
| **Logistics fit** | 0.05 | `profile.location` vs Pune/Noida; `notice_period_days`; `willing_to_relocate` | [0, 1] |

#### 5.2 Technical fit detail

- Required skills: taxonomy-expanded match → base 0.5 + proficiency bonus + endorsement bonus (capped per skill)
- Nice-to-have skills: +0.5 each if matched
- Assessment bonus: sum of relevant topic scores (`NLP`, `FAISS`, `Recommendation Systems`, etc.) ≥ 50, capped at +0.3
- Normalized by max possible score across required + nice + assessment cap

#### 5.3 Retrieval/ranking fit detail

Keyword set includes: `search`, `retrieval`, `recommendation`, `ranking`, `matching`, `semantic search`, `dense retrieval`, `learning to rank`, `reranking`, etc.

| Keyword hits in career text | Score |
|----------------------------|-------|
| ≥ 3 | 1.0 |
| 2 | 0.75 |
| 1 | 0.45 |
| 0 | 0.0 |

#### 5.4 Behavioral multiplier

Applied **after** base score. Range clamped to `[0.55, 1.20]`.

| Group | Signals | Effect |
|-------|---------|--------|
| **Availability** | `open_to_work_flag`, `willing_to_relocate`, `notice_period_days` | ×0.80 if not open to work; ×1.03 if willing to relocate |
| **Engagement** | `last_active_date`, `recruiter_response_rate`, `avg_response_time_hours`, `interview_completion_rate`, `offer_acceptance_rate` | ×1.10 if active ≤14 days; ×0.70 if inactive 6+ months; response rate penalties/bonuses |
| **Recruiter interest** | `saved_by_recruiters_30d` | ×1.05 if ≥5 saves in 30 days |
| **Trust** | `github_activity_score`, `endorsements_received`, `verified_email`, `verified_phone`, `profile_completeness_score` | GitHub ≥70 → ×1.08; low completeness → ×0.95 |

**Final score:**

```
final_score = base_score × behavioral_multiplier
```

---

### 6. Offline vs Online Split

```mermaid
flowchart TB
    subgraph offlinePhase [Offline Phase — allowed to exceed 5 min]
        A[candidates.jsonl] --> B[precompute.py]
        B --> C[candidate_embeddings.npy]
        B --> D[candidate_ids.json]
        B --> E[jd_embedding.npy]
    end

    subgraph onlinePhase [Online Phase — must be le 5 min CPU no network]
        F[candidates.jsonl] --> G[rank.py]
        C --> G
        D --> G
        E --> G
        G --> H[submission.csv]
    end
```

| Phase | Command | Time budget | Network | GPU |
|-------|---------|-------------|---------|-----|
| Offline precompute | `python precompute.py` | ~3–5 min (documented) | Allowed (model download once) | Optional |
| Online ranking | `python rank.py --candidates ./candidates.jsonl --out ./submission.csv` | ≤ 5 min | **Forbidden** | **Forbidden** |

---

### 7. Module Specifications

| Module | Responsibility | Key exports | Dependencies |
|--------|----------------|-------------|--------------|
| `jd_parser.py` | JD intent constants: domains, skills, YoE, location, title tiers | `JD_INTENT: dict` | — |
| `skill_taxonomy.py` | Synonym graph for retrieval, vector DB, embeddings, NLP, eval | `SKILL_GRAPH`, `expand_skill(name) → set[str]` | — |
| `feature_extractor.py` | Stream JSONL; flatten nested schema; build embedding text | `stream_candidates(path)`, `extract_features(candidate)`, `build_candidate_text(candidate)` | stdlib |
| `honeypot.py` | Detect impossible profiles before scoring | `is_honeypot(candidate) → bool` | — |
| `scorer.py` | Six-component weighted base score | `compute_base_score(features, jd_intent, matcher) → float` | jd_parser, skill_taxonomy, semantic_matcher |
| `semantic_matcher.py` | Load precomputed embeddings; cosine similarity lookup | `SemanticMatcher.score(candidate_id) → float` | numpy, sklearn |
| `signals.py` | 23 behavioral signals → multiplier | `behavioral_multiplier(features) → float` | datetime |
| `reasoning.py` | Per-candidate justification string | `generate_reasoning(features, rank, score, jd_intent) → str` | jd_parser |
| `rank.py` | CLI entry point; orchestrates full pipeline | `main(candidates_path, output_path)` | all modules above |
| `precompute.py` | One-time batch embedding generation | CLI script | sentence-transformers, feature_extractor |
| `validate_submission.py` | CSV format validator (provided) | CLI | stdlib |
| `sandbox/app.py` | Streamlit demo for HuggingFace Spaces | Upload → rank → download CSV | streamlit, rank |

#### Honeypot detection rules (`honeypot.py`)

| Check | Condition |
|-------|-----------|
| Impossible skill tenure | `proficiency` in (`expert`, `advanced`) AND `duration_months == 0` |
| YoE / tenure mismatch | `abs(years_of_experience - sum(duration_months)/12) > 5` |
| Skill inflation | ≥10 skills, zero per-skill endorsements, zero assessment scores |

---

### 8. Memory and Performance Budget

| Operation | Target time | Target RAM |
|-----------|-------------|------------|
| Load `candidate_embeddings.npy` | ~2 s | ~300 MB |
| Load `SemanticMatcher` + JD embedding | ~0.5 s | ~10 MB |
| Stream 100K candidates (parse + score) | ~60–90 s | ~1 feature dict + heap |
| Min-heap (150 entries) | O(log 150) per push | ~150 × ~5 KB ≈ 750 KB |
| Sort top 150 → 100 + reasoning | ~1 s | negligible |
| **Total ranking** | **~90 s target** (≤ 300 s limit) | **~1.2 GB peak** (≤ 16 GB limit) |
| **Precompute (offline)** | ~3–5 min | ~2 GB |

**Why streaming matters:** 100K full candidate dicts ≈ 3–5 GB Python object overhead. Line-by-line processing with a 150-entry heap avoids this.

---

### 9. Deployment Architecture

#### 9.1 Local / Stage 3 reproduction

```bash
pip install -r requirements.txt
python precompute.py                                    # once, offline
python rank.py --candidates ./candidates.jsonl --out ./submission.csv
python validate_submission.py ./submission.csv
```

Organizers reproduce ranking inside a Docker container matching: 5 min, 16 GB, CPU only, no network.

#### 9.2 Sandbox (HuggingFace Spaces + Streamlit)

```
User uploads sample (JSON array or JSONL, ≤100 records)
        ↓
sandbox/app.py converts JSON array → JSONL if needed
        ↓
temp file → rank.main(tmp_in, tmp_out)
        ↓
Display dataframe + download CSV button
```

Sandbox requirements:

- Accept both `sample_candidates.json` (JSON array) and JSONL
- Complete within compute budget on sample size
- Live URL recorded in `submission_metadata.yaml` → `sandbox_link`

#### 9.3 Artifact strategy

| Artifact | Ship in repo? | Alternative |
|----------|---------------|-------------|
| `embeddings/*.npy` | Yes (~300 MB) | Run `precompute.py` before ranking |
| `sentence-transformers` model | Cached after first download | Bundled in Docker/sandbox image |
| `candidates.jsonl` | No (organizer-provided) | — |

---

### 10. Repository Layout

```
redrob-ranker/
├── rank.py                   # Entry: python rank.py --candidates ./candidates.jsonl --out ./submission.csv
├── precompute.py             # Offline embedding generation
├── jd_parser.py              # JD intent extraction
├── skill_taxonomy.py         # Skill synonym graph
├── feature_extractor.py      # Streaming loader + feature flattening
├── honeypot.py               # Impossible profile detection
├── scorer.py                 # Hybrid scoring engine (6 components)
├── semantic_matcher.py       # Pre-computed embedding lookup
├── signals.py                # Behavioral multiplier
├── reasoning.py              # Per-candidate reasoning strings
├── validate_submission.py    # Format validator (from bundle)
├── requirements.txt
├── README.md
├── submission_metadata.yaml
├── docs/
│   └── ARCHITECTURE.md       # This document
├── embeddings/               # Pre-computed artifacts (or generated by precompute.py)
│   ├── candidate_embeddings.npy
│   ├── candidate_ids.json
│   └── jd_embedding.npy
└── sandbox/
    └── app.py                # Streamlit demo
```

---

### 11. Reproducibility Contract

#### Required metadata flags

```yaml
pre_computation_required: true
pre_computation_time_minutes: 5
has_network_during_ranking: false
uses_gpu_for_inference: false
reproduce_command: "python rank.py --candidates ./candidates.jsonl --out ./submission.csv"
```

#### Two-step workflow

```bash
# Step 1 — offline (allowed to exceed 5 min)
python precompute.py
# Reads candidates.jsonl (~465 MB plain JSONL)
# Writes embeddings/ (~300 MB). Takes ~3–5 minutes on CPU.

# Step 2 — ranking (must complete in ≤ 5 min, no network, CPU only)
python rank.py --candidates ./candidates.jsonl --out ./submission.csv

# Step 3 — validate
python validate_submission.py ./submission.csv

# Step 4 — manual ID existence check (validator does not verify IDs)
python scratch/check_ids.py
```

#### Dependencies (planned)

| Package | Purpose |
|---------|---------|
| `sentence-transformers` | MiniLM embedding (offline only) |
| `numpy` | Embedding storage and dot products |
| `scikit-learn` | Cosine similarity |
| `streamlit`, `pandas` | Sandbox UI |

---

## Appendix: Evaluation Stage Defense Guide

Use this appendix when preparing for Stage 4 review and Stage 5 interview.

### Stage 3 — "Can you reproduce it?"

| Likely question | Answer anchor |
|-----------------|---------------|
| Why pre-compute embeddings? | 100K × MiniLM ≈ 100–200s on CPU; exceeds ranking budget if inline. Ranking loads numpy arrays — O(1) lookup. |
| How do you avoid honeypots? | Three explicit rules in `honeypot.py` run before any scoring. Expert skill + 0 months, YoE gap > 5 years, skill inflation. |
| Does ranking call the network? | No. `has_network_during_ranking: false`. Model loaded from local cache; embeddings from disk. |
| Memory usage? | Stream one candidate at a time; heap of 150; embeddings ~300 MB. Peak ~1.2 GB. |

### Stage 4 — "Does the reasoning make sense?"

| Likely question | Answer anchor |
|-----------------|---------------|
| Why retrieval/ranking at 0.20 weight? | JD is for a candidate ranking product. Highest signal is whether candidate built retrieval/ranking/recommendation systems. |
| Why not keyword match only? | Keyword stuffers rank high on keywords; plain-language strong candidates rank low. Semantic + career evidence fixes both. |
| Why multiplier not additive for signals? | Inactive 6+ months is a dealbreaker, not a -0.1 penalty. Multiplier expresses "cannot hire" semantics. |
| Schema pitfalls? | No `projects` array; use `career_history[].description`. `duration_months` not years. Assessments use topic names not skill names. |

### Stage 5 — "Walk us through your architecture"

Recommended walkthrough order (15–20 min):

1. **Problem framing** — NDCG@10 weighted 50%; honeypot disqualification at 10%
2. **Design philosophy** — intent over keywords; show naive vs our pipeline diagram
3. **Two-phase compute split** — offline embeddings vs online ranking constraints
4. **Pipeline walk** — stream → honeypot → features → 6 components → multiplier → heap → CSV
5. **Scoring deep dive** — why technical + semantic are complementary; retrieval/ranking career scan
6. **Behavioral layer** — multiplier range and dealbreaker examples
7. **Reasoning generation** — candidate-specific facts from `career_history`, honest concerns by rank
8. **Trade-offs you'd make with more time** — learned weights, cross-encoder rerank on top 500, expanded taxonomy

### Schema consistency checklist

These facts must remain consistent across code, reasoning, and this document:

- [ ] No `projects` array — evidence in `career_history[i].description`
- [ ] `duration_months` (int months), not `years_used` or `years_at_company`
- [ ] `skill_assessment_scores` keys are ML topic names (`NLP`, `FAISS`), not skill names
- [ ] Location target: Pune/Noida primary; Bangalore relocation-eligible only
- [ ] YoE sweet spot: 5–9 years (preferred 6–8)
- [ ] `profile.years_of_experience` (float), not `total_experience_years`
- [ ] `career_history[i].company`, not `company_name`

---

*Document version: 1.0 — aligned with Implementation Plan v5 and `candidate_schema.json`.*
