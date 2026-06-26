# 🧠 Candidate Intelligence Engine

![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=flat&logo=PyTorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B.svg?style=flat&logo=Streamlit&logoColor=white)
![Render](https://img.shields.io/badge/Render-%46E3B7.svg?style=flat&logo=render&logoColor=white)

CPU-only hybrid candidate ranking system for the **Redrob Hackathon**. This engine ranks candidates against a Senior AI Engineer Job Description using six scoring components and behavioral signals.

📖 **Architecture Details**: See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full blueprint and system design.

---

## 🚀 Quick Start (Local)

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Precompute Embeddings (Optional)
Precompute embeddings for the full 100K pool (takes 3–5 min, run once). If you skip this, inline embeddings will be used for smaller samples.
```bash
python precompute.py --candidates India_runs_data_and_ai_challenge/candidates.jsonl
```

### 3. Rank Candidates
Run the ranking engine on a sample set:
```bash
python rank.py --candidates India_runs_data_and_ai_challenge/sample_candidates.json --out test_sample.csv
```

### 4. Validate Submission
Ensure your output matches the required format (requires exactly 100 rows for a full submission):
```bash
python India_runs_data_and_ai_challenge/validate_submission.py test_sample.csv
```

---

## ☁️ Deploy on Render (Streamlit Sandbox)

This repository includes a `render.yaml` Blueprint to easily deploy the Streamlit interactive sandbox.

### One-Click Deploy
1. Push this repository to GitHub.
2. In the [Render Dashboard](https://dashboard.render.com/), go to **New** → **Blueprint**.
3. Connect the repo. Render will automatically read the `render.yaml` file.
4. Click **Deploy**. Your sandbox will be live at `https://your-app-name.onrender.com`.

### Sandbox Features
- **Upload Candidates**: Accepts JSON array or JSONL uploads (≤100 candidates recommended for inline processing).
- **Inline Embeddings**: Automatically computes embeddings on the fly if precomputed artifacts are missing (ideal for cloud demos).
- **Demo Mode**: Includes a "Rank bundled sample" tab to test with the provided 50-candidate sample file.

<details>
<summary><b>Manual Web Service Setup (Without Blueprint)</b></summary>
<br>

| Setting | Value |
|---------|-------|
| **Runtime** | Python 3 |
| **Build command** | `pip install -r requirements.txt` |
| **Start command** | `streamlit run sandbox/app.py --server.port=$PORT --server.address=0.0.0.0 --server.headless=true --browser.gatherUsageStats=false` |
| **Plan** | **Standard (2 GB RAM)** recommended (MiniLM + PyTorch require >512 MB) |

</details>

---

## 🏆 Full 100K Submission

To generate the final submission file within the 5-minute / 16 GB constraint:

```bash
# 1. Precompute embeddings offline
python precompute.py

# 2. Rank the full candidate pool
python rank.py --candidates India_runs_data_and_ai_challenge/candidates.jsonl --out submission.csv

# 3. Validate the final output
python India_runs_data_and_ai_challenge/validate_submission.py submission.csv
```

---

## 🗂️ Project Layout

```text
├── docs/
│   └── ARCHITECTURE.md     # Full system design and blueprint
├── sandbox/
│   └── app.py              # Streamlit demo UI (Render entry point)
├── feature_extractor.py    # Streaming loader & feature extraction
├── honeypot.py             # Honeypot detection logic
├── jd_parser.py            # JD intent constants
├── precompute.py           # Offline embedding generation
├── rank.py                 # CLI ranking entry point
├── reasoning.py            # Per-candidate reasoning generation
├── scorer.py               # 6-component hybrid scoring engine
├── semantic_matcher.py     # MiniLM similarity (precomputed or inline)
├── signals.py              # Behavioral multiplier processing
└── skill_taxonomy.py       # Skill synonym graph
```

---

## ⚙️ Environment Variables

| Variable | Purpose |
|----------|---------|
| `PORT` | Set by Render; Streamlit binds to this port automatically. |
| `RENDER` | Set to `true` in `render.yaml` to detect Render environments. |

---

## 📄 License
Hackathon submission — see the challenge bundle for specific terms.
