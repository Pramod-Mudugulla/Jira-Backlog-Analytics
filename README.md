# Voice of Customer (VoC) to Jira Backlog Intelligence — Layman's Guide

Welcome! If you are learning how to build clean, production-style AI/NLP systems in **Python**, **LangGraph**, and **Streamlit**, this guide explains the **entire project from end to end in plain, everyday English**—no heavy jargon required.

---

## 1. What Problem Are We Solving? (The Everyday Analogy)

Imagine a busy company with two separate teams:
- **Customer Support** answers hundreds of phone calls every day ("I got charged twice!", "My iPhone app crashed!", "Can you add Japanese language support?").
- **Engineering** keeps a giant to-do list called a **Jira Backlog** (tickets like `PAY-101`, `AUTH-201`, `MOB-301`).

Without help, Product Managers spend hours reading messy call transcripts, trying to guess:
1. *What specific problems did the customer actually mention?*
2. *Do we already have a Jira ticket for this, or is this brand new?*
3. *Why should I trust this match, and how urgent is it?*

**Our app automates the boring reading work while keeping the human in charge of the final decision.**

---

## 2. How the 4 LangGraph Agents Work Together

Picture a **post-office sorting room** with **4 specialists** sitting around one table. They pass a single shared clipboard (`PipelineState`) from one person to the next:

```text
Raw Customer Call Transcript
            │
            ▼
┌─────────────────────────────────────────┐
│  Agent 1: Issue Extractor               │  Reads the call, ignores agent small talk,
│  (extract_issues_node)                  │  clips out exact customer quotes + line positions.
└──────────────────┬──────────────────────┘
                   │
                   ├──► (0 issues found? Stop early!)
                   ▼
┌─────────────────────────────────────────┐
│  Agent 2: Ticket Matcher                │  Uses TF-IDF + Cosine Similarity to compare
│  (match_tickets_node)                   │  each customer quote to every Jira ticket.
│                                         │  Blocks weak guesses below the threshold!
└──────────────────┬──────────────────────┘
                   ▼
┌─────────────────────────────────────────┐
│  Agent 3: Business Priority Ranker      │  Calculates a SEPARATE Recommendation Score
│  (rank_candidates_node)                 │  using Severity + Frequency + Ticket Impact.
└──────────────────┬──────────────────────┘
                   ▼
┌─────────────────────────────────────────┐
│  Agent 4: Plain-English Explainer       │  Shows the exact matching words, warns about
│  (explain_matches_node)                 │  Closed tickets or area mismatches, and hands
└──────────────────┬──────────────────────┘  the final card to the Human Reviewer.
                   ▼
        Streamlit UI + SQLite DB
```

### Why use LangGraph here?
Even without paying for an LLM API key in Sprint 1, **LangGraph** gives us:
- **Clean separation of jobs**: Each agent is a small, easy-to-read Python function.
- **Conditional routing**: If a call only had "Thank you, have a great day!", the graph stops cleanly after Agent 1 instead of wasting work.
- **Easy Sprint 2 upgrades**: Want to swap Agent 1 for an LLM next month? Swap just *one* node—Agents 2, 3, and 4 keep working untouched!

---

## 3. Five Big Engineering Concepts Explained Simply

### Concept A: Never Mix "Match Confidence" with "Priority"!
This is the #1 mistake beginners make. Suppose a customer calls about a tiny typo (`"Wrong dollar sign"`), and the wording matches Jira ticket `PAY-105` with **95% text similarity**.
- **Match Confidence (`0.95`)** = *"Are these talking about the same thing?"* (Yes!)
- **Business Recommendation Score (`0.38`)** = *"How painful/urgent is this for our business?"* (Low!)

If you sorted engineering's backlog by Match Confidence alone, engineers would fix well-worded typos while ignoring messy, urgent billing outages! That is why we calculate and display **two completely separate scores**:
```text
recommendation_score = 0.45 * severity_norm + 0.30 * frequency_norm + 0.25 * impact_norm
```

### Concept B: How TF-IDF + Cosine Similarity Works (No Math Degree Needed!)
- **TF (Term Frequency)**: Words that show up in the customer's quote (like `refund`, `timeout`, `checkout`).
- **IDF (Inverse Document Frequency)**: Common words like `"the"` or `"issue"` appear everywhere, so they get a tiny weight. Rare, specific words like `"Okta"` or `"VAT"` get a huge weight!
- **Cosine Similarity**: Turns each customer quote and each Jira ticket into a list of weighted word scores and measures how closely they point in the same direction (`0.0` = totally unrelated, `1.0` = identical).
- **Bonus trick**: We repeat each Jira ticket's `summary` twice so title keywords count more than long description paragraphs.

### Concept C: The "No-Match" Guardrail
Every search algorithm produces *some* number above zero—even when comparing a `"barcode scanner"` complaint to a `"password reset"` ticket!
So we put a strict bouncer at the door (`match_threshold = 0.15`):
- If no ticket scores at least `0.15`, the Matcher refuses to guess and outputs an explicit **`No Suitable Ticket Found`** banner. That prevents fake matches!

### Concept D: The Adapter Pattern (`adapters.py`)
Think of a wall power outlet. Whether you plug in a lamp or a laptop charger, the plug shape is identical.
- In **Sprint 1**, `CsvJsonImportAdapter` reads tickets from `.csv` or `.json` files.
- In **Sprint 2**, `LiveJiraApiAdapter` can pull tickets straight from Jira's REST API.
Because both follow the exact same `BacklogSourceAdapter` contract (`fetch_tickets()`), **zero lines of the matching engine ever change**.

### Concept E: Verbatim Evidence Traceability
We never ask a reviewer to blindly trust a summary. Agent 1 stores the **exact verbatim quote** (`evidence_excerpt`) plus its exact character position (`char_start` to `char_end`) inside the raw call transcript.

---

## 4. When Can High Text Similarity Still Be Wrong? (3 Failure Modes)
Even good keyword search can be tricked. Always watch for:
1. **Opposite meaning / Negation**: `"CSV export works, PDF export fails"` shares many words with `"PDF export works, CSV fails"`.
2. **Same words, wrong platform**: `"Mobile app login timeout"` vs `"Admin web portal login timeout"`. (Our Explainer warns when `product_area` doesn't match!)
3. **Closed / Outdated tickets**: High word overlap with an old `"Closed"` or `"Won't Fix"` ticket from 2 years ago. (Our Explainer flags closed tickets!)

---

## 5. How We Measure Quality (`evaluate.py`)
Instead of guessing whether our matcher is good, we test it on **16 labelled test issues** (`data/eval_dataset.json`: 11 real matches + 5 intentional `NO_MATCH` issues):
- **Precision@1**: When there *is* a right ticket, how often did we put it at **Rank #1**?
- **Recall@5**: How often did the right ticket appear anywhere in the **Top 5** suggestions?
- **No-Match Accuracy**: For the 5 brand-new topics that have no ticket, how often did we correctly say **"No Suitable Ticket Found"** instead of forcing a bad guess?

---

## 6. Project Folder Layout (Neat & Minimal)

```text
python_app/
├── app.py               # Streamlit UI (3 clean tabs: Analyze, Backlog, Evaluation)
├── agents.py            # 4-Agent LangGraph StateGraph (Extract -> Match -> Rank -> Explain)
├── models.py            # Pydantic data schemas + clean SQLite database wrapper
├── adapters.py          # BacklogSourceAdapter protocol + defensive CSV/JSON importer
├── evaluate.py          # Precision@1, Recall@5, No-Match Accuracy evaluation script
├── test_pipeline.py     # Fast pytest unit & integration test suite
├── requirements.txt     # Minimal Python packages
└── data/
    ├── jira_backlog.json        # 18 realistic synthetic Jira tickets (4 product areas)
    ├── sample_transcripts.json  # 6 call transcripts (including 2 explicit No-Match calls)
    └── eval_dataset.json        # 16 labelled evaluation cases
```

---

## 7. Run Locally in 4 Simple Commands

Make sure you have **Python 3.11+** installed, then run:

```bash
# 1. Create and activate a virtual environment
cd python_app
python -m venv .venv
source .venv/bin/activate      # On Windows: .venv\Scripts\activate

# 2. Install the 5 lightweight libraries
pip install -r requirements.txt

# 3. Run the automated test suite & IR evaluation
pytest -v
python evaluate.py --threshold 0.15

# 4. Launch the interactive Streamlit app!
streamlit run app.py
```

---

## 8. Sprint 2 Learning Roadmap (After You Master Sprint 1)
1. **Swap Agent 1 for an LLM Structured Extractor** (with the rule-based extractor kept as a zero-cost fallback).
2. **Upgrade Agent 2 to Hybrid Retrieval**: Combine TF-IDF/BM25 with dense vector embeddings (`sentence-transformers`) using Reciprocal Rank Fusion so `"can't sign in"` matches `"authentication failure"`.
3. **Implement `LiveJiraApiAdapter`** using read-only Jira API credentials from `.env`.
4. **Cross-call Issue Clustering**: Group repeated customer quotes across 50 calls into one trend count while keeping every individual quote untouched.
