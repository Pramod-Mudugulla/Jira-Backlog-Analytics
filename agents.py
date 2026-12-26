"""
agents.py — The 4-Agent LangGraph Workflow (Simple, Deterministic & Explainable)

Picture a post-office sorting room with 4 specialists sitting around a table.
They pass ONE shared clipboard (`PipelineState`) from person to person:

  [1. Extractor Agent]  --> reads the call, pulls out exact customer complaints + quotes
           |
           v  (Conditional check: Did we find any issues?)
  [2. Matcher Agent]    --> scores every Jira ticket with TF-IDF + Cosine Similarity
           |                and flags explicit "No Match" if below threshold
           v
  [3. Ranker Agent]     --> calculates a SEPARATE Business Recommendation Score
           |                (Severity + Frequency + Impact) — never mixed with Match Score!
           v
  [4. Explainer Agent]  --> writes a plain-English reason + exact overlapping keywords

Why deterministic in Sprint 1?
Zero API keys, zero cost, 100% reproducible results, and effortless to unit test.
In Sprint 2, you can swap Agent 1 for an LLM node without touching Agents 2–4!
"""

from __future__ import annotations

import hashlib
import re
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from models import CandidateMatch, ExtractedIssue, IssueMatchResult, TicketInput


# ---------------------------------------------------------------------------
# BLOCK 1: The Shared Clipboard (LangGraph State)
# Every agent reads from this dictionary and returns ONLY the keys it updates.
# ---------------------------------------------------------------------------

class PipelineState(TypedDict):
    transcript_id: str
    raw_text: str
    tickets: list[TicketInput]
    match_threshold: float
    top_k: int
    extracted_issues: list[ExtractedIssue]
    raw_matches: dict[str, list[dict]]      # issue_id -> list of raw TF-IDF hits
    ranked_matches: dict[str, list[dict]]   # issue_id -> hits + recommendation_score
    final_results: list[IssueMatchResult]
    agent_trace: list[str]                  # Step-by-step log for learners to inspect


# ---------------------------------------------------------------------------
# BLOCK 2: Lightweight Domain Dictionaries (Easy to Read & Extend)
# ---------------------------------------------------------------------------

PRODUCT_AREA_KEYWORDS: dict[str, list[str]] = {
    "Billing & Payments": [
        "charge", "charged", "billing", "invoice", "refund", "payment",
        "credit card", "checkout", "subscription", "receipt", "double", "duplicate",
    ],
    "Authentication & Login": [
        "login", "log in", "sign in", "password", "reset", "sso", "2fa",
        "otp", "locked out", "session", "token", "timeout", "authenticate",
    ],
    "Mobile App": [
        "mobile", "ios", "android", "iphone", "app crash", "crashes",
        "freeze", "freezes", "push notification", "offline", "sync",
    ],
    "Reporting & Exports": [
        "export", "csv", "pdf", "report", "dashboard", "download",
        "chart", "filter", "analytics", "schedule",
    ],
}

HIGH_SEVERITY_CUES = [
    "charged twice", "double charge", "urgent", "blocked", "cannot access",
    "can't log in", "crash", "crashes", "outage", "data loss", "failed", "broken",
]
REQUEST_CUES = ["would like", "could you add", "wish", "feature", "please add", "need a way"]
SUGGESTION_CUES = ["suggest", "it would be nice", "maybe", "consider adding", "improve"]
COMPLAINT_CUES = [
    "fail", "failed", "failing", "error", "broken", "crash", "crashes",
    "charged", "timeout", "stuck", "cannot", "can't", "doesn't work", "wrong", "freeze",
]


# ---------------------------------------------------------------------------
# BLOCK 3: AGENT 1 — Structured Issue Extractor
# Filters out Agent small talk, extracts customer issues + exact verbatim spans.
# ---------------------------------------------------------------------------

def _detect_product_area(text: str) -> str:
    lower = text.lower()
    best_area = "General"
    best_hits = 0
    for area, keywords in PRODUCT_AREA_KEYWORDS.items():
        hits = sum(1 for kw in keywords if kw in lower)
        if hits > best_hits:
            best_hits = hits
            best_area = area
    return best_area


def _classify_sentence(text: str) -> tuple[str, str, str]:
    """Return (category, sentiment, severity) using clear, testable rules."""
    lower = text.lower()
    if any(cue in lower for cue in COMPLAINT_CUES):
        category = "complaint"
        sentiment = "negative"
    elif any(cue in lower for cue in REQUEST_CUES):
        category = "request"
        sentiment = "neutral"
    elif any(cue in lower for cue in SUGGESTION_CUES):
        category = "suggestion"
        sentiment = "neutral"
    else:
        return "other", "neutral", "low"

    if any(cue in lower for cue in HIGH_SEVERITY_CUES):
        severity = "high"
    elif category == "complaint":
        severity = "medium"
    else:
        severity = "low"
    return category, sentiment, severity


def extract_issues_node(state: PipelineState) -> dict:
    """Agent 1: Pull distinct customer issues with exact verbatim evidence quotes."""
    raw_text = state["raw_text"]
    transcript_id = state["transcript_id"]
    issues: list[ExtractedIssue] = []

    # Step A: Walk line by line so we can keep exact character offsets
    cursor = 0
    for line in raw_text.splitlines(keepends=True):
        stripped = line.strip()
        # Ignore support agent lines and empty lines
        if stripped.lower().startswith(("agent:", "support:", "rep:")):
            cursor += len(line)
            continue

        # Strip optional "Customer:" prefix while tracking exact character offset
        prefix_match = re.match(r"^(customer|caller|user)\s*:\s*", line, flags=re.IGNORECASE)
        content_start = cursor + (prefix_match.end() if prefix_match else 0)
        content = line[prefix_match.end():] if prefix_match else line

        # Step B: Split the customer turn into individual sentences
        for sent_match in re.finditer(r"[^.!?\n]+[.!?]?", content):
            sentence = sent_match.group(0).strip()
            if len(sentence) < 18:
                continue

            category, sentiment, severity = _classify_sentence(sentence)
            if category == "other":
                continue

            char_start = content_start + sent_match.start()
            char_end = content_start + sent_match.end()
            product_area = _detect_product_area(sentence)
            issue_hash = hashlib.md5(f"{transcript_id}:{char_start}:{sentence}".encode()).hexdigest()[:8]

            issues.append(
                ExtractedIssue(
                    issue_id=f"ISS-{issue_hash.upper()}",
                    transcript_id=transcript_id,
                    summary=sentence if len(sentence) <= 110 else sentence[:107] + "...",
                    category=category,        # type: ignore[arg-type]
                    product_area=product_area,
                    sentiment=sentiment,      # type: ignore[arg-type]
                    severity=severity,        # type: ignore[arg-type]
                    evidence_excerpt=sentence,
                    char_start=char_start,
                    char_end=char_end,
                )
            )
        cursor += len(line)

    trace = list(state.get("agent_trace", []))
    trace.append(
        f"Agent 1 (Extractor): Scanned transcript and extracted {len(issues)} distinct customer issue(s)."
    )
    return {"extracted_issues": issues, "agent_trace": trace}


# ---------------------------------------------------------------------------
# BLOCK 4: AGENT 2 — Ticket Matcher (TF-IDF + Cosine Similarity + No-Match Guard)
# Weights ticket summary 2x higher than description so titles carry more signal.
# ---------------------------------------------------------------------------

def _ticket_to_searchable_doc(ticket: TicketInput) -> str:
    """Repeat summary twice so summary terms carry higher TF-IDF weight."""
    labels_text = " ".join(ticket.labels)
    return f"{ticket.summary} {ticket.summary} {ticket.product_area} {labels_text} {ticket.description}"


def match_tickets_node(state: PipelineState) -> dict:
    """Agent 2: Match each extracted issue against the Jira backlog using TF-IDF."""
    issues = state["extracted_issues"]
    tickets = state["tickets"]
    threshold = state["match_threshold"]
    top_k = state["top_k"]

    raw_matches: dict[str, list[dict]] = {}
    trace = list(state.get("agent_trace", []))

    if not tickets:
        for issue in issues:
            raw_matches[issue.issue_id] = []
        trace.append("Agent 2 (Matcher): Backlog is empty — all issues marked No Match.")
        return {"raw_matches": raw_matches, "agent_trace": trace}

    # Build one shared TF-IDF vocabulary across all Jira tickets + extracted issues
    ticket_docs = [_ticket_to_searchable_doc(t) for t in tickets]
    issue_docs = [f"{i.summary} {i.product_area} {i.evidence_excerpt}" for i in issues]

    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    matrix = vectorizer.fit_transform(ticket_docs + issue_docs)
    feature_names = vectorizer.get_feature_names_out()

    ticket_matrix = matrix[: len(tickets)]
    issue_matrix = matrix[len(tickets) :]
    sim_scores = cosine_similarity(issue_matrix, ticket_matrix)

    no_match_count = 0
    for idx, issue in enumerate(issues):
        scores_row = sim_scores[idx]
        issue_vec = issue_matrix[idx].toarray().ravel()

        hits = []
        for t_idx, score in enumerate(scores_row):
            # Critical Guardrail: reject weak similarity scores cleanly!
            if float(score) < threshold:
                continue

            ticket = tickets[t_idx]
            ticket_vec = ticket_matrix[t_idx].toarray().ravel()

            # Compute exact per-term TF-IDF contribution for explainability
            contributions = issue_vec * ticket_vec
            top_term_indices = contributions.argsort()[::-1][:5]
            overlapping_terms = [
                {"term": str(feature_names[i]), "weight": round(float(contributions[i]), 3)}
                for i in top_term_indices
                if contributions[i] > 0
            ]

            hits.append(
                {
                    "ticket": ticket,
                    "match_score": round(float(score), 3),
                    "overlapping_terms": overlapping_terms,
                    "product_area_aligned": (
                        issue.product_area.lower() == ticket.product_area.lower()
                    ),
                }
            )

        # Sort strictly by match_score and keep top_k candidates
        hits.sort(key=lambda h: h["match_score"], reverse=True)
        hits = hits[:top_k]
        if not hits:
            no_match_count += 1
        raw_matches[issue.issue_id] = hits

    trace.append(
        f"Agent 2 (Matcher): Scored {len(issues)} issue(s) against {len(tickets)} Jira tickets "
        f"(threshold={threshold:.2f}). {no_match_count} issue(s) triggered the No-Match guardrail."
    )
    return {"raw_matches": raw_matches, "agent_trace": trace}


# ---------------------------------------------------------------------------
# BLOCK 5: AGENT 3 — Transparent Business Priority Ranker
# Strictly separates Match Confidence from Prioritisation Recommendation Score!
# Formula: recommendation_score = 0.45*severity + 0.30*frequency + 0.25*impact
# ---------------------------------------------------------------------------

SEVERITY_MAP = {"high": 1.0, "medium": 0.6, "low": 0.3}
PRIORITY_IMPACT_MAP = {"critical": 1.0, "high": 0.85, "medium": 0.55, "low": 0.25}


def rank_candidates_node(state: PipelineState) -> dict:
    """Agent 3: Add transparent recommendation_score without altering match_score."""
    raw_matches = state["raw_matches"]
    issues_by_id = {i.issue_id: i for i in state["extracted_issues"]}

    # Count how often each product area appears in this call (frequency signal)
    area_counts: dict[str, int] = {}
    for issue in state["extracted_issues"]:
        area_counts[issue.product_area] = area_counts.get(issue.product_area, 0) + 1

    ranked_matches: dict[str, list[dict]] = {}
    for issue_id, hits in raw_matches.items():
        issue = issues_by_id[issue_id]
        severity_norm = SEVERITY_MAP.get(issue.severity, 0.5)
        frequency_norm = min(1.0, area_counts.get(issue.product_area, 1) / 3.0)

        enriched = []
        for rank_idx, hit in enumerate(hits, start=1):
            ticket: TicketInput = hit["ticket"]
            impact_norm = PRIORITY_IMPACT_MAP.get(ticket.priority.lower(), 0.5)

            # Transparent weighted business formula (never hides match_score!)
            w1, w2, w3 = 0.45, 0.30, 0.25
            rec_score = round(w1 * severity_norm + w2 * frequency_norm + w3 * impact_norm, 3)

            enriched.append(
                {
                    **hit,
                    "rank": rank_idx,
                    "recommendation_score": rec_score,
                    "factor_breakdown": {
                        "severity_norm": round(severity_norm, 2),
                        "severity_weight": w1,
                        "frequency_norm": round(frequency_norm, 2),
                        "frequency_weight": w2,
                        "impact_norm": round(impact_norm, 2),
                        "impact_weight": w3,
                    },
                }
            )
        ranked_matches[issue_id] = enriched

    trace = list(state.get("agent_trace", []))
    trace.append(
        "Agent 3 (Ranker): Computed transparent Recommendation Scores (45% severity, 30% frequency, 25% ticket impact) separately from Match Confidence."
    )
    return {"ranked_matches": ranked_matches, "agent_trace": trace}


# ---------------------------------------------------------------------------
# BLOCK 6: AGENT 4 — Plain-English Explainer
# Turns raw TF-IDF math into clear, reviewer-ready explanations.
# ---------------------------------------------------------------------------

def explain_matches_node(state: PipelineState) -> dict:
    """Agent 4: Build human-readable explanations and final IssueMatchResult objects."""
    final_results: list[IssueMatchResult] = []
    threshold = state["match_threshold"]

    for issue in state["extracted_issues"]:
        hits = state["ranked_matches"].get(issue.issue_id, [])

        if not hits:
            final_results.append(
                IssueMatchResult(
                    issue=issue,
                    is_no_match=True,
                    candidates=[],
                    no_match_reason=(
                        f"No Jira ticket reached the minimum similarity threshold ({threshold:.2f}). "
                        "This may be a brand-new issue that needs a new backlog ticket."
                    ),
                )
            )
            continue

        candidates: list[CandidateMatch] = []
        for hit in hits:
            ticket: TicketInput = hit["ticket"]
            terms_str = ", ".join(t["term"] for t in hit["overlapping_terms"]) or "general context"
            area_note = (
                f"Both belong to '{issue.product_area}'."
                if hit["product_area_aligned"]
                else f"Heads-up: customer area is '{issue.product_area}', ticket area is '{ticket.product_area}'."
            )
            status_warning = (
                f" Note: ticket status is '{ticket.status}'."
                if ticket.status.lower() in {"closed", "done", "won't fix"}
                else ""
            )
            explanation = (
                f"Matched on shared terms ({terms_str}) with {hit['match_score']:.0%} text similarity. "
                f"{area_note}{status_warning}"
            )

            candidates.append(
                CandidateMatch(
                    ticket_key=ticket.external_key,
                    ticket_summary=ticket.summary,
                    ticket_status=ticket.status,
                    ticket_priority=ticket.priority,
                    match_score=hit["match_score"],
                    recommendation_score=hit["recommendation_score"],
                    rank=hit["rank"],
                    overlapping_terms=hit["overlapping_terms"],
                    product_area_aligned=hit["product_area_aligned"],
                    factor_breakdown=hit["factor_breakdown"],
                    explanation=explanation,
                )
            )

        final_results.append(
            IssueMatchResult(issue=issue, is_no_match=False, candidates=candidates)
        )

    trace = list(state.get("agent_trace", []))
    trace.append(
        f"Agent 4 (Explainer): Packaged {len(final_results)} reviewer-ready result card(s) with evidence quotes and overlapping keywords."
    )
    return {"final_results": final_results, "agent_trace": trace}


# ---------------------------------------------------------------------------
# BLOCK 7: Wire the LangGraph StateGraph (Conditional Edge Included!)
# ---------------------------------------------------------------------------

def _route_after_extraction(state: PipelineState) -> str:
    """Skip matching cleanly if the call had zero actionable customer issues."""
    if not state.get("extracted_issues"):
        return "empty_call"
    return "match_tickets"


def build_voc_graph():
    """Compile and return the 4-agent LangGraph pipeline."""
    graph = StateGraph(PipelineState)

    # Register our 4 specialist agents as graph nodes
    graph.add_node("extract_issues", extract_issues_node)
    graph.add_node("match_tickets", match_tickets_node)
    graph.add_node("rank_candidates", rank_candidates_node)
    graph.add_node("explain_matches", explain_matches_node)

    # Connect them in order, with a smart shortcut if no issues were found
    graph.add_edge(START, "extract_issues")
    graph.add_conditional_edges(
        "extract_issues",
        _route_after_extraction,
        {"match_tickets": "match_tickets", "empty_call": END},
    )
    graph.add_edge("match_tickets", "rank_candidates")
    graph.add_edge("rank_candidates", "explain_matches")
    graph.add_edge("explain_matches", END)

    return graph.compile()
