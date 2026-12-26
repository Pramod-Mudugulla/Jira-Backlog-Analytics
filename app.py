"""
app.py — Clean, Simple Streamlit UI for VoC-to-Jira Backlog Intelligence

Run locally with:
    streamlit run app.py

This file handles ONLY presentation and user clicks.
All business logic lives cleanly in:
  - models.py   (data shapes + SQLite database)
  - adapters.py (CSV/JSON backlog importer)
  - agents.py   (4-agent LangGraph pipeline)
"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

import streamlit as st

from adapters import CsvJsonImportAdapter
from agents import build_voc_graph
from models import LocalDatabase, ReviewerDecision

DATA_DIR = Path(__file__).parent / "data"


# ---------------------------------------------------------------------------
# BLOCK 1: Page Setup & Cached Resources
# st.cache_resource keeps our compiled LangGraph & SQLite handle ready.
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="VoC to Jira Intelligence",
    layout="wide",
)

@st.cache_resource
def get_db() -> LocalDatabase:
    return LocalDatabase(Path(__file__).parent / "voc_jira.db")

@st.cache_resource
def get_graph():
    return build_voc_graph()

db = get_db()
voc_graph = get_graph()


# ---------------------------------------------------------------------------
# BLOCK 2: Sidebar Controls (Threshold Tuning & Quick Sample Loader)
# ---------------------------------------------------------------------------

st.sidebar.title("Pipeline Settings")
match_threshold = st.sidebar.slider(
    "No-Match Similarity Threshold",
    min_value=0.05,
    max_value=0.50,
    value=0.15,
    step=0.01,
    help="Tickets scoring below this number are rejected so we never force a weak match.",
)
top_k = st.sidebar.slider("Max Candidates per Issue (Top-K)", 1, 5, 3)

if st.sidebar.button("Load Sample Jira Backlog (18 Tickets)", use_container_width=True):
    sample_json = (DATA_DIR / "jira_backlog.json").read_text(encoding="utf-8")
    tickets, errors = CsvJsonImportAdapter(sample_json, "json").fetch_tickets()
    if tickets:
        db.upsert_tickets(tickets)
        st.sidebar.success(f"Loaded {len(tickets)} sample Jira tickets.")
    if errors:
        st.sidebar.error("\n".join(errors))

tickets_in_db = db.list_tickets()
st.sidebar.caption(f"Backlog tickets currently in SQLite: **{len(tickets_in_db)}**")


# ---------------------------------------------------------------------------
# BLOCK 3: Main Tabs
# ---------------------------------------------------------------------------

st.title("Voice of Customer to Jira Backlog Intelligence")
st.caption("Sprint 01 Learning App — Python + LangGraph (4 Agents) + TF-IDF + SQLite + Streamlit")

tab_intake, tab_backlog, tab_eval = st.tabs(
    ["1. Analyze Call Transcript", "2. Jira Backlog Intake", "3. Evaluation Lab"]
)


# ---------------------------------------------------------------------------
# BLOCK 4: TAB 1 — Transcript Intake, LangGraph Execution & Human Review
# ---------------------------------------------------------------------------

with tab_intake:
    sample_calls = json.loads((DATA_DIR / "sample_transcripts.json").read_text(encoding="utf-8"))
    preset_titles = ["(Write or paste my own transcript)"] + [c["title"] for c in sample_calls]

    col_left, col_right = st.columns([1.2, 1])
    with col_left:
        chosen = st.selectbox("Pick a sample call or paste your own:", preset_titles)
        default_text = ""
        source_ref = "manual_paste"
        if chosen != preset_titles[0]:
            matched_call = next(c for c in sample_calls if c["title"] == chosen)
            default_text = matched_call["raw_text"]
            source_ref = matched_call["id"]

        uploaded_txt = st.file_uploader("Or upload a .txt transcript", type=["txt"])
        if uploaded_txt is not None:
            default_text = uploaded_txt.read().decode("utf-8", errors="ignore")
            source_ref = uploaded_txt.name

        raw_transcript = st.text_area(
            "Customer Call Transcript",
            value=default_text,
            height=220,
            placeholder="Agent: Hello!\nCustomer: I was charged twice on my credit card after checkout timed out...",
        )

    with col_right:
        st.subheader("How the 4 LangGraph Agents Run")
        st.markdown(
            """
            1. **Extractor Agent** strips agent small talk and pulls exact customer quotes.
            2. **Matcher Agent** runs TF-IDF + Cosine Similarity and blocks weak matches below threshold.
            3. **Ranker Agent** computes a **separate** Business Recommendation Score (Severity + Frequency + Impact).
            4. **Explainer Agent** lists exact overlapping keywords and plain-English reasoning.
            """
        )
        run_clicked = st.button("Run LangGraph Pipeline", type="primary", use_container_width=True)

    if run_clicked:
        if not raw_transcript.strip():
            st.error("Please paste or upload a non-empty transcript first.")
        elif not tickets_in_db:
            st.warning("Your Jira backlog is empty! Click 'Load Sample Jira Backlog' in the sidebar first.")
        else:
            transcript_id = f"CALL-{uuid.uuid4().hex[:6].upper()}"
            t0 = time.perf_counter()
            output_state = voc_graph.invoke(
                {
                    "transcript_id": transcript_id,
                    "raw_text": raw_transcript,
                    "tickets": tickets_in_db,
                    "match_threshold": match_threshold,
                    "top_k": top_k,
                    "extracted_issues": [],
                    "raw_matches": {},
                    "ranked_matches": {},
                    "final_results": [],
                    "agent_trace": [],
                }
            )
            duration_ms = round((time.perf_counter() - t0) * 1000, 1)

            db.save_transcript(transcript_id, source_ref, raw_transcript)
            db.save_run_results(transcript_id, output_state["final_results"], duration_ms)

            st.session_state["last_output"] = output_state
            st.session_state["last_duration_ms"] = duration_ms

    # Display latest run results + Human Reviewer Actions
    if "last_output" in st.session_state:
        out = st.session_state["last_output"]
        st.divider()
        st.subheader(f"LangGraph Execution Trace ({st.session_state['last_duration_ms']} ms)")
        for step_msg in out["agent_trace"]:
            st.write(f"- {step_msg}")

        results = out["final_results"]
        if not results:
            st.info("No actionable customer complaints, requests, or suggestions were detected in this call.")
        else:
            for res in results:
                issue = res.issue
                st.divider()
                st.markdown(f"### {issue.issue_id} — {issue.summary}")
                st.caption(
                    f"Category: {issue.category}  ·  Area: {issue.product_area}  ·  "
                    f"Severity: {issue.severity}  ·  Span: chars {issue.char_start}–{issue.char_end}"
                )
                st.info(f"**Verbatim Evidence Quote:** \"{issue.evidence_excerpt}\"")

                if res.is_no_match:
                    st.warning(f"**No Suitable Ticket Found** — {res.no_match_reason}")
                else:
                    for cand in res.candidates:
                        c1, c2, c3 = st.columns([2.2, 1, 1])
                        with c1:
                            st.markdown(f"**#{cand.rank} {cand.ticket_key}: {cand.ticket_summary}**")
                            st.caption(f"Status: {cand.ticket_status}  ·  Jira Priority: {cand.ticket_priority}")
                            st.write(cand.explanation)
                            terms_display = ", ".join(
                                f"`{t['term']}` ({t['weight']})" for t in cand.overlapping_terms
                            )
                            st.caption(f"Top overlapping TF-IDF terms: {terms_display}")
                        with c2:
                            st.metric("Match Confidence", f"{cand.match_score:.0%}")
                        with c3:
                            st.metric("Recommendation Score", f"{cand.recommendation_score:.0%}")
                            fb = cand.factor_breakdown
                            st.caption(
                                f"Sev {fb['severity_norm']}×{fb['severity_weight']} + "
                                f"Freq {fb['frequency_norm']}×{fb['frequency_weight']} + "
                                f"Imp {fb['impact_norm']}×{fb['impact_weight']}"
                            )

                # Reviewer Decision Form (persisted directly to SQLite)
                with st.form(key=f"review_{issue.issue_id}"):
                    r1, r2, r3 = st.columns([1.2, 1.2, 2])
                    ticket_choices = [c.ticket_key for c in res.candidates] or ["(None)"]
                    with r1:
                        decision_type = st.selectbox(
                            "Reviewer Verdict",
                            ["relevant", "not_relevant", "no_suitable_ticket"],
                        )
                    with r2:
                        selected_ticket = st.selectbox("Ticket Reviewed", ticket_choices)
                    with r3:
                        notes = st.text_input("Optional Reviewer Note", placeholder="e.g., Confirmed duplicate of PAY-101")
                    if st.form_submit_button("Save Reviewer Decision"):
                        db.save_decision(
                            ReviewerDecision(
                                issue_id=issue.issue_id,
                                candidate_ticket_key=None if decision_type == "no_suitable_ticket" or selected_ticket == "(None)" else selected_ticket,
                                decision_type=decision_type,  # type: ignore[arg-type]
                                notes=notes,
                            )
                        )
                        st.success("Decision saved to SQLite! Refresh the page and it stays recorded.")

                saved_decisions = db.list_decisions(issue.issue_id)
                if saved_decisions:
                    latest = saved_decisions[0]
                    st.caption(
                        f"Saved Review: **{latest.decision_type}** "
                        f"({latest.candidate_ticket_key or 'No ticket'}) — {latest.notes or 'No notes'} "
                        f"at {latest.created_at[:19]}Z"
                    )


# ---------------------------------------------------------------------------
# BLOCK 5: TAB 2 — Backlog Import (CSV or JSON via Adapter Pattern)
# ---------------------------------------------------------------------------

with tab_backlog:
    st.subheader("Import Jira Tickets (CSV or JSON)")
    uploaded_backlog = st.file_uploader("Upload Jira backlog file", type=["json", "csv"])
    if uploaded_backlog is not None:
        ext = uploaded_backlog.name.split(".")[-1].lower()
        raw_content = uploaded_backlog.read().decode("utf-8", errors="ignore")
        tickets, errors = CsvJsonImportAdapter(raw_content, ext).fetch_tickets()
        if tickets:
            summary = db.upsert_tickets(tickets)
            st.success(f"Imported / updated {summary['imported']} valid ticket(s).")
        if errors:
            st.error("Skipped invalid rows:\n" + "\n".join(errors))

    st.dataframe(
        [t.model_dump() for t in db.list_tickets()],
        use_container_width=True,
    )


# ---------------------------------------------------------------------------
# BLOCK 6: TAB 3 — Live Evaluation Lab (Precision@1, Recall@5, No-Match Acc)
# ---------------------------------------------------------------------------

with tab_eval:
    st.subheader("Information Retrieval Evaluation Lab")
    st.write(
        "Runs your Matcher Agent on 16 labelled test issues (11 expected matches + 5 explicit No-Match issues) "
        "using the threshold slider from the sidebar."
    )
    if st.button("Run Evaluation Now", type="primary"):
        from evaluate import run_evaluation

        metrics, details = run_evaluation(threshold=match_threshold)
        m1, m2, m3 = st.columns(3)
        m1.metric("Precision@1", f"{metrics['precision_at_1']:.0%}")
        m2.metric("Recall@5", f"{metrics['recall_at_5']:.0%}")
        m3.metric("No-Match Accuracy", f"{metrics['no_match_accuracy']:.0%}")
        st.dataframe(details, use_container_width=True)
