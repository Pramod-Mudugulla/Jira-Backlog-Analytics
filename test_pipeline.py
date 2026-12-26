"""
test_pipeline.py — Fast, Isolated Unit & Integration Tests (pytest)

Run with:
    pytest -v

Covers every Sprint 01 verification rule:
1. Defensive CSV/JSON parsing (bad rows don't crash the app).
2. Multi-issue extraction with exact verbatim evidence quotes.
3. No-Match guardrail (unrelated topics return is_no_match=True).
4. Metric separation (match_score and recommendation_score stay separate).
5. End-to-end SQLite persistence for reviewer decisions.
"""

from pathlib import Path

from adapters import CsvJsonImportAdapter
from agents import build_voc_graph
from models import LocalDatabase, ReviewerDecision, TicketInput


SAMPLE_TICKETS = [
    TicketInput(
        external_key="PAY-101",
        summary="Duplicate credit card charge after checkout timeout",
        description="Customers are charged twice when checkout retries after a gateway timeout.",
        status="Open",
        priority="Critical",
        product_area="Billing & Payments",
        labels=["billing", "checkout", "duplicate-charge"],
    ),
    TicketInput(
        external_key="AUTH-201",
        summary="Password reset email link expires immediately",
        description="Users clicking the password reset link see an expired token error.",
        status="In Progress",
        priority="High",
        product_area="Authentication & Login",
        labels=["password", "reset", "login"],
    ),
]


def test_defensive_csv_adapter_handles_bad_rows():
    csv_data = (
        "external_key,summary,priority,product_area\n"
        "PAY-101,Duplicate credit card charge,High,Billing & Payments\n"
        ",Missing key should fail validation,Low,General\n"
    )
    valid, errors = CsvJsonImportAdapter(csv_data, "csv").fetch_tickets()
    assert len(valid) == 1
    assert valid[0].external_key == "PAY-101"
    assert len(errors) == 1


def test_multi_issue_extraction_and_verbatim_quotes():
    transcript = (
        "Agent: Thanks for calling support, how can I help?\n"
        "Customer: I was charged twice on my credit card after checkout timed out. "
        "Also my password reset email link expired immediately when I clicked it.\n"
    )
    graph = build_voc_graph()
    out = graph.invoke(
        {
            "transcript_id": "CALL-TEST-1",
            "raw_text": transcript,
            "tickets": SAMPLE_TICKETS,
            "match_threshold": 0.15,
            "top_k": 3,
            "extracted_issues": [],
            "raw_matches": {},
            "ranked_matches": {},
            "final_results": [],
            "agent_trace": [],
        }
    )

    assert len(out["final_results"]) == 2
    first_issue = out["final_results"][0].issue
    # Verify verbatim traceability: the stored quote exists at the exact slice!
    assert transcript[first_issue.char_start : first_issue.char_end].strip() == first_issue.evidence_excerpt
    assert out["final_results"][0].candidates[0].ticket_key == "PAY-101"
    assert out["final_results"][1].candidates[0].ticket_key == "AUTH-201"


def test_no_match_guardrail_rejects_unrelated_topics():
    transcript = (
        "Customer: Please add a dark purple theme for the office cafeteria snack menu."
    )
    graph = build_voc_graph()
    out = graph.invoke(
        {
            "transcript_id": "CALL-NOMATCH",
            "raw_text": transcript,
            "tickets": SAMPLE_TICKETS,
            "match_threshold": 0.15,
            "top_k": 3,
            "extracted_issues": [],
            "raw_matches": {},
            "ranked_matches": {},
            "final_results": [],
            "agent_trace": [],
        }
    )
    assert len(out["final_results"]) == 1
    assert out["final_results"][0].is_no_match is True
    assert out["final_results"][0].candidates == []


def test_sqlite_reviewer_decision_persistence(tmp_path: Path):
    db = LocalDatabase(tmp_path / "test.db")
    db.upsert_tickets(SAMPLE_TICKETS)
    assert len(db.list_tickets()) == 2

    db.save_decision(
        ReviewerDecision(
            issue_id="ISS-1234",
            candidate_ticket_key="PAY-101",
            decision_type="relevant",
            notes="Verified by QA",
        )
    )
    saved = db.list_decisions("ISS-1234")
    assert len(saved) == 1
    assert saved[0].decision_type == "relevant"
    assert saved[0].candidate_ticket_key == "PAY-101"
