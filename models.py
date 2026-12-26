"""
models.py — Data Shapes (Pydantic) & Simple Local Database (SQLite)

Think of this file as two things:
1. "Forms" (Pydantic models) that check data before it enters our system.
2. "Filing Cabinet" (SQLite tables) that remembers transcripts, tickets,
   matches, and human reviewer decisions even after you close the app.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# BLOCK 1: Data Shapes (Pydantic Models)
# Every piece of data moving through our app follows one of these strict shapes.
# ---------------------------------------------------------------------------

class TicketInput(BaseModel):
    """One Jira ticket imported from CSV, JSON, or (later) live Jira API."""
    external_key: str = Field(..., min_length=2, description="Unique Jira ID like PAY-101")
    summary: str = Field(..., min_length=3)
    description: str = ""
    status: str = "Open"
    priority: str = "Medium"
    product_area: str = "General"
    labels: list[str] = Field(default_factory=list)


class ExtractedIssue(BaseModel):
    """One distinct customer problem pulled out of a call transcript."""
    issue_id: str
    transcript_id: str
    summary: str
    category: Literal["complaint", "request", "suggestion", "other"]
    product_area: str
    sentiment: Literal["negative", "neutral", "positive"]
    severity: Literal["high", "medium", "low"]
    evidence_excerpt: str  # Exact verbatim quote from the customer
    char_start: int        # Exact start index in the transcript
    char_end: int          # Exact end index in the transcript


class CandidateMatch(BaseModel):
    """A Jira ticket matched to an issue — with Match Score SEPARATE from Priority."""
    ticket_key: str
    ticket_summary: str
    ticket_status: str
    ticket_priority: str
    match_score: float            # 0.0 to 1.0: Pure text similarity (IR relevance)
    recommendation_score: float   # 0.0 to 1.0: Business signal formula (not match score!)
    rank: int
    overlapping_terms: list[dict] # [{"term": "refund", "weight": 0.42}, ...]
    product_area_aligned: bool
    factor_breakdown: dict        # Transparent weights used for recommendation_score
    explanation: str              # Plain-English "Why it matched"


class IssueMatchResult(BaseModel):
    """Final output for one extracted issue: either top candidates or explicit No Match."""
    issue: ExtractedIssue
    is_no_match: bool
    candidates: list[CandidateMatch] = Field(default_factory=list)
    no_match_reason: Optional[str] = None


class ReviewerDecision(BaseModel):
    """Human-in-the-loop audit record saved by a QA analyst or Product Manager."""
    issue_id: str
    candidate_ticket_key: Optional[str] = None  # None when decision is no_suitable_ticket
    decision_type: Literal["relevant", "not_relevant", "no_suitable_ticket"]
    notes: str = ""
    reviewer_id: str = "reviewer_1"
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


# ---------------------------------------------------------------------------
# BLOCK 2: Simple SQLite Filing Cabinet (Database)
# Keeps everything saved locally in a single file: voc_jira.db
# ---------------------------------------------------------------------------

class LocalDatabase:
    """Clean, zero-magic SQLite wrapper covering all 6 Sprint 01 entities."""

    def __init__(self, db_path: str | Path = "voc_jira.db") -> None:
        self.db_path = str(db_path)
        self._init_tables()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_tables(self) -> None:
        """Create the 6 core tables if they do not exist yet."""
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS transcripts (
                    id TEXT PRIMARY KEY,
                    source_ref TEXT NOT NULL,
                    raw_text TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS processing_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    transcript_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    duration_ms REAL NOT NULL,
                    matcher_version TEXT NOT NULL,
                    error_message TEXT,
                    completed_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS backlog_tickets (
                    external_key TEXT PRIMARY KEY,
                    summary TEXT NOT NULL,
                    description TEXT NOT NULL,
                    status TEXT NOT NULL,
                    priority TEXT NOT NULL,
                    product_area TEXT NOT NULL,
                    labels_json TEXT NOT NULL,
                    imported_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS extracted_issues (
                    issue_id TEXT PRIMARY KEY,
                    transcript_id TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    category TEXT NOT NULL,
                    product_area TEXT NOT NULL,
                    sentiment TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    evidence_excerpt TEXT NOT NULL,
                    char_start INTEGER NOT NULL,
                    char_end INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS candidate_matches (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    issue_id TEXT NOT NULL,
                    ticket_key TEXT,
                    match_score REAL NOT NULL,
                    recommendation_score REAL NOT NULL,
                    rank INTEGER NOT NULL,
                    explanation_json TEXT NOT NULL,
                    is_no_match INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS reviewer_decisions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    issue_id TEXT NOT NULL,
                    candidate_ticket_key TEXT,
                    decision_type TEXT NOT NULL,
                    notes TEXT NOT NULL,
                    reviewer_id TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    def upsert_tickets(self, tickets: list[TicketInput]) -> dict:
        """Insert new Jira tickets or update existing ones by external_key."""
        now = datetime.now(timezone.utc).isoformat()
        imported = 0
        with self._connect() as conn:
            for ticket in tickets:
                conn.execute(
                    """
                    INSERT INTO backlog_tickets
                        (external_key, summary, description, status, priority,
                         product_area, labels_json, imported_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(external_key) DO UPDATE SET
                        summary=excluded.summary,
                        description=excluded.description,
                        status=excluded.status,
                        priority=excluded.priority,
                        product_area=excluded.product_area,
                        labels_json=excluded.labels_json,
                        imported_at=excluded.imported_at
                    """,
                    (
                        ticket.external_key,
                        ticket.summary,
                        ticket.description,
                        ticket.status,
                        ticket.priority,
                        ticket.product_area,
                        json.dumps(ticket.labels),
                        now,
                    ),
                )
                imported += 1
        return {"imported": imported}

    def list_tickets(self) -> list[TicketInput]:
        """Load all Jira backlog tickets from SQLite."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM backlog_tickets ORDER BY external_key"
            ).fetchall()
        return [
            TicketInput(
                external_key=r["external_key"],
                summary=r["summary"],
                description=r["description"],
                status=r["status"],
                priority=r["priority"],
                product_area=r["product_area"],
                labels=json.loads(r["labels_json"]),
            )
            for r in rows
        ]

    def save_transcript(self, transcript_id: str, source_ref: str, raw_text: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO transcripts (id, source_ref, raw_text, status, created_at)
                VALUES (?, ?, ?, 'processed', ?)
                """,
                (transcript_id, source_ref, raw_text, now),
            )

    def save_run_results(
        self,
        transcript_id: str,
        results: list[IssueMatchResult],
        duration_ms: float,
        matcher_version: str = "tfidf-v1",
    ) -> None:
        """Persist extracted issues, candidate matches, and run timing."""
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO processing_runs
                    (transcript_id, status, duration_ms, matcher_version, completed_at)
                VALUES (?, 'completed', ?, ?, ?)
                """,
                (transcript_id, duration_ms, matcher_version, now),
            )
            for res in results:
                issue = res.issue
                conn.execute(
                    """
                    INSERT OR REPLACE INTO extracted_issues
                        (issue_id, transcript_id, summary, category, product_area,
                         sentiment, severity, evidence_excerpt, char_start, char_end)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        issue.issue_id,
                        issue.transcript_id,
                        issue.summary,
                        issue.category,
                        issue.product_area,
                        issue.sentiment,
                        issue.severity,
                        issue.evidence_excerpt,
                        issue.char_start,
                        issue.char_end,
                    ),
                )
                conn.execute("DELETE FROM candidate_matches WHERE issue_id = ?", (issue.issue_id,))
                if res.is_no_match:
                    conn.execute(
                        """
                        INSERT INTO candidate_matches
                            (issue_id, ticket_key, match_score, recommendation_score,
                             rank, explanation_json, is_no_match)
                        VALUES (?, NULL, 0.0, 0.0, 0, ?, 1)
                        """,
                        (issue.issue_id, json.dumps({"reason": res.no_match_reason})),
                    )
                else:
                    for cand in res.candidates:
                        conn.execute(
                            """
                            INSERT INTO candidate_matches
                                (issue_id, ticket_key, match_score, recommendation_score,
                                 rank, explanation_json, is_no_match)
                            VALUES (?, ?, ?, ?, ?, ?, 0)
                            """,
                            (
                                issue.issue_id,
                                cand.ticket_key,
                                cand.match_score,
                                cand.recommendation_score,
                                cand.rank,
                                json.dumps(
                                    {
                                        "explanation": cand.explanation,
                                        "overlapping_terms": cand.overlapping_terms,
                                        "factor_breakdown": cand.factor_breakdown,
                                    }
                                ),
                            ),
                        )

    def save_decision(self, decision: ReviewerDecision) -> None:
        """Save a human reviewer's feedback so it survives page refreshes."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO reviewer_decisions
                    (issue_id, candidate_ticket_key, decision_type, notes, reviewer_id, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    decision.issue_id,
                    decision.candidate_ticket_key,
                    decision.decision_type,
                    decision.notes,
                    decision.reviewer_id,
                    decision.created_at,
                ),
            )

    def list_decisions(self, issue_id: Optional[str] = None) -> list[ReviewerDecision]:
        with self._connect() as conn:
            if issue_id:
                rows = conn.execute(
                    "SELECT * FROM reviewer_decisions WHERE issue_id = ? ORDER BY id DESC",
                    (issue_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM reviewer_decisions ORDER BY id DESC"
                ).fetchall()
        return [
            ReviewerDecision(
                issue_id=r["issue_id"],
                candidate_ticket_key=r["candidate_ticket_key"],
                decision_type=r["decision_type"],
                notes=r["notes"],
                reviewer_id=r["reviewer_id"],
                created_at=r["created_at"],
            )
            for r in rows
        ]
