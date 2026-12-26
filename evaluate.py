"""
evaluate.py — Measure Matcher Quality (Precision@1, Recall@5, No-Match Accuracy)

Run directly from terminal:
    python evaluate.py
    python evaluate.py --threshold 0.18

Why this file matters:
Instead of guessing "feels good", Information Retrieval engineers measure
matching quality against a labelled ground-truth dataset (`data/eval_dataset.json`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from adapters import CsvJsonImportAdapter
from agents import match_tickets_node
from models import ExtractedIssue

DATA_DIR = Path(__file__).parent / "data"


def run_evaluation(threshold: float = 0.15, top_k: int = 5) -> tuple[dict, list[dict]]:
    """Evaluate TF-IDF matching against labelled ground-truth issues."""
    tickets_json = (DATA_DIR / "jira_backlog.json").read_text(encoding="utf-8")
    tickets, _ = CsvJsonImportAdapter(tickets_json, "json").fetch_tickets()
    eval_items = json.loads((DATA_DIR / "eval_dataset.json").read_text(encoding="utf-8"))

    # Build ExtractedIssue objects directly from the labelled test dataset
    issues = [
        ExtractedIssue(
            issue_id=item["id"],
            transcript_id="EVAL",
            summary=item["issue_text"],
            category="complaint",
            product_area=item["product_area"],
            sentiment="negative",
            severity="high",
            evidence_excerpt=item["issue_text"],
            char_start=0,
            char_end=len(item["issue_text"]),
        )
        for item in eval_items
    ]

    state_out = match_tickets_node(
        {
            "transcript_id": "EVAL",
            "raw_text": "",
            "tickets": tickets,
            "match_threshold": threshold,
            "top_k": top_k,
            "extracted_issues": issues,
            "raw_matches": {},
            "ranked_matches": {},
            "final_results": [],
            "agent_trace": [],
        }
    )

    raw_matches = state_out["raw_matches"]

    p1_hits = 0
    p1_total = 0
    recall_scores: list[float] = []
    no_match_correct = 0
    no_match_total = 0
    details: list[dict] = []

    for item in eval_items:
        expected = item["expected_keys"]  # empty list means ground truth is NO_MATCH
        hits = raw_matches.get(item["id"], [])
        predicted_keys = [h["ticket"].external_key for h in hits]
        top_score = hits[0]["match_score"] if hits else 0.0

        if not expected:
            no_match_total += 1
            passed = len(predicted_keys) == 0
            if passed:
                no_match_correct += 1
            verdict = "PASS (True No-Match)" if passed else "FAIL (False Positive)"
        else:
            p1_total += 1
            rank1_ok = bool(predicted_keys) and predicted_keys[0] in expected
            if rank1_ok:
                p1_hits += 1
            found_in_top5 = len(set(predicted_keys) & set(expected))
            recall_scores.append(found_in_top5 / len(expected))
            verdict = "PASS (Rank #1)" if rank1_ok else (
                "PARTIAL (In Top 5)" if found_in_top5 > 0 else "FAIL (Missed)"
            )

        details.append(
            {
                "id": item["id"],
                "issue": item["issue_text"][:60] + ("..." if len(item["issue_text"]) > 60 else ""),
                "expected": ", ".join(expected) if expected else "NO_MATCH",
                "predicted_top": predicted_keys[0] if predicted_keys else "NO_MATCH",
                "top_score": top_score,
                "verdict": verdict,
            }
        )

    metrics = {
        "threshold": threshold,
        "precision_at_1": round(p1_hits / p1_total, 3) if p1_total else 0.0,
        "recall_at_5": round(sum(recall_scores) / len(recall_scores), 3) if recall_scores else 0.0,
        "no_match_accuracy": round(no_match_correct / no_match_total, 3) if no_match_total else 0.0,
    }
    return metrics, details


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate VoC-to-Jira Matcher")
    parser.add_argument("--threshold", type=float, default=0.15)
    args = parser.parse_args()

    summary, rows = run_evaluation(threshold=args.threshold)
    print(f"\n=== Evaluation Summary (threshold={summary['threshold']}) ===")
    print(f"Precision@1       : {summary['precision_at_1']:.1%}")
    print(f"Recall@5          : {summary['recall_at_5']:.1%}")
    print(f"No-Match Accuracy : {summary['no_match_accuracy']:.1%}\n")
    for r in rows:
        print(f"[{r['verdict']:21}] {r['id']} | exp={r['expected']:12} | got={r['predicted_top']:10} ({r['top_score']:.2f})")
