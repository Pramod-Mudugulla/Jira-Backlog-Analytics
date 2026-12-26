"""
adapters.py — Backlog Source Adapter (Port & Adapter Pattern)

Why this file exists:
In Sprint 1, we load Jira tickets from CSV or JSON files.
In Sprint 2, you will connect to the real Jira REST API.

Because both adapters obey the EXACT same contract (`BacklogSourceAdapter`),
you can swap CSV for Live Jira later without changing a single line of
the LangGraph matching agents!
"""

from __future__ import annotations

import csv
import io
import json
from typing import Protocol

from pydantic import ValidationError

from models import TicketInput


# ---------------------------------------------------------------------------
# BLOCK 1: The Plug Socket (Protocol / Interface)
# Any backlog source (CSV, JSON, Live Jira, Linear) simply implements this.
# ---------------------------------------------------------------------------

class BacklogSourceAdapter(Protocol):
    """Contract that every backlog source must follow."""

    def fetch_tickets(self) -> tuple[list[TicketInput], list[str]]:
        """Return (valid_tickets, row_level_error_messages)."""
        ...


# ---------------------------------------------------------------------------
# BLOCK 2: Sprint 1 Implementation — Defensive CSV / JSON Import Adapter
# Never crashes on one bad row; collects clean error messages instead.
# ---------------------------------------------------------------------------

class CsvJsonImportAdapter:
    """Safely parses Jira tickets from either JSON or CSV text."""

    def __init__(self, raw_content: str, file_format: str = "json") -> None:
        self.raw_content = raw_content.strip()
        self.file_format = file_format.lower()

    def fetch_tickets(self) -> tuple[list[TicketInput], list[str]]:
        if not self.raw_content:
            return [], ["Uploaded backlog file is empty."]

        if self.file_format == "json":
            return self._parse_json()
        if self.file_format == "csv":
            return self._parse_csv()
        return [], [f"Unsupported format '{self.file_format}'. Use 'json' or 'csv'."]

    def _parse_json(self) -> tuple[list[TicketInput], list[str]]:
        try:
            payload = json.loads(self.raw_content)
        except json.JSONDecodeError as exc:
            return [], [f"Invalid JSON syntax: {exc.msg} (line {exc.lineno})."]

        if not isinstance(payload, list):
            return [], ["JSON backlog must be a list of ticket objects."]

        valid_tickets: list[TicketInput] = []
        errors: list[str] = []

        for idx, row in enumerate(payload, start=1):
            try:
                valid_tickets.append(TicketInput(**row))
            except (ValidationError, TypeError) as exc:
                errors.append(f"Row {idx}: {exc}")

        return valid_tickets, errors

    def _parse_csv(self) -> tuple[list[TicketInput], list[str]]:
        reader = csv.DictReader(io.StringIO(self.raw_content))
        required_cols = {"external_key", "summary"}
        if not reader.fieldnames or not required_cols.issubset(set(reader.fieldnames)):
            return [], ["CSV must contain at least 'external_key' and 'summary' columns."]

        valid_tickets: list[TicketInput] = []
        errors: list[str] = []

        for idx, row in enumerate(reader, start=2):
            try:
                raw_labels = row.get("labels", "") or ""
                labels = [tag.strip() for tag in raw_labels.split(",") if tag.strip()]
                ticket = TicketInput(
                    external_key=(row.get("external_key") or "").strip(),
                    summary=(row.get("summary") or "").strip(),
                    description=(row.get("description") or "").strip(),
                    status=(row.get("status") or "Open").strip(),
                    priority=(row.get("priority") or "Medium").strip(),
                    product_area=(row.get("product_area") or "General").strip(),
                    labels=labels,
                )
                valid_tickets.append(ticket)
            except ValidationError as exc:
                errors.append(f"CSV line {idx}: {exc}")

        return valid_tickets, errors


# ---------------------------------------------------------------------------
# BLOCK 3: Sprint 2 Blueprint — Live Jira API Adapter (Stub for Learning)
# Notice it implements the exact same `fetch_tickets()` method!
# ---------------------------------------------------------------------------

class LiveJiraApiAdapter:
    """Sprint 2 placeholder showing how read-only Jira OAuth plugs right in."""

    def __init__(self, base_url: str, project_key: str, api_token: str) -> None:
        self.base_url = base_url
        self.project_key = project_key
        self.api_token = api_token

    def fetch_tickets(self) -> tuple[list[TicketInput], list[str]]:
        raise NotImplementedError(
            "Sprint 2 feature: connect via read-only GET /rest/api/3/search."
        )
