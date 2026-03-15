"""Read and append review issues under `review/issues.json`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from embodied_data_demo.dataset.schemas import build_issue_record
from embodied_data_demo.review.session_loader import LoadedSession


class IssueManager:
    """Append-only issue manager backed by a JSON array file."""

    def __init__(self, session: LoadedSession) -> None:
        self.session = session
        self.path = self.session.review_dir / "issues.json"

    def load_issues(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Failed to parse issues file {self.path}: {exc}") from exc

    def add_issue(
        self,
        *,
        frame_id: int,
        time_ms: float,
        issue_type: str,
        target: str,
        note: str,
    ) -> dict[str, Any]:
        issues = self.load_issues()
        next_issue_id = f"issue_{len(issues) + 1:05d}"
        issue_record = build_issue_record(
            issue_id=next_issue_id,
            frame_id=frame_id,
            time_ms=time_ms,
            issue_type=issue_type,
            target=target,
            note=note,
        )
        issues.append(issue_record)
        with self.path.open("w", encoding="utf-8") as file:
            json.dump(issues, file, ensure_ascii=False, indent=2)
        return issue_record
