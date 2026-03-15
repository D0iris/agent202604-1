"""Manifest and report writers for offline_pipeline_v3."""

from __future__ import annotations

from pathlib import Path

from offline_pipeline_v3.io.jsonl_writer import write_json


def write_manifest(path: str | Path, payload: dict) -> Path:
    return write_json(path, payload)


def write_report(path: str | Path, payload: dict) -> Path:
    return write_json(path, payload)
