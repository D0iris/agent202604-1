"""Generate QA reports from completed session artifacts."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from embodied_data_demo.dataset.schemas import build_qa_report_record
from embodied_data_demo.review.session_loader import LoadedSession


@dataclass
class QAAnalyzer:
    """Analyze a loaded session and emit a structured QA report."""

    short_track_threshold_frames: int = 5
    low_confidence_event_threshold: float = 0.75

    def analyze(self, session: LoadedSession) -> dict[str, Any]:
        total_frames = len(session.frames)
        total_tracks = len(session.tracks)
        total_events = len(session.events)
        total_actions = len(session.actions)
        total_utterances = len(session.utterances)
        total_utterance_alignments = len(session.utterance_alignments)
        total_reasoning_records = len(session.reasoning)
        duration_sec = float(session.session_record.get("duration_sec", 0.0))

        object_counts = [len(frame.get("objects", [])) for frame in session.frames]
        total_objects = sum(object_counts)
        avg_objects_per_frame = (total_objects / total_frames) if total_frames else 0.0

        track_durations = [int(track.get("num_frames", 0)) for track in session.tracks]
        avg_track_duration_frames = (
            sum(track_durations) / len(track_durations) if track_durations else 0.0
        )
        short_tracks = [duration for duration in track_durations if duration < self.short_track_threshold_frames]
        short_tracks_ratio = (len(short_tracks) / total_tracks) if total_tracks else 0.0

        occluded_count = 0
        for frame in session.frames:
            for obj in frame.get("objects", []):
                state = obj.get("object_state", {})
                if bool(obj.get("occluded")) or state.get("visibility_state") == "occluded":
                    occluded_count += 1
        occluded_frames_ratio = (occluded_count / total_objects) if total_objects else 0.0

        event_counts = Counter(str(event.get("event_type", "unknown")) for event in session.events)
        action_counts = Counter(str(action.get("action_type", "unknown")) for action in session.actions)
        low_confidence_event_count = sum(
            1
            for event in session.events
            if float(event.get("evidence", {}).get("confidence", 1.0)) < self.low_confidence_event_threshold
        )
        stabilization_summary = dict(
            session.session_record.get("event_stabilization_summary", {}) or {}
        )
        suspected_id_switch_count = int(stabilization_summary.get("suspected_id_switch_count", 0))
        id_switch_count = suspected_id_switch_count
        suppressed_event_count = int(stabilization_summary.get("suppressed_event_count", 0))
        short_gap_relink_count = int(stabilization_summary.get("short_gap_relink_count", 0))
        reasoning_consistent_count = sum(
            1 for record in session.reasoning if str(record.get("consistency", "uncertain")) == "consistent"
        )
        reasoning_inconsistent_count = sum(
            1 for record in session.reasoning if str(record.get("consistency", "uncertain")) == "inconsistent"
        )
        reasoning_incomplete_count = sum(
            1
            for record in session.reasoning
            if list(record.get("missing_fields", []) or [])
            or not bool(record.get("completeness", {}).get("has_goal", False))
            or not bool(record.get("completeness", {}).get("has_reason", False))
            or not bool(record.get("completeness", {}).get("has_success_criterion", False))
        )
        aligned_utterances_count = sum(
            1
            for record in session.utterance_alignments
            if record.get("linked_action_ids")
            or record.get("linked_event_ids")
            or record.get("target_object_candidates")
        )
        utterance_alignment_success_count = sum(
            1
            for record in session.utterance_alignments
            if list(record.get("linked_action_ids", []) or [])
            or list(record.get("linked_event_ids", []) or [])
        )
        alignment_with_actions_count = sum(
            1 for record in session.utterance_alignments if list(record.get("linked_action_ids", []) or [])
        )
        alignment_with_events_count = sum(
            1 for record in session.utterance_alignments if list(record.get("linked_event_ids", []) or [])
        )
        aligned_utterance_ratio = (
            aligned_utterances_count / total_utterances if total_utterances else 0.0
        )
        utterance_alignment_success_ratio = (
            utterance_alignment_success_count / total_utterances if total_utterances else 0.0
        )
        alignment_with_actions_ratio = (
            alignment_with_actions_count / total_utterances if total_utterances else 0.0
        )
        alignment_with_events_ratio = (
            alignment_with_events_count / total_utterances if total_utterances else 0.0
        )
        inconsistent_utterance_ratio = (
            reasoning_inconsistent_count / total_utterances if total_utterances else 0.0
        )
        incomplete_reasoning_ratio = (
            reasoning_incomplete_count / total_reasoning_records if total_reasoning_records else 0.0
        )
        next_expected_action_known_count = sum(
            1
            for record in session.reasoning
            if str(record.get("next_expected_action", "")).strip()
            and str(record.get("next_expected_action", "")).strip().lower() != "unknown"
        )
        utterance_alignment_error_count = max(0, total_utterances - utterance_alignment_success_count)
        false_event_count, missed_event_count, event_fragment_ratio = self._guided_event_quality(session)
        wrong_target_object_count = self._wrong_target_object_count(session)
        object_mis_detection_count = self._object_mis_detection_count(session)
        short_track_count = len(short_tracks)
        bad_case_summary = {
            "object_mis_detection": object_mis_detection_count,
            "track_drift": int(id_switch_count + short_track_count),
            "event_split_error": int(false_event_count + missed_event_count),
            "utterance_alignment_error": int(utterance_alignment_error_count),
            "wrong_target_object": int(wrong_target_object_count),
        }

        flags: list[str] = []
        if short_tracks_ratio > 0.35:
            flags.append("too_many_short_tracks")
        if occluded_frames_ratio > 0.3:
            flags.append("excessive_occlusion")
        if total_tracks > 0 and total_frames > 0 and (total_tracks / total_frames) > 0.25:
            flags.append("possible_tracking_instability")
        if suspected_id_switch_count > 0 and "possible_tracking_instability" not in flags:
            flags.append("possible_tracking_instability")
        if duration_sec > 0.0 and (total_events / duration_sec) > 1.5:
            flags.append("suspicious_event_density")
        if inconsistent_utterance_ratio > 0.2:
            flags.append("reasoning_consistency_attention")
        if incomplete_reasoning_ratio > 0.3:
            flags.append("reasoning_completeness_attention")
        if total_utterances > 0 and alignment_with_actions_ratio < 0.5:
            flags.append("behavior_alignment_attention")
        if false_event_count > 0 or missed_event_count > 0:
            flags.append("event_quality_attention")

        quality_summary = {
            "avg_objects_per_frame": round(avg_objects_per_frame, 6),
            "avg_track_duration_frames": round(avg_track_duration_frames, 6),
            "avg_track_duration": round(avg_track_duration_frames, 6),
            "short_tracks_ratio": round(short_tracks_ratio, 6),
            "occluded_frames_ratio": round(occluded_frames_ratio, 6),
            "low_confidence_event_count": low_confidence_event_count,
            "id_switch_count": id_switch_count,
            "suspected_id_switch_count": suspected_id_switch_count,
            "suppressed_event_count": suppressed_event_count,
            "short_gap_relink_count": short_gap_relink_count,
            "total_actions": total_actions,
            "action_counts": dict(sorted(action_counts.items())),
            "total_utterances": total_utterances,
            "total_utterance_alignments": total_utterance_alignments,
            "aligned_utterances_count": aligned_utterances_count,
            "aligned_utterance_ratio": round(aligned_utterance_ratio, 6),
            "utterance_alignment_success_ratio": round(utterance_alignment_success_ratio, 6),
            "utterance_alignment_error_count": utterance_alignment_error_count,
            "alignment_with_actions_count": alignment_with_actions_count,
            "alignment_with_actions_ratio": round(alignment_with_actions_ratio, 6),
            "alignment_with_events_count": alignment_with_events_count,
            "alignment_with_events_ratio": round(alignment_with_events_ratio, 6),
            "false_event_count": false_event_count,
            "missed_event_count": missed_event_count,
            "event_fragment_ratio": round(event_fragment_ratio, 6),
            "total_reasoning_records": total_reasoning_records,
            "reasoning_consistent_count": reasoning_consistent_count,
            "reasoning_inconsistent_count": reasoning_inconsistent_count,
            "reasoning_incomplete_count": reasoning_incomplete_count,
            "inconsistent_utterance_ratio": round(inconsistent_utterance_ratio, 6),
            "incomplete_reasoning_ratio": round(incomplete_reasoning_ratio, 6),
            "next_expected_action_known_count": next_expected_action_known_count,
        }

        return build_qa_report_record(
            session_id=str(session.session_record.get("session_id", session.session_dir.name)),
            duration_sec=duration_sec,
            total_frames=total_frames,
            total_tracks=total_tracks,
            total_events=total_events,
            total_actions=total_actions,
            total_utterances=total_utterances,
            event_counts=dict(sorted(event_counts.items())),
            action_counts=dict(sorted(action_counts.items())),
            quality_summary=quality_summary,
            bad_case_summary=bad_case_summary,
            flags=flags,
        )

    def _guided_event_quality(self, session: LoadedSession) -> tuple[int, int, float]:
        if str(session.session_record.get("collection_tool", "")) != "guided_pick_cup_voice_test":
            return 0, 0, 0.0

        event_counts = Counter(str(event.get("event_type", "")) for event in session.events)
        expected_event_types = ("cup_move_start", "cup_move_end", "cup_relocated")
        false_event_count = sum(max(0, event_counts.get(event_type, 0) - 1) for event_type in expected_event_types)
        missed_event_count = sum(1 for event_type in expected_event_types if event_counts.get(event_type, 0) <= 0)
        total_guided_events = sum(event_counts.get(event_type, 0) for event_type in expected_event_types)
        event_fragment_ratio = false_event_count / max(1, total_guided_events)
        return false_event_count, missed_event_count, event_fragment_ratio

    def _wrong_target_object_count(self, session: LoadedSession) -> int:
        if str(session.session_record.get("collection_tool", "")) != "guided_pick_cup_voice_test":
            return 0
        count = 0
        for record in session.utterance_alignments:
            target_candidates = list(record.get("target_object_candidates", []) or [])
            if not target_candidates:
                count += 1
                continue
            if str(target_candidates[0].get("class_name", "")).lower() != "cup":
                count += 1
        return count

    def _object_mis_detection_count(self, session: LoadedSession) -> int:
        if str(session.session_record.get("collection_tool", "")) != "guided_pick_cup_voice_test":
            return 0
        confusing_classes = {"bottle", "spoon"}
        return sum(
            1
            for track in session.tracks
            if str(track.get("class_name", "")).lower() in confusing_classes
        )

    def write_report(self, session: LoadedSession) -> Path:
        """Generate and persist `qa_report.json` under the session review directory."""

        report = self.analyze(session)
        report_path = session.review_dir / "qa_report.json"
        with report_path.open("w", encoding="utf-8") as file:
            json.dump(report, file, ensure_ascii=False, indent=2)
        return report_path
