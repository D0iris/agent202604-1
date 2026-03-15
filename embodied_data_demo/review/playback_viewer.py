"""Local OpenCV playback viewer for reviewing saved sessions."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2

from embodied_data_demo.review.issue_manager import IssueManager
from embodied_data_demo.review.overlays import draw_review_overlay
from embodied_data_demo.review.session_loader import LoadedSession, SessionLoader


WINDOW_NAME = "具身数据回放验收"


@dataclass
class PlaybackState:
    """Current viewer state for frame navigation and filters."""

    paused: bool = True
    frame_index: int = 0
    event_cursor: int = 0
    event_filter: str | None = None
    utterance_cursor: int = 0
    reasoning_focus: str | None = None
    bad_case_cursor: int = 0


class PlaybackViewer:
    """Play back a completed session with frame, event, and track navigation."""

    def __init__(self, session: LoadedSession, issue_manager: IssueManager) -> None:
        self.session = session
        self.issue_manager = issue_manager
        self.state = PlaybackState()
        self.qa_report = self._load_qa_report()
        self.bad_case_frame_ids = self._build_bad_case_frame_ids()
        self.capture = cv2.VideoCapture(str(self.session.video_path))
        if not self.capture.isOpened():
            raise RuntimeError(f"Failed to open review video: {self.session.video_path}")

    def run(self) -> None:
        """Run the local OpenCV playback loop until the user exits."""

        try:
            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
            while True:
                frame_id = self.session.ordered_frame_ids[self.state.frame_index]
                frame_record = SessionLoader.get_frame_record(self.session, frame_id)
                active_events = SessionLoader.get_active_events(
                    self.session,
                    frame_id,
                    self.state.event_filter,
                )
                active_actions = SessionLoader.get_active_actions(self.session, frame_id)
                active_utterances = SessionLoader.get_active_utterances(self.session, frame_id)
                active_reasoning = SessionLoader.get_active_reasoning(self.session, frame_id)
                hand_keypoints_records = SessionLoader.get_hand_keypoints(self.session, frame_id)
                hand_contact_records = SessionLoader.get_hand_contacts(self.session, frame_id)
                frame = self._read_video_frame(self.state.frame_index)
                overlay = draw_review_overlay(
                    frame=frame,
                    frame_record=frame_record,
                    active_events=active_events,
                    active_actions=active_actions,
                    active_utterances=active_utterances,
                    active_reasoning=active_reasoning,
                    hand_keypoints_record=hand_keypoints_records[0] if hand_keypoints_records else None,
                    hand_contact_record=hand_contact_records[0] if hand_contact_records else None,
                    playback_state={
                        "paused": self.state.paused,
                        "event_filter": self.state.event_filter,
                        "issues_count": len(self.issue_manager.load_issues()),
                        "reasoning_focus": self.state.reasoning_focus,
                        "session_record": self.session.session_record,
                        "action_types": [str(item.get("action_type", "")) for item in self.session.actions],
                        "qa_report": self.qa_report,
                    },
                )
                cv2.imshow(WINDOW_NAME, overlay)

                key = cv2.waitKey(0 if self.state.paused else 33) & 0xFF
                if self._handle_key(key, frame_record):
                    break
                if not self.state.paused:
                    self.state.frame_index = min(
                        self.state.frame_index + 1,
                        len(self.session.ordered_frame_ids) - 1,
                    )
        finally:
            self.capture.release()
            cv2.destroyAllWindows()

    def _handle_key(self, key: int, frame_record: dict) -> bool:
        if key in (ord("q"), 27):
            return True
        if key == ord(" "):
            self.state.paused = not self.state.paused
            return False
        if key == ord("a"):
            self.state.paused = True
            self.state.frame_index = max(0, self.state.frame_index - 1)
            return False
        if key == ord("d"):
            self.state.paused = True
            self.state.frame_index = min(len(self.session.ordered_frame_ids) - 1, self.state.frame_index + 1)
            return False
        if key == ord("j"):
            self.state.paused = True
            self._jump_to_adjacent_event(previous=True)
            return False
        if key == ord("k"):
            self.state.paused = True
            self._jump_to_adjacent_event(previous=False)
            return False
        if key == ord("g"):
            self.state.paused = True
            self._prompt_frame_jump()
            return False
        if key == ord("u"):
            self.state.paused = True
            self._jump_to_adjacent_utterance(previous=True)
            return False
        if key == ord("o"):
            self.state.paused = True
            self._jump_to_adjacent_utterance(previous=False)
            return False
        if key == ord("t"):
            self.state.paused = True
            self._prompt_track_jump()
            return False
        if key == ord("e"):
            self.state.paused = True
            self._prompt_event_filter()
            return False
        if key == ord("i"):
            self.state.paused = True
            self._prompt_issue(frame_record)
            return False
        if key == ord("r"):
            self.state.paused = True
            self._jump_to_adjacent_reasoning_issue(previous=False)
            return False
        if key == ord("f"):
            self.state.paused = True
            self._jump_to_adjacent_reasoning_issue(previous=True)
            return False
        if key == ord("b"):
            self.state.paused = True
            self._jump_to_adjacent_bad_case()
            return False
        return False

    def _jump_to_adjacent_event(self, previous: bool) -> None:
        events = self._filtered_events()
        if not events:
            return

        current_frame_id = self.session.ordered_frame_ids[self.state.frame_index]
        if previous:
            candidates = [index for index, event in enumerate(events) if int(event["start_frame"]) < current_frame_id]
            target_index = candidates[-1] if candidates else 0
        else:
            candidates = [index for index, event in enumerate(events) if int(event["start_frame"]) > current_frame_id]
            target_index = candidates[0] if candidates else len(events) - 1

        self.state.event_cursor = target_index
        target_event = events[target_index]
        self._jump_to_frame_id(int(target_event["start_frame"]))

    def _prompt_frame_jump(self) -> None:
        response = input("Jump to frame_id: ").strip()
        if not response:
            return
        try:
            self._jump_to_frame_id(int(response))
        except ValueError:
            print("Invalid frame_id input.")

    def _jump_to_adjacent_utterance(self, previous: bool) -> None:
        utterances = self.session.ordered_utterance_ids
        if not utterances:
            return

        current_timestamp_ms = self.session.ordered_frame_timestamps_ms[self.state.frame_index]
        ordered_records = [
            self.session.utterances_by_id[utterance_id]
            for utterance_id in utterances
            if utterance_id in self.session.utterances_by_id
        ]
        if previous:
            candidates = [
                index
                for index, utterance in enumerate(ordered_records)
                if float(utterance.get("start_time_ms", 0.0)) < current_timestamp_ms
            ]
            target_index = candidates[-1] if candidates else 0
        else:
            candidates = [
                index
                for index, utterance in enumerate(ordered_records)
                if float(utterance.get("start_time_ms", 0.0)) > current_timestamp_ms
            ]
            target_index = candidates[0] if candidates else len(ordered_records) - 1

        self.state.utterance_cursor = target_index
        target = ordered_records[target_index]
        self._jump_to_timestamp_ms(float(target.get("start_time_ms", 0.0)))

    def _jump_to_adjacent_reasoning_issue(self, previous: bool) -> None:
        issue_records = [
            record
            for record in self.session.reasoning
            if str(record.get("consistency", "uncertain")) == "inconsistent"
            or list(record.get("missing_fields", []) or [])
        ]
        if not issue_records:
            self.state.reasoning_focus = None
            return

        issue_records.sort(key=self._reasoning_start_time_ms)
        current_timestamp_ms = self.session.ordered_frame_timestamps_ms[self.state.frame_index]
        if previous:
            candidates = [
                index
                for index, record in enumerate(issue_records)
                if self._reasoning_start_time_ms(record) < current_timestamp_ms
            ]
            target_index = candidates[-1] if candidates else 0
        else:
            candidates = [
                index
                for index, record in enumerate(issue_records)
                if self._reasoning_start_time_ms(record) > current_timestamp_ms
            ]
            target_index = candidates[0] if candidates else len(issue_records) - 1

        target = issue_records[target_index]
        self.state.reasoning_focus = str(target.get("consistency", "uncertain"))
        if list(target.get("missing_fields", []) or []):
            suffix = ",".join(list(target.get("missing_fields", []))[:2])
            self.state.reasoning_focus = f"{self.state.reasoning_focus} | {suffix}"
        self._jump_to_timestamp_ms(self._reasoning_start_time_ms(target))

    def _prompt_track_jump(self) -> None:
        response = input("Jump to track_id: ").strip()
        if not response:
            return
        try:
            track_id = int(response)
        except ValueError:
            print("Invalid track_id input.")
            return
        if track_id not in self.session.track_id_to_frame_ids:
            print(f"Track {track_id} not found in session.")
            return
        self._jump_to_frame_id(self.session.track_id_to_frame_ids[track_id][0])

    def _prompt_event_filter(self) -> None:
        response = input("Filter event_type (empty to clear): ").strip()
        self.state.event_filter = response or None
        self.state.event_cursor = 0

    def _prompt_issue(self, frame_record: dict) -> None:
        issue_type = input("Issue type: ").strip() or "review_note"
        target = input("Issue target: ").strip() or "session"
        note = input("Issue note: ").strip()
        self.issue_manager.add_issue(
            frame_id=int(frame_record["frame_id"]),
            time_ms=float(frame_record["timestamp_ms"]),
            issue_type=issue_type,
            target=target,
            note=note,
        )

    def _jump_to_frame_id(self, frame_id: int) -> None:
        self.state.frame_index = SessionLoader.nearest_frame_index(self.session, frame_id)

    def _jump_to_timestamp_ms(self, timestamp_ms: float) -> None:
        self.state.frame_index = SessionLoader.nearest_frame_index_for_timestamp(
            self.session,
            timestamp_ms,
        )

    def _read_video_frame(self, frame_index: int):
        self.capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = self.capture.read()
        if not ok or frame is None:
            raise RuntimeError(f"Failed to read video frame index {frame_index} from {self.session.video_path}")
        return frame

    def _filtered_events(self) -> list[dict]:
        if self.state.event_filter is None:
            return self.session.events
        return SessionLoader.get_events_by_type(self.session, self.state.event_filter)

    def _reasoning_start_time_ms(self, reasoning_record: dict) -> float:
        utterance_id = str(reasoning_record.get("utterance_id", ""))
        alignment = self.session.utterance_alignments_by_utterance_id.get(utterance_id, {})
        utterance = self.session.utterances_by_id.get(utterance_id, {})
        return float(alignment.get("start_time_ms", utterance.get("start_time_ms", 0.0)))

    def _load_qa_report(self) -> dict:
        qa_report_path = Path(self.session.review_dir) / "qa_report.json"
        if not qa_report_path.exists():
            return {}
        try:
            return json.loads(qa_report_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}

    def _build_bad_case_frame_ids(self) -> list[int]:
        bad_case_frame_ids: set[int] = set()

        for record in self.session.utterance_alignments:
            linked_actions = list(record.get("linked_action_ids", []) or [])
            linked_events = list(record.get("linked_event_ids", []) or [])
            target_candidates = list(record.get("target_object_candidates", []) or [])
            if linked_actions or linked_events:
                if target_candidates and str(target_candidates[0].get("class_name", "")).lower() == "cup":
                    continue
            frame_index = SessionLoader.nearest_frame_index_for_timestamp(
                self.session,
                float(record.get("start_time_ms", 0.0)),
            )
            bad_case_frame_ids.add(self.session.ordered_frame_ids[frame_index])

        for track in self.session.tracks:
            class_name = str(track.get("class_name", "")).lower()
            if int(track.get("num_frames", 0)) < 5 or class_name in {"bottle", "spoon"}:
                bad_case_frame_ids.add(int(track.get("start_frame", 0)))

        event_counts = dict(self.qa_report.get("event_counts", {}) or {})
        if any(int(event_counts.get(event_type, 0)) != 1 for event_type in ("cup_move_start", "cup_move_end", "cup_relocated")):
            for event in self.session.events:
                bad_case_frame_ids.add(int(event.get("start_frame", 0)))

        return sorted(frame_id for frame_id in bad_case_frame_ids if frame_id in self.session.frames_by_id)

    def _jump_to_adjacent_bad_case(self) -> None:
        if not self.bad_case_frame_ids:
            return
        current_frame_id = self.session.ordered_frame_ids[self.state.frame_index]
        candidates = [frame_id for frame_id in self.bad_case_frame_ids if frame_id > current_frame_id]
        target_frame_id = candidates[0] if candidates else self.bad_case_frame_ids[0]
        self._jump_to_frame_id(target_frame_id)
