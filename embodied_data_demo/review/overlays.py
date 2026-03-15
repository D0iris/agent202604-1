"""Overlay helpers for review-mode playback rendering."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


FONT_CANDIDATES = (
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/STHeiti Light.ttc",
    "/Library/Fonts/Arial Unicode.ttf",
)


def draw_review_overlay(
    frame: np.ndarray,
    frame_record: dict,
    active_events: list[dict],
    active_actions: list[dict],
    active_utterances: list[dict],
    active_reasoning: list[dict],
    hand_keypoints_record: dict | None,
    hand_contact_record: dict | None,
    playback_state: dict,
) -> np.ndarray:
    """Draw bbox, state, track labels, and active event summary for review."""

    canvas = frame.copy()
    _draw_objects(canvas, frame_record.get("objects", []))
    _draw_hand_overlay(canvas, hand_keypoints_record, hand_contact_record)
    _draw_header(canvas, frame_record, active_events, active_actions, playback_state)
    _draw_language_panel(canvas, active_actions, active_utterances, active_reasoning, playback_state)
    return canvas


def _draw_objects(canvas: np.ndarray, objects: list[dict]) -> None:
    for obj in objects:
        x1, y1, x2, y2 = [int(round(value)) for value in obj.get("bbox_xyxy", [0, 0, 0, 0])]
        track_id = int(obj.get("track_id", -1))
        class_name = _localize_class_name(str(obj.get("class_name", "object")))
        object_state = obj.get("object_state", {})
        motion_state = _localize_motion_state(object_state.get("motion_state", "unknown"))
        visibility_state = _localize_visibility_state(
            object_state.get("visibility_state", "unknown")
        )
        pose_state = _localize_pose_state(object_state.get("pose_state", "unknown"))
        semantic_state = _localize_semantic_state(
            object_state.get("semantic_state", "unknown")
        )
        color = _color_for_track(track_id)

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

        title = f"{class_name} 轨迹{track_id}" if track_id >= 0 else f"{class_name} 未确认"
        detail = f"{motion_state} | {visibility_state}"
        extra = []
        if pose_state != "未知":
            extra.append(pose_state)
        if semantic_state != "未知":
            extra.append(semantic_state)
        if extra:
            detail += f" | {'/'.join(extra)}"

        _draw_label_block(
            canvas=canvas,
            x=x1,
            y=max(0, y1 - 52),
            lines=[title, detail],
            bg_color=color,
        )


def _draw_header(
    canvas: np.ndarray,
    frame_record: dict,
    active_events: list[dict],
    active_actions: list[dict],
    playback_state: dict,
) -> None:
    frame_id = int(frame_record.get("frame_id", -1))
    timestamp_ms = float(frame_record.get("timestamp_ms", 0.0))
    paused = bool(playback_state.get("paused", True))
    event_filter = playback_state.get("event_filter")
    issues_count = int(playback_state.get("issues_count", 0))
    session_record = dict(playback_state.get("session_record", {}) or {})
    action_types = [str(item) for item in playback_state.get("action_types", []) if str(item)]
    qa_report = dict(playback_state.get("qa_report", {}) or {})
    bad_case_summary = dict(qa_report.get("bad_case_summary", {}) or {})

    lines = [
        f"{'暂停' if paused else '播放中'} | 帧 {frame_id}",
        f"时间：{timestamp_ms:.1f} ms",
        f"事件数：{len(active_events)}",
        f"动作数：{len(active_actions)}",
        f"问题标记：{issues_count}",
    ]
    if event_filter:
        lines.append(f"事件筛选：{_localize_event_type(event_filter)}")
    if session_record.get("guided_task_name"):
        lines.append(f"任务：{session_record['guided_task_name']}")
        if action_types:
            lines.append(f"动作时间线：{' > '.join(_localize_action_type(item) for item in action_types[:4])}")
    hot_bad_cases = [
        f"{_localize_bad_case_type(key)}={value}"
        for key, value in bad_case_summary.items()
        if int(value) > 0
    ]
    if hot_bad_cases:
        lines.append("坏样本：" + "，".join(hot_bad_cases[:3]))

    event_lines = [_event_summary(event) for event in active_events[:4]]
    if len(active_events) > 4:
        event_lines.append(f"另有 {len(active_events) - 4} 条事件")

    panel_lines = lines + (["当前事件："] + event_lines if event_lines else [])
    if panel_lines:
        _draw_info_panel(
            canvas=canvas,
            lines=panel_lines,
            top_left=(12, 12),
        )


def _draw_language_panel(
    canvas: np.ndarray,
    active_actions: list[dict],
    active_utterances: list[dict],
    active_reasoning: list[dict],
    playback_state: dict,
) -> None:
    session_record = dict(playback_state.get("session_record", {}) or {})
    current_utterance = active_utterances[0] if active_utterances else None
    current_reasoning = active_reasoning[0] if active_reasoning else None
    lines = ["语言与推理："]
    if session_record.get("guided_task_name"):
        lines.append(
            "任务步骤："
            + ("步骤1已完成，步骤2进行中" if active_actions else "步骤1目标 / 步骤2动作 / 步骤3结果")
        )
    if active_actions:
        lines.append(
            "当前动作："
            + "，".join(_localize_action_type(str(action.get("action_type", "unknown"))) for action in active_actions[:3])
        )
    else:
        action_types = [str(item) for item in playback_state.get("action_types", []) if str(item)]
        if action_types:
            lines.append(
                "动作时间线："
                + " > ".join(_localize_action_type(item) for item in action_types[:4])
            )

    if current_utterance is None:
        lines.append("当前话语：-")
    else:
        utterance_text = str(
            current_utterance.get("asr_text") or current_utterance.get("raw_text") or ""
        ).strip()
        lines.extend(_wrap_prefixed_text("当前话语：", utterance_text or "-", 28, 2))
        if len(active_utterances) > 1:
            lines.append(f"另有 {len(active_utterances) - 1} 条话语")

    if current_reasoning is None:
        lines.append("一致性：-")
        lines.append("缺失字段：-")
        lines.append("标准化描述：-")
    else:
        consistency = _localize_consistency(current_reasoning.get("consistency", "uncertain"))
        missing_fields = [
            _localize_missing_field(item)
            for item in list(current_reasoning.get("missing_fields", []) or [])
        ]
        normalized_text = str(current_reasoning.get("normalized_text", "")).strip()
        lines.append(f"一致性：{consistency}")
        lines.append(f"缺失字段：{'，'.join(missing_fields[:3]) if missing_fields else '-'}")
        lines.extend(_wrap_prefixed_text("标准化描述：", normalized_text or "-", 28, 3))
        if len(active_reasoning) > 1:
            lines.append(f"另有 {len(active_reasoning) - 1} 条推理")

    reasoning_focus = str(playback_state.get("reasoning_focus", "")).strip()
    if reasoning_focus:
        lines.append(f"当前定位：{_localize_reasoning_focus(reasoning_focus)}")
    if bad_case_summary := dict(playback_state.get("qa_report", {}) or {}).get("bad_case_summary", {}):
        hot_cases = [
            _localize_bad_case_type(key)
            for key, value in bad_case_summary.items()
            if int(value) > 0
        ]
        if hot_cases:
            lines.append("坏样本跳转：按 b")
            lines.append("高频类型：" + "，".join(hot_cases[:3]))

    _draw_info_panel(
        canvas=canvas,
        lines=lines,
        top_left=(12, max(180, canvas.shape[0] - 205)),
    )


def _draw_hand_overlay(
    canvas: np.ndarray,
    hand_keypoints_record: dict | None,
    hand_contact_record: dict | None,
) -> None:
    if not hand_keypoints_record:
        return

    hand_edges = (
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (5, 9), (9, 10), (10, 11), (11, 12),
        (9, 13), (13, 14), (14, 15), (15, 16),
        (13, 17), (17, 18), (18, 19), (19, 20),
        (0, 17),
    )
    contacts_by_hand: dict[str, list[dict]] = {}
    for contact in list((hand_contact_record or {}).get("contacts", []) or []):
        contacts_by_hand.setdefault(str(contact.get("hand_id", "unknown")), []).append(contact)

    for hand in list(hand_keypoints_record.get("hands", []) or []):
        hand_id = str(hand.get("hand_id", "unknown"))
        points = list(hand.get("keypoints_xy", []) or [])
        if not points:
            continue
        color = (80, 220, 80) if hand_id == "left" else (80, 160, 255)
        for start_index, end_index in hand_edges:
            if start_index >= len(points) or end_index >= len(points):
                continue
            start = points[start_index]
            end = points[end_index]
            cv2.line(
                canvas,
                (int(round(start[0])), int(round(start[1]))),
                (int(round(end[0])), int(round(end[1]))),
                color,
                2,
                cv2.LINE_AA,
            )
        for point in points:
            cv2.circle(
                canvas,
                (int(round(point[0])), int(round(point[1]))),
                3,
                color,
                -1,
                cv2.LINE_AA,
            )
        x1, y1, x2, y2 = [int(round(value)) for value in hand.get("bbox_xyxy", [0, 0, 0, 0])]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 1)
        label = f"{'左手' if hand_id == 'left' else '右手' if hand_id == 'right' else '手'}"
        contacts = contacts_by_hand.get(hand_id, [])
        if contacts:
            strongest = max(
                contacts,
                key=lambda item: (
                    int(item.get("contact_duration", 0)),
                    float(item.get("distance_score", 0.0)),
                ),
            )
            label += f" {_localize_contact_state(str(strongest.get('contact_state', 'far')))}"
        _draw_text_inline(
            canvas=canvas,
            text=label,
            top_left=(x1, max(0, y1 - 24)),
            bg_color=color,
            text_color=(255, 255, 255),
            font_size=18,
        )


def _event_summary(event: dict) -> str:
    event_type = _localize_event_type(str(event.get("event_type", "event")))
    participants = event.get("participants", [])
    if not participants:
        return event_type
    labels = [
        f"{_localize_class_name(str(item.get('class_name', 'obj')))}#{item.get('track_id', '?')}"
        for item in participants[:2]
    ]
    return f"{event_type}：{' <-> '.join(labels)}"


def _draw_info_panel(
    canvas: np.ndarray,
    lines: list[str],
    top_left: tuple[int, int],
) -> None:
    if not lines:
        return
    _draw_text_box(
        canvas=canvas,
        lines=lines,
        top_left=top_left,
        bg_color=(18, 18, 18),
        text_color=(255, 255, 255),
        border_color=(200, 200, 200),
        font_size=22,
        padding=10,
        line_gap=8,
    )


def _draw_label_block(
    canvas: np.ndarray,
    x: int,
    y: int,
    lines: list[str],
    bg_color: tuple[int, int, int],
) -> None:
    _draw_text_box(
        canvas=canvas,
        lines=lines,
        top_left=(x, y),
        bg_color=bg_color,
        text_color=(255, 255, 255),
        border_color=(0, 0, 0),
        font_size=18,
        padding=6,
        line_gap=6,
    )


def _draw_text_inline(
    canvas: np.ndarray,
    text: str,
    top_left: tuple[int, int],
    bg_color: tuple[int, int, int],
    text_color: tuple[int, int, int],
    font_size: int = 20,
) -> None:
    _draw_text_box(
        canvas=canvas,
        lines=[text],
        top_left=top_left,
        bg_color=bg_color,
        text_color=text_color,
        border_color=(0, 0, 0),
        font_size=font_size,
        padding=4,
        line_gap=4,
    )


def _draw_text_box(
    canvas: np.ndarray,
    *,
    lines: list[str],
    top_left: tuple[int, int],
    bg_color: tuple[int, int, int],
    text_color: tuple[int, int, int],
    border_color: tuple[int, int, int] = (0, 0, 0),
    font_size: int = 22,
    padding: int = 10,
    line_gap: int = 8,
) -> None:
    font = _load_chinese_font(font_size)
    widths = []
    heights = []
    for line in lines:
        bbox = font.getbbox(line or " ")
        widths.append(max(1, bbox[2] - bbox[0]))
        heights.append(max(1, bbox[3] - bbox[1]))

    width = max(widths) + padding * 2
    height = sum(heights) + line_gap * max(0, len(lines) - 1) + padding * 2
    x1, y1 = top_left
    x2 = min(canvas.shape[1] - 1, x1 + width)
    y2 = min(canvas.shape[0] - 1, y1 + height)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), bg_color, -1)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), border_color, 1)

    image = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)
    cursor_y = y1 + padding
    for line, text_height in zip(lines, heights):
        draw.text((x1 + padding, cursor_y), line, font=font, fill=_rgb(text_color))
        cursor_y += text_height + line_gap
    canvas[:] = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


def _wrap_prefixed_text(prefix: str, text: str, max_chars: int, max_lines: int) -> list[str]:
    clean = " ".join(text.split())
    if not clean:
        return [prefix]

    chunks: list[str] = []
    remaining = clean
    first_capacity = max(1, max_chars - len(prefix))
    capacities = [first_capacity] + [max_chars] * max(0, max_lines - 1)
    for index, capacity in enumerate(capacities):
        if not remaining:
            break
        if len(remaining) <= capacity:
            chunk = remaining
            remaining = ""
        else:
            chunk = remaining[:capacity]
            remaining = remaining[capacity:]
        chunks.append((prefix if index == 0 else " " * len(prefix)) + chunk)

    if remaining and chunks:
        chunks[-1] = chunks[-1][:-1] + "…"
    return chunks


def _load_chinese_font(font_size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for font_path in FONT_CANDIDATES:
        if Path(font_path).exists():
            return ImageFont.truetype(font_path, font_size)
    return ImageFont.load_default()


def _rgb(color_bgr: tuple[int, int, int]) -> tuple[int, int, int]:
    return (int(color_bgr[2]), int(color_bgr[1]), int(color_bgr[0]))


def _localize_class_name(class_name: str) -> str:
    mapping = {
        "cup": "杯子",
        "bottle": "瓶子",
        "person": "人",
        "book": "书",
        "cell phone": "手机",
        "mouse": "鼠标",
        "keyboard": "键盘",
        "laptop": "笔记本",
        "chair": "椅子",
        "table": "桌子",
        "spoon": "勺子",
    }
    return mapping.get(class_name.lower(), class_name)


def _localize_motion_state(value: object) -> str:
    return {
        "moving": "移动",
        "static": "静止",
        "unknown": "未知",
    }.get(str(value), str(value))


def _localize_visibility_state(value: object) -> str:
    return {
        "visible": "可见",
        "occluded": "遮挡",
        "truncated": "截断",
        "unknown": "未知",
    }.get(str(value), str(value))


def _localize_pose_state(value: object) -> str:
    return {
        "upright": "竖直",
        "tilted": "倾斜",
        "upside_down": "倒置",
        "flat": "平放",
        "unknown": "未知",
    }.get(str(value), str(value))


def _localize_semantic_state(value: object) -> str:
    return {
        "open": "打开",
        "closed": "关闭",
        "unknown": "未知",
    }.get(str(value), str(value))


def _localize_event_type(value: str) -> str:
    mapping = {
        "enter": "进入",
        "exit": "离开",
        "move": "移动",
        "stop": "停止",
        "approach": "接近",
        "contact": "接触",
        "separate": "分离",
        "pick": "拿起",
        "place": "放下",
        "cup_move_start": "杯子开始移动",
        "cup_move_end": "杯子结束移动",
        "cup_relocated": "杯子已换位",
    }
    return mapping.get(value, value)


def _localize_action_type(value: str) -> str:
    mapping = {
        "reach": "伸手接近",
        "grasp": "抓取",
        "lift": "抬起",
        "carry": "携带",
        "place": "放下",
        "release": "松开",
        "pick_up": "拿起",
        "move": "移动",
    }
    return mapping.get(value, value)


def _localize_consistency(value: object) -> str:
    return {
        "consistent": "一致",
        "inconsistent": "不一致",
        "uncertain": "不确定",
    }.get(str(value), str(value))


def _localize_missing_field(value: str) -> str:
    mapping = {
        "goal": "目标",
        "reason": "原因",
        "success_criterion": "成功标准",
        "next_expected_action": "下一动作",
    }
    return mapping.get(value, value)


def _localize_bad_case_type(value: str) -> str:
    mapping = {
        "object_mis_detection": "目标误检",
        "track_drift": "轨迹漂移",
        "event_split_error": "事件切分错误",
        "utterance_alignment_error": "话语对齐错误",
        "wrong_target_object": "目标对象错误",
    }
    return mapping.get(value, value)


def _localize_contact_state(value: str) -> str:
    mapping = {
        "far": "远离",
        "near": "接近",
        "probable_contact": "疑似接触",
        "sustained_contact": "持续接触",
    }
    return mapping.get(value, value)


def _localize_reasoning_focus(value: str) -> str:
    parts = [part.strip() for part in value.split("|")]
    if not parts:
        return value
    localized = [_localize_consistency(parts[0])]
    localized.extend(_localize_missing_field(part) for part in parts[1:] if part)
    return " | ".join(localized)


def _color_for_track(track_id: int) -> tuple[int, int, int]:
    base = (53 * (track_id + 11)) % 255 if track_id >= 0 else 97
    return (
        int((base * 5) % 255),
        int((base * 9) % 255),
        int((base * 13) % 255),
    )
