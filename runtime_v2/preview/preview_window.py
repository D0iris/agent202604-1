"""Preview window that keeps the established runtime_v2 information layout."""

from __future__ import annotations

import queue
import textwrap
from collections import deque
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from shared.schemas import PreviewFeedbackPacket, PreviewStatePacket


FONT_CANDIDATES = (
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
)

ISSUE_HINTS = {
    "persistent_low_quality": "请先稳住镜头并调整到清晰位置",
    "task_focus_missing": "请让关键对象重新进入画面",
    "hand_missing": "请让操作手保持在画面里",
    "task_drift_risk": "请继续围绕当前任务操作",
    "narration_too_sparse": "请边操作边简要说明当前步骤",
}


def build_short_hint(
    *,
    primary_issue: str | None = None,
    task_id: str | None = None,
    focus_objects: list[str] | None = None,
    missing_slots: list[str] | None = None,
    risk_flags: list[str] | None = None,
) -> str:
    """Return one short hint string for preview cards.

    The extra `missing_slots` / `risk_flags` kwargs are kept for compatibility
    with the legacy preview publisher that still imports this helper.
    """

    issue = primary_issue
    if issue is None and risk_flags:
        issue = risk_flags[0]
    if issue is None and missing_slots:
        issue = missing_slots[0]
    if issue in ISSUE_HINTS:
        return ISSUE_HINTS[issue]
    if focus_objects:
        return f"当前聚焦: {', '.join(focus_objects[:3])}"
    if task_id == "wash_dishes":
        return "请让餐具、海绵和水槽区域保持可见"
    if task_id == "sweep_floor":
        return "请让扫把、簸箕和地面区域保持可见"
    if task_id == "pick_cup":
        return "请让杯子和操作手保持可见"
    return "继续当前任务"


class RuntimePreviewWindow:
    """Render the latest preview frame and a familiar low-burden task UI."""

    def __init__(
        self,
        *,
        preview_queue: queue.Queue,
        preview_feedback_queue: queue.Queue,
        window_name: str,
        refresh_fps: int,
    ) -> None:
        self.preview_queue = preview_queue
        self.preview_feedback_queue = preview_feedback_queue
        self.window_name = window_name
        self.refresh_delay_ms = max(1, int(1000 / max(refresh_fps, 1)))
        self._latest_preview: PreviewStatePacket | None = None
        self._recent_feedback: deque[PreviewFeedbackPacket] = deque(maxlen=2)
        self._window_initialized = False

    def render_once(self) -> bool:
        self._drain_updates()
        frame = self._render_frame()
        self._ensure_window()
        cv2.imshow(self.window_name, frame)
        key = cv2.waitKey(self.refresh_delay_ms) & 0xFF
        if key in (27, ord("q"), ord("Q")):
            return False
        if cv2.getWindowProperty(self.window_name, cv2.WND_PROP_VISIBLE) < 1:
            return False
        return True

    def close(self) -> None:
        if self._window_initialized:
            cv2.destroyWindow(self.window_name)
            self._window_initialized = False

    def _drain_updates(self) -> None:
        while True:
            try:
                self._latest_preview = self.preview_queue.get_nowait()
            except queue.Empty:
                break
        while True:
            try:
                feedback = self.preview_feedback_queue.get_nowait()
            except queue.Empty:
                break
            self._recent_feedback.append(feedback)

    def _render_frame(self) -> np.ndarray:
        if self._latest_preview is None:
            canvas = np.zeros((720, 1280, 3), dtype=np.uint8)
            cv2.rectangle(canvas, (0, 0), (1280, 720), (18, 18, 18), -1)
            text_canvas = _TextCanvas(canvas)
            text_canvas.text((48, 52), "等待预览画面...", 38, (240, 240, 240))
            text_canvas.text((48, 106), "按 Q / ESC 关闭", 24, (190, 190, 190))
            return text_canvas.to_bgr()

        frame = self._latest_preview.frame_bgr.copy()
        h, w = frame.shape[:2]
        self._draw_boxes(frame, w=w, h=h)
        self._draw_audio_bar(frame, preview=self._latest_preview, y=h - 64)
        text_canvas = _TextCanvas(frame)
        self._draw_left_panel(text_canvas, preview=self._latest_preview)
        self._draw_right_panel(text_canvas, preview=self._latest_preview)
        self._draw_footer(text_canvas, preview=self._latest_preview, y=h - 110)
        return text_canvas.to_bgr()

    def _draw_boxes(self, frame: np.ndarray, *, w: int, h: int) -> None:
        _panel(frame, (20, 20), (360, 240))
        _panel(frame, (w - 360, 20), (340, 250))
        _panel(frame, (20, h - 140), (w - 40, 120))
        cv2.rectangle(frame, (20, 20), (380, 260), (65, 85, 110), 1)
        cv2.rectangle(frame, (w - 360, 20), (w - 20, 270), (65, 85, 110), 1)
        cv2.rectangle(frame, (20, h - 140), (w - 20, h - 20), (65, 85, 110), 1)

    def _draw_left_panel(self, text_canvas: "_TextCanvas", *, preview: PreviewStatePacket) -> None:
        x = 40
        text_canvas.text((x, 36), "当前步骤", 30, (242, 242, 242))
        text_canvas.text((x, 78), preview.current_phase, 28, (255, 224, 140))
        for index, line in enumerate(textwrap.wrap(preview.short_hint or "继续当前任务", width=14)[:3]):
            text_canvas.text((x, 126 + index * 32), line, 22, (228, 228, 228))
        focus_label = ", ".join(preview.focus_objects_present[:3]) or (preview.primary_focus_candidate or "-")
        text_canvas.text((x, 208), f"任务焦点: {focus_label}", 19, (195, 220, 245))
        text_canvas.text((x, 234), f"录制状态: {preview.recording_status}", 18, (170, 190, 210))

    def _draw_right_panel(self, text_canvas: "_TextCanvas", *, preview: PreviewStatePacket) -> None:
        x = int(preview.frame_bgr.shape[1]) - 340
        text_canvas.text((x, 36), "提醒", 30, (242, 242, 242))
        if not self._recent_feedback:
            fallback = preview.short_hint or "暂无提醒"
            for index, line in enumerate(textwrap.wrap(fallback, width=14)[:4]):
                text_canvas.text((x, 88 + index * 30), line, 22, (230, 230, 230))
            return

        top = 82
        for item in reversed(self._recent_feedback):
            header = f"{item.source.upper()} / {item.priority}"
            text_canvas.text((x, top), header, 16, (164, 206, 255))
            top += 24
            for line in textwrap.wrap(item.message, width=14)[:4]:
                text_canvas.text((x, top), line, 22, (236, 236, 236))
                top += 28
            top += 8

    def _draw_footer(self, text_canvas: "_TextCanvas", *, preview: PreviewStatePacket, y: int) -> None:
        utterance = preview.latest_utterance or "-"
        utterance_lines = textwrap.wrap(f"最近一句: {utterance}", width=48)[:2]
        text_canvas.text((40, y), f"语音状态: {preview.asr_status}", 22, (175, 228, 255))
        for index, line in enumerate(utterance_lines):
            text_canvas.text((40, y + 28 + index * 24), line, 20, (238, 238, 238))
        status_line = f"焦点: {preview.focus_lock_state}  质量: {preview.quality_state}"
        text_canvas.text((520, y), status_line, 20, (205, 220, 235))
        active_issue = preview.active_issue or "无"
        text_canvas.text((520, y + 30), f"当前提醒原因: {active_issue}", 19, (205, 220, 235))
        text_canvas.text((520, y + 58), "屏幕只需余光查看，不需要持续盯着看。", 18, (176, 188, 198))

    def _draw_audio_bar(self, frame: np.ndarray, *, preview: PreviewStatePacket, y: int) -> None:
        bar_x = 180
        bar_y = y
        bar_w = 260
        bar_h = 16
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (52, 52, 52), -1)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (105, 105, 105), 1)
        normalized = max(0.0, min(float(preview.audio_level), 1.0))
        fill_w = int(bar_w * normalized)
        color = (80, 200, 120) if normalized < 0.85 else (0, 100, 255)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), color, -1)

    def _ensure_window(self) -> None:
        if self._window_initialized:
            return
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window_name, 1280, 720)
        self._window_initialized = True


class _TextCanvas:
    """One-frame PIL text renderer over an OpenCV BGR image."""

    def __init__(self, frame_bgr: np.ndarray) -> None:
        self._image = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        self._draw = ImageDraw.Draw(self._image)

    def text(self, position: tuple[int, int], value: str, size: int, color_bgr: tuple[int, int, int]) -> None:
        self._draw.text(position, value, font=_load_font(size), fill=_bgr_to_rgb(color_bgr))

    def to_bgr(self) -> np.ndarray:
        return cv2.cvtColor(np.asarray(self._image), cv2.COLOR_RGB2BGR)


@lru_cache(maxsize=16)
def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(path, size=size)
        except Exception:
            continue
    return ImageFont.load_default()


def _bgr_to_rgb(color: tuple[int, int, int]) -> tuple[int, int, int]:
    blue, green, red = color
    return red, green, blue


def _panel(frame: np.ndarray, origin: tuple[int, int], size: tuple[int, int]) -> None:
    x, y = origin
    w, h = size
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), (14, 14, 18), -1)
    cv2.addWeighted(overlay, 0.58, frame, 0.42, 0.0, frame)
