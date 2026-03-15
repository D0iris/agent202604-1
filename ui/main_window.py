"""Main PySide6 preview window for latest-frame visualization."""

from __future__ import annotations

from PySide6.QtCore import QTimer, Qt, Signal
from PySide6.QtGui import QAction, QCloseEvent, QFont, QKeySequence
from PySide6.QtWidgets import (
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from runtime.preview_bridge import frame_rgb_to_qimage
from ui.preview_widget import PreviewWidget
from ui.ui_models import PreviewDisplayModel, PreviewSummaryModel


class MainWindow(QMainWindow):
    """Qt preview window that refreshes at a fixed cadence from latest payload only."""

    request_quit = Signal()
    pause_preview = Signal(bool)
    toggle_overlay = Signal(bool)

    def __init__(self, refresh_fps: int = 15) -> None:
        super().__init__()
        self.setWindowTitle("Embodied Data Preview (Qt)")
        self.resize(1380, 820)
        self._preview_paused = False
        self._overlay_enabled = True
        self._latest_model = PreviewDisplayModel()

        self.preview_widget = PreviewWidget()
        self._labels = self._build_summary_labels()
        self._build_layout()
        self._build_shortcuts()

        self._timer = QTimer(self)
        self._timer.setInterval(max(1, int(1000 / max(refresh_fps, 1))))
        self._timer.timeout.connect(self._refresh_ui)
        self._timer.start()

    def set_latest_model(self, model: PreviewDisplayModel) -> None:
        """Replace the latest model; old UI data is discarded immediately."""

        self._latest_model = model

    def closeEvent(self, event: QCloseEvent) -> None:  # type: ignore[override]
        self.request_quit.emit()
        super().closeEvent(event)

    def _build_layout(self) -> None:
        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)

        content = QHBoxLayout()
        content.setSpacing(8)
        content.addWidget(self.preview_widget, stretch=5)
        content.addWidget(self._build_status_panel(), stretch=2)
        root.addLayout(content, stretch=1)
        root.addWidget(self._build_control_bar(), stretch=0)

        self.setCentralWidget(central)

    def _build_status_panel(self) -> QWidget:
        widget = QWidget()
        layout = QGridLayout(widget)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setHorizontalSpacing(6)
        layout.setVerticalSpacing(4)
        row = 0
        for key, label in self._labels.items():
            title = QLabel(f"{key}:")
            title.setStyleSheet("color:#999;")
            title.setFont(_small_font())
            layout.addWidget(title, row, 0, alignment=Qt.AlignmentFlag.AlignTop)
            layout.addWidget(label, row, 1)
            row += 1
        return widget

    def _build_control_bar(self) -> QWidget:
        widget = QWidget()
        layout = QHBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        quit_button = QPushButton("Quit")
        quit_button.clicked.connect(self.close)
        pause_button = QPushButton("Pause Preview")
        resume_button = QPushButton("Resume Preview")
        overlay_button = QPushButton("Toggle Overlay")

        pause_button.clicked.connect(lambda: self._set_preview_paused(True))
        resume_button.clicked.connect(lambda: self._set_preview_paused(False))
        overlay_button.clicked.connect(self._toggle_overlay)

        for button in (quit_button, pause_button, resume_button, overlay_button):
            button.setFont(_small_font())
            layout.addWidget(button)
        layout.addStretch(1)
        return widget

    def _build_shortcuts(self) -> None:
        quit_action = QAction(self)
        quit_action.setShortcut(QKeySequence("Q"))
        quit_action.triggered.connect(self.close)
        self.addAction(quit_action)

        pause_action = QAction(self)
        pause_action.setShortcut(QKeySequence("Space"))
        pause_action.triggered.connect(lambda: self._set_preview_paused(not self._preview_paused))
        self.addAction(pause_action)

        overlay_action = QAction(self)
        overlay_action.setShortcut(QKeySequence("O"))
        overlay_action.triggered.connect(self._toggle_overlay)
        self.addAction(overlay_action)

    def _refresh_ui(self) -> None:
        if self._preview_paused:
            return
        model = self._latest_model
        if model.qimage is not None:
            self.preview_widget.set_qimage(model.qimage)
        self._apply_summary(model.summary)

    def _apply_summary(self, summary: PreviewSummaryModel) -> None:
        values = {
            "session": summary.session_id,
            "frame": summary.frame_id,
            "time": summary.timestamp,
            "object": summary.object_label,
            "action": summary.action_label,
            "hand": summary.hand_status,
            "utterance": summary.utterance_summary,
            "reasoning": summary.reasoning_summary,
            "latency": summary.latency_summary,
            "stage": summary.stage_summary,
            "warnings": summary.warning_summary,
        }
        for key, value in values.items():
            self._labels[key].setText(value)

    def _set_preview_paused(self, paused: bool) -> None:
        self._preview_paused = paused
        self.pause_preview.emit(paused)

    def _toggle_overlay(self) -> None:
        self._overlay_enabled = not self._overlay_enabled
        self.toggle_overlay.emit(self._overlay_enabled)

    @staticmethod
    def _build_summary_labels() -> dict[str, QLabel]:
        labels: dict[str, QLabel] = {}
        for key in (
            "session",
            "frame",
            "time",
            "object",
            "action",
            "hand",
            "utterance",
            "reasoning",
            "latency",
            "stage",
            "warnings",
        ):
            label = QLabel("-")
            label.setWordWrap(True)
            label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            label.setFont(_small_font())
            label.setStyleSheet("color:#e5e5e5;")
            labels[key] = label
        return labels


def preview_model_from_payload(payload) -> PreviewDisplayModel:
    """Build a compact display model from a preview payload."""

    summary = PreviewSummaryModel(
        session_id=payload.session_id or "-",
        frame_id=str(payload.frame_id),
        timestamp=f"{payload.timestamp_sec:.2f}s",
        object_label=payload.main_object_label or "-",
        action_label=payload.main_action_label or "-",
        hand_status=payload.hand_status_summary or "-",
        utterance_summary=payload.utterance_summary or "-",
        reasoning_summary=payload.reasoning_summary or "-",
        latency_summary=f"{payload.pipeline_latency_ms:.1f} ms | {payload.source_fps:.1f} fps",
        stage_summary=", ".join(
            f"{key}:{value:.1f}" for key, value in payload.stage_timings.items()
        ) or "-",
        warning_summary=", ".join(payload.warning_flags) if payload.warning_flags else "-",
    )
    return PreviewDisplayModel(
        qimage=frame_rgb_to_qimage(payload.frame_rgb),
        summary=summary,
    )


def _small_font() -> QFont:
    font = QFont()
    font.setPointSize(8)
    return font
