"""Aspect-ratio preserving Qt preview widget."""

from __future__ import annotations

from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QColor, QPainter, QPixmap
from PySide6.QtWidgets import QSizePolicy, QWidget


class PreviewWidget(QWidget):
    """Display the latest preview frame without distorting aspect ratio."""

    def __init__(self) -> None:
        super().__init__()
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(320, 180)
        self._pixmap: QPixmap | None = None
        self._placeholder_text = "Waiting for frames…"

    def set_qimage(self, image: object | None) -> None:
        """Store a new QImage and redraw the scaled pixmap."""

        if image is None:
            return
        self._pixmap = QPixmap.fromImage(image)
        self.update()

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        self.update()

    def paintEvent(self, event) -> None:  # type: ignore[override]
        del event
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#111111"))
        painter.setPen(QColor("#333333"))
        painter.drawRect(self.rect().adjusted(0, 0, -1, -1))

        if self._pixmap is None or self._pixmap.isNull():
            painter.setPen(QColor("#dddddd"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self._placeholder_text)
            return

        target_rect = _fit_rect(self.rect(), self._pixmap.width(), self._pixmap.height())
        painter.drawPixmap(target_rect, self._pixmap)


def _fit_rect(bounds: QRect, image_width: int, image_height: int) -> QRect:
    """Compute a centered target rect that preserves aspect ratio."""

    if image_width <= 0 or image_height <= 0:
        return bounds

    available_width = max(1, bounds.width())
    available_height = max(1, bounds.height())
    scale = min(available_width / image_width, available_height / image_height)
    draw_width = max(1, int(image_width * scale))
    draw_height = max(1, int(image_height * scale))
    x = bounds.x() + (available_width - draw_width) // 2
    y = bounds.y() + (available_height - draw_height) // 2
    return QRect(x, y, draw_width, draw_height)
