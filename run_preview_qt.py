# LEGACY FROZEN, NO NEW FEATURES.
"""Launch the PySide6 preview window without changing the legacy CLI entrypoint."""

from __future__ import annotations

import argparse
from pathlib import Path

from embodied_data_demo.app import _config_path, load_config
from ui.preview_app import run_preview_app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the PySide6 preview UI.")
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Camera index like 0, or a local mp4 path.",
    )
    parser.add_argument(
        "--ui-fps",
        type=int,
        default=15,
        choices=(10, 15, 20),
        help="Fixed Qt preview refresh fps.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=_config_path(),
        help="Runtime config yaml path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    raise SystemExit(run_preview_app(config=config, source=args.source, refresh_fps=args.ui_fps))


if __name__ == "__main__":
    main()
