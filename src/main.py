"""CLI entry point.

    python -m src.main --screen input/screen.mp4 --camera input/camera.mp4 --audio input/audio.wav

This is a thin "View" over src/controller.py — all real logic lives there so
the web UI (src/webui/app.py) can drive the exact same pipeline.
"""

from __future__ import annotations

import argparse
import sys

from rich.console import Console
from rich.table import Table

from src.config import load_settings
from src.controller import run_pipeline
from src.exceptions import ShortsGeneratorError
from src.logging_setup import setup_logging

console = Console()


def _progress_printer(stage: str, data: dict) -> None:
    message = data.get("message", stage)
    console.print(f"[bold cyan]→[/bold cyan] {message}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.main",
        description="Turn a screen + camera + audio OBS recording into YouTube Shorts.",
    )
    parser.add_argument("--screen", help="Path to the screen recording (e.g. input/screen.mp4). Required unless --ui.")
    parser.add_argument("--camera", help="Path to the webcam recording (e.g. input/camera.mp4). Required unless --ui.")
    parser.add_argument("--audio", default=None, help="Path to the mic recording (e.g. input/audio.wav). Optional — falls back to embedded audio if omitted.")
    parser.add_argument("--config", default="config/settings.yaml", help="Path to settings YAML (default: config/settings.yaml)")
    parser.add_argument("--output-dir", default=None, help="Override output directory (default: pipeline.output_dir in config)")
    parser.add_argument("--num-shorts", type=int, default=None, help="Override how many Shorts to generate")
    parser.add_argument("--ui", action="store_true", help="Launch the local web UI instead of running the CLI pipeline")
    parser.add_argument("--port", type=int, default=8420, help="Port for --ui (default: 8420)")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.ui:
        import uvicorn  # noqa: PLC0415

        console.print(f"[bold]Starting web UI[/bold] at [cyan]http://127.0.0.1:{args.port}[/cyan]")
        uvicorn.run("src.webui.app:app", host="127.0.0.1", port=args.port, reload=False)
        return 0

    if not args.screen or not args.camera:
        parser.error("--screen and --camera are required (unless using --ui)")

    try:
        config = load_settings(args.config)
    except FileNotFoundError as exc:
        console.print(f"[bold red]Config error:[/bold red] {exc}")
        return 1

    setup_logging(level=config.logging.get("level", "INFO"), json_output=bool(config.logging.get("json", False)))

    if args.num_shorts:
        config.pipeline.to_dict()["num_shorts"] = args.num_shorts

    console.rule("[bold]YouTube Shorts Generator[/bold]")

    try:
        result = run_pipeline(
            config=config,
            screen_path=args.screen,
            camera_path=args.camera,
            audio_path=args.audio,
            output_dir=args.output_dir,
            on_progress=_progress_printer,
        )
    except ShortsGeneratorError as exc:
        console.print(f"\n[bold red]Pipeline failed:[/bold red] {exc}")
        return 1
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted by user.[/yellow]")
        return 130
    except Exception as exc:  # last-resort catch so we always exit cleanly
        console.print(f"\n[bold red]Unexpected error:[/bold red] {exc}")
        console.print_exception()
        return 1

    console.rule("[bold green]Done[/bold green]")
    table = Table(show_header=True, header_style="bold")
    table.add_column("#")
    table.add_column("Title")
    table.add_column("Duration")
    table.add_column("Output")
    for i, (clip, path) in enumerate(zip(result.clips, result.output_paths), start=1):
        table.add_row(str(i), clip.title, f"{clip.duration:.0f}s", path)
    console.print(table)

    if result.failed_clips:
        console.print(f"\n[yellow]{len(result.failed_clips)} clip(s) failed to render:[/yellow]")
        for f in result.failed_clips:
            console.print(f"  - #{f['index']} {f['title']}: {f['error']}")

    console.print(f"\nMetadata written to [bold]{result.clips_json_path}[/bold]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
