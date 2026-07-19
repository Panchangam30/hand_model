"""Send model output to an Arduino/CNC plotter over serial.

Examples:
  # 1) Stream model-generated text as G-code to Arduino.
  python arduino_plotter_bridge.py model \
    --port /dev/tty.usbmodem1101 \
    --ckpt out/model.pt \
    --text hello

  # 2) Forward raw commands from stdin (one line per command).
  echo -e "G21\nG90\nG0 X0 Y0\nM2" | python arduino_plotter_bridge.py stdin --port /dev/tty.usbmodem1101
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Iterable, Iterator

import serial


def _send_line(ser: serial.Serial, line: str, wait_for_ok: bool, timeout_s: float) -> None:
    payload = line.strip()
    if not payload:
        return
    ser.write((payload + "\n").encode("utf-8"))
    ser.flush()
    print(f"> {payload}")
    if not wait_for_ok:
        return

    deadline = time.time() + timeout_s
    while time.time() < deadline:
        raw = ser.readline()
        if not raw:
            continue
        msg = raw.decode("utf-8", errors="replace").strip()
        if msg:
            print(f"< {msg}")
        if msg.lower().startswith("ok") or msg.lower() == "ready":
            return
    raise TimeoutError(f"No OK/READY from device within {timeout_s:.1f}s after: {payload!r}")


def _open_serial(port: str, baud: int, startup_wait_s: float) -> serial.Serial:
    ser = serial.Serial(port=port, baudrate=baud, timeout=0.2)
    # Give Arduino/GRBL time to reset and print banner.
    time.sleep(startup_wait_s)
    ser.reset_input_buffer()
    return ser


def _to_gcode(
    points: Iterable[dict],
    *,
    scale_x: float,
    scale_y: float,
    offset_x: float,
    offset_y: float,
    feed_draw: float,
    feed_travel: float,
    pen_up: str,
    pen_down: str,
    include_prologue: bool = True,
    include_epilogue: bool = True,
) -> Iterator[str]:
    """Convert generated point dicts to simple G-code lines."""
    first_point = True
    pen_is_down = False

    if include_prologue:
        yield "G21"  # mm units
        yield "G90"  # absolute coordinates

    for step in points:
        if step.get("eos", False):
            break

        x = float(step["x"]) * scale_x + offset_x
        y = float(step["y"]) * scale_y + offset_y
        new_stroke = bool(step.get("new_stroke", 0.0) > 0.5)

        if first_point or new_stroke:
            if pen_is_down:
                yield pen_up
                pen_is_down = False
            yield f"G0 X{x:.3f} Y{y:.3f} F{feed_travel:.0f}"
            yield pen_down
            pen_is_down = True
            first_point = False
            continue

        yield f"G1 X{x:.3f} Y{y:.3f} F{feed_draw:.0f}"

    if pen_is_down:
        yield pen_up
    if include_epilogue:
        yield "M2"


def _plot_text_to_serial(
    *,
    ser: serial.Serial,
    text: str,
    model,
    stats: dict,
    args: argparse.Namespace,
    include_setup_and_finish: bool,
) -> None:
    from transformer_model.generate import stream_sample

    if include_setup_and_finish:
        _send_line(ser, "G21", wait_for_ok=args.wait_for_ok, timeout_s=args.ok_timeout_s)
        _send_line(ser, "G90", wait_for_ok=args.wait_for_ok, timeout_s=args.ok_timeout_s)

    cursor_x_mm = float(args.offset_x)
    for ch in text:
        if ch == " ":
            cursor_x_mm += args.word_spacing_mm
            continue

        try:
            char_points = list(
                stream_sample(
                    model=model,
                    stats=stats,
                    char=ch,
                    max_len=args.max_len,
                    temperature=args.temperature,
                    device=args.device,
                )
            )
        except ValueError as exc:
            print(f"! skipping char {ch!r}: {exc}")
            cursor_x_mm += args.fallback_char_width_mm + args.letter_spacing_mm
            continue

        draw_points = [p for p in char_points if not p.get("eos", False)]
        if draw_points:
            min_x = min(float(p["x"]) for p in draw_points)
            max_x = max(float(p["x"]) for p in draw_points)
            char_width_mm = max((max_x - min_x) * args.scale_x, 0.0)
        else:
            min_x = 0.0
            char_width_mm = 0.0

        char_offset_x_mm = cursor_x_mm - (min_x * args.scale_x)
        char_gcode = _to_gcode(
            char_points,
            scale_x=args.scale_x,
            scale_y=args.scale_y,
            offset_x=char_offset_x_mm,
            offset_y=args.offset_y,
            feed_draw=args.feed_draw,
            feed_travel=args.feed_travel,
            pen_up=args.pen_up,
            pen_down=args.pen_down,
            include_prologue=False,
            include_epilogue=False,
        )
        for line in char_gcode:
            _send_line(ser, line, wait_for_ok=args.wait_for_ok, timeout_s=args.ok_timeout_s)
            if args.inter_command_delay_s > 0:
                time.sleep(args.inter_command_delay_s)

        cursor_x_mm += max(char_width_mm, args.fallback_char_width_mm) + args.letter_spacing_mm

    if include_setup_and_finish:
        _send_line(ser, "M2", wait_for_ok=args.wait_for_ok, timeout_s=args.ok_timeout_s)


def run_model_mode(args: argparse.Namespace) -> None:
    import torch

    from transformer_model.generate import load_model

    device = torch.device(args.device)
    model, stats = load_model(args.ckpt, device=device)

    text = args.text if args.text is not None else args.char
    if not text:
        raise ValueError("Provide --text (preferred) or --char.")

    ser = _open_serial(args.port, args.baud, args.startup_wait_s)
    try:
        _plot_text_to_serial(
            ser=ser,
            text=text,
            model=model,
            stats=stats,
            args=args,
            include_setup_and_finish=True,
        )
    finally:
        ser.close()


def run_stdin_mode(args: argparse.Namespace) -> None:
    ser = _open_serial(args.port, args.baud, args.startup_wait_s)
    try:
        for raw in sys.stdin:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            _send_line(ser, line, wait_for_ok=args.wait_for_ok, timeout_s=args.ok_timeout_s)
            if args.inter_command_delay_s > 0:
                time.sleep(args.inter_command_delay_s)
    finally:
        ser.close()


def run_interactive_mode(args: argparse.Namespace) -> None:
    import torch

    from transformer_model.generate import load_model

    device = torch.device(args.device)
    model, stats = load_model(args.ckpt, device=device)
    ser = _open_serial(args.port, args.baud, args.startup_wait_s)
    try:
        _send_line(ser, "G21", wait_for_ok=args.wait_for_ok, timeout_s=args.ok_timeout_s)
        _send_line(ser, "G90", wait_for_ok=args.wait_for_ok, timeout_s=args.ok_timeout_s)
        print("Interactive mode ready. Type text and press Enter to plot.")
        print("Commands: /quit to exit, /clear to reset to origin.")
        while True:
            raw = input("text> ")
            text = raw.strip()
            if not text:
                continue
            if text.lower() in {"/quit", "/exit"}:
                break
            if text.lower() == "/clear":
                _send_line(ser, "G21", wait_for_ok=args.wait_for_ok, timeout_s=args.ok_timeout_s)
                _send_line(ser, "G90", wait_for_ok=args.wait_for_ok, timeout_s=args.ok_timeout_s)
                _send_line(ser, args.pen_up, wait_for_ok=args.wait_for_ok, timeout_s=args.ok_timeout_s)
                _send_line(ser, "G0 X0 Y0", wait_for_ok=args.wait_for_ok, timeout_s=args.ok_timeout_s)
                continue

            _plot_text_to_serial(
                ser=ser,
                text=text,
                model=model,
                stats=stats,
                args=args,
                include_setup_and_finish=False,
            )
    finally:
        ser.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Bridge model output or raw commands to Arduino/CNC over serial."
    )
    sub = parser.add_subparsers(dest="mode", required=True)

    def add_common_flags(p: argparse.ArgumentParser) -> None:
        p.add_argument("--port", required=True, help="Serial port (e.g. /dev/tty.usbmodem1101)")
        p.add_argument("--baud", type=int, default=115200, help="Serial baud rate")
        p.add_argument(
            "--startup-wait-s",
            type=float,
            default=2.0,
            help="Wait after opening serial (Arduino reset window)",
        )
        p.add_argument(
            "--wait-for-ok",
            action="store_true",
            help="Wait for 'ok'/'ready' from firmware after each command",
        )
        p.add_argument(
            "--ok-timeout-s",
            type=float,
            default=3.0,
            help="Timeout while waiting for ok/ready",
        )
        p.add_argument(
            "--inter-command-delay-s",
            type=float,
            default=0.0,
            help="Optional sleep between commands",
        )

    p_model = sub.add_parser("model", help="Generate with transformer model and send as G-code")
    add_common_flags(p_model)
    p_model.add_argument("--ckpt", type=Path, required=True, help="Path to trained model checkpoint")
    p_model.add_argument("--text", help="Text to generate (preferred), e.g. hello")
    p_model.add_argument("--char", help="Single character to generate (legacy)")
    p_model.add_argument("--max-len", type=int, default=300, help="Maximum generated timesteps")
    p_model.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature")
    p_model.add_argument("--device", default="cpu", help="Torch device, e.g. cpu or mps")
    p_model.add_argument("--scale-x", type=float, default=1.0, help="Scale model x into mm")
    p_model.add_argument("--scale-y", type=float, default=1.0, help="Scale model y into mm")
    p_model.add_argument("--offset-x", type=float, default=0.0, help="Offset x in mm")
    p_model.add_argument("--offset-y", type=float, default=0.0, help="Offset y in mm")
    p_model.add_argument("--letter-spacing-mm", type=float, default=3.0, help="Extra spacing between letters")
    p_model.add_argument("--word-spacing-mm", type=float, default=8.0, help="Spacing for spaces in --text")
    p_model.add_argument(
        "--fallback-char-width-mm",
        type=float,
        default=8.0,
        help="Width used when a generated char has near-zero span",
    )
    p_model.add_argument("--feed-draw", type=float, default=1200.0, help="Drawing feed rate")
    p_model.add_argument("--feed-travel", type=float, default=2400.0, help="Travel feed rate")
    p_model.add_argument(
        "--pen-up",
        default="M5",
        help="Command used to lift pen/tool between strokes",
    )
    p_model.add_argument(
        "--pen-down",
        default="M3 S1000",
        help="Command used to lower/engage pen/tool on a stroke",
    )

    p_stdin = sub.add_parser("stdin", help="Forward stdin lines directly to serial")
    add_common_flags(p_stdin)

    p_interactive = sub.add_parser(
        "interactive",
        help="Keep connection open; type text lines and plot each on Enter",
    )
    add_common_flags(p_interactive)
    p_interactive.add_argument("--ckpt", type=Path, required=True, help="Path to trained model checkpoint")
    p_interactive.add_argument("--max-len", type=int, default=300, help="Maximum generated timesteps")
    p_interactive.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature")
    p_interactive.add_argument("--device", default="cpu", help="Torch device, e.g. cpu or mps")
    p_interactive.add_argument("--scale-x", type=float, default=1.0, help="Scale model x into mm")
    p_interactive.add_argument("--scale-y", type=float, default=1.0, help="Scale model y into mm")
    p_interactive.add_argument("--offset-x", type=float, default=0.0, help="Offset x in mm")
    p_interactive.add_argument("--offset-y", type=float, default=0.0, help="Offset y in mm")
    p_interactive.add_argument("--letter-spacing-mm", type=float, default=3.0, help="Extra spacing between letters")
    p_interactive.add_argument("--word-spacing-mm", type=float, default=8.0, help="Spacing for spaces in typed text")
    p_interactive.add_argument(
        "--fallback-char-width-mm",
        type=float,
        default=8.0,
        help="Width used when a generated char has near-zero span",
    )
    p_interactive.add_argument("--feed-draw", type=float, default=1200.0, help="Drawing feed rate")
    p_interactive.add_argument("--feed-travel", type=float, default=2400.0, help="Travel feed rate")
    p_interactive.add_argument("--pen-up", default="M5", help="Command used to lift pen/tool between strokes")
    p_interactive.add_argument(
        "--pen-down",
        default="M3 S1000",
        help="Command used to lower/engage pen/tool on a stroke",
    )

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    try:
        if args.mode == "model":
            run_model_mode(args)
        elif args.mode == "stdin":
            run_stdin_mode(args)
        elif args.mode == "interactive":
            run_interactive_mode(args)
        else:
            parser.error(f"Unknown mode: {args.mode}")
    except KeyboardInterrupt:
        print("\nInterrupted.")


if __name__ == "__main__":
    main()
