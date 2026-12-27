"""Command-line interface for robotarm."""

from __future__ import annotations

import argparse
import json
import math

from ._output import output_path, save_image, save_json
from .presets import PRESET_KEYS, get_preset, list_presets, simulate, telemetry, trajectory_json
from .renderer import render_demo_gif, render_frame, render_proof_sheet
from .studio import run_studio


def _sim_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--preset", default="figure-eight", choices=PRESET_KEYS, help="Scenario preset")
    p.add_argument("--payload", type=float, default=None, help="Payload mass override (kg)")
    p.add_argument("--damping", type=float, default=None, help="DLS damping lambda override")
    p.add_argument("--speed", type=float, default=1.0, help="Motion speed multiplier")
    p.add_argument("--frames", type=int, default=60, help="Trajectory samples")


def _kw(args: argparse.Namespace) -> dict:
    return {"payload": args.payload, "damping": args.damping, "speed": args.speed, "frames": args.frames}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="robotarm",
        description="6-DOF robotic arm IK, minimum-jerk trajectory and joint torque simulator.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="List the six scenario presets")

    p_ren = sub.add_parser("render", help="Render one frame of a scenario to PNG")
    _sim_args(p_ren)
    p_ren.add_argument("--frame", type=float, default=0.6, help="Normalised frame position 0..1")
    p_ren.add_argument("--width", type=int, default=960)
    p_ren.add_argument("--height", type=int, default=600)
    p_ren.add_argument("-o", "--output", required=True, help="Output PNG path")

    p_traj = sub.add_parser("trajectory", help="Export joint trajectory + telemetry as JSON")
    _sim_args(p_traj)
    p_traj.add_argument("-o", "--output", required=True, help="Output JSON path")

    p_sheet = sub.add_parser("sheet", help="Render the 3x2 proof sheet of all presets")
    p_sheet.add_argument("-o", "--output", default="docs/proof-sheet.png")

    p_demo = sub.add_parser("demo", help="Render the animated demo GIF (480x270, 10 fps)")
    p_demo.add_argument("-o", "--output", default="docs/demo.gif")

    for writer in (p_ren, p_traj, p_sheet, p_demo):
        writer.add_argument("--force", action="store_true", help="Replace an existing regular file")

    p_studio = sub.add_parser("studio", help="Launch the dark-mode local web studio")
    p_studio.add_argument("--host", default="127.0.0.1")
    p_studio.add_argument("--port", type=int, default=8765)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return _run(args)
    except (OSError, ValueError, OverflowError) as exc:
        parser.error(str(exc))


def _run(args: argparse.Namespace) -> int:
    if args.command == "list":
        for p in list_presets():
            print(f"{p.key:18s} | {p.kind:10s} | {p.title} — {p.tagline}")
        return 0
    if args.command == "render":
        out = output_path(args.output, ".png", overwrite=args.force)
        if not math.isfinite(args.frame):
            raise ValueError("Frame position must be finite")
        get_preset(args.preset)
        scn = simulate(args.preset, **_kw(args))
        k = int(round(min(max(args.frame, 0.0), 1.0) * (scn.frames - 1)))
        img = render_frame(scn, k, args.width, args.height)
        save_image(img, out, overwrite=args.force)
        print(f"Rendered PNG: {out} ({args.width}x{args.height}) {json.dumps(telemetry(scn))}")
        return 0
    if args.command == "trajectory":
        out = output_path(args.output, ".json", overwrite=args.force)
        scn = simulate(args.preset, **_kw(args))
        text = json.dumps(trajectory_json(scn), indent=1, allow_nan=False)
        save_json(text, out, overwrite=args.force)
        print(f"Exported trajectory JSON: {out}")
        return 0
    if args.command == "sheet":
        print(f"Rendered proof sheet: {render_proof_sheet(args.output, overwrite=args.force)}")
        return 0
    if args.command == "demo":
        out = render_demo_gif(args.output, overwrite=args.force)
        print(f"Rendered demo GIF: {out} ({out.stat().st_size:,} bytes)")
        return 0
    if args.command == "studio":
        run_studio(host=args.host, port=args.port)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
