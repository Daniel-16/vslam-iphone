"""Command-line interface for vslam."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .calibration import calibrate_from_video
from .camera import CameraModel
from .config import SlamConfig
from .io.video import prepare_video, probe_video, video_to_json
from .slam.pipeline import run_video


def _print_json(data: dict) -> None:
    print(json.dumps(data, indent=2, default=str))


def cmd_probe(args: argparse.Namespace) -> int:
    info = probe_video(args.video)
    print(video_to_json(info))
    for warning in info.warnings:
        print(f"WARNING: {warning}", file=sys.stderr)
    return 0


def cmd_prepare(args: argparse.Namespace) -> int:
    dst = prepare_video(args.video, args.output, fps=args.fps)
    info = probe_video(dst)
    _print_json({"output": str(dst), "probe": info.to_dict()})
    return 0


def cmd_calibrate(args: argparse.Namespace) -> int:
    name = args.name or Path(args.video).stem
    result = calibrate_from_video(
        args.video,
        pattern=args.pattern,
        square_mm=args.square_mm,
        name=name,
        sample_fps=args.sample_fps,
        max_views=args.max_views,
        min_views=args.min_views,
        max_frames=args.max_frames,
    )
    result.camera.save(args.output)
    payload = {
        "output": str(Path(args.output).expanduser()),
        "name": name,
        "width": result.camera.width,
        "height": result.camera.height,
        "rms_reprojection_error_px": result.rms_px,
        "num_views": result.num_views,
        "rejected_views": result.rejected_views,
        "camera_matrix": result.camera.K.tolist(),
        "distortion_coefficients": result.camera.dist.tolist(),
        "warnings": result.warnings,
    }
    _print_json(payload)
    for warning in result.warnings:
        print(f"WARNING: {warning}", file=sys.stderr)
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    cfg = SlamConfig()
    if args.width is not None:
        if args.width < 64:
            print("ERROR: --width must be >= 64", file=sys.stderr)
            return 2
        cfg.process_width = int(args.width)
    if args.max_frames is not None:
        cfg.max_frames = int(args.max_frames)
    if args.seed is not None:
        cfg.seed = int(args.seed)
    if args.no_video:
        cfg.write_annotated_video = False
    if args.config:
        try:
            data = json.loads(Path(args.config).read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"ERROR: cannot read config {args.config}: {exc}", file=sys.stderr)
            return 2
        cfg = SlamConfig.from_dict({**cfg.to_dict(), **data})
        if args.width is not None:
            cfg.process_width = int(args.width)
        if args.max_frames is not None:
            cfg.max_frames = int(args.max_frames)
        if args.seed is not None:
            cfg.seed = int(args.seed)
        if args.no_video:
            cfg.write_annotated_video = False
    calibration = None
    if args.calibration:
        try:
            calibration = CameraModel.load(args.calibration)
        except Exception as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
    try:
        summary = run_video(
            args.video,
            args.out,
            calibration=calibration,
            approx_fov_deg=args.approx_fov_deg,
            config=cfg,
            calibration_source=args.calibration,
            verbose=args.verbose,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    _print_json(
        {
            "success": summary["success"],
            "out": str(Path(args.out).expanduser()),
            "video": summary["video"],
            "video_info": summary["video_info"],
            "engine": summary["engine"],
            "trajectory_rows": summary["trajectory_rows"],
            "processing_seconds": summary["processing_seconds"],
            "warnings": summary["warnings"],
        }
    )
    for warning in summary.get("warnings", []):
        print(f"WARNING: {warning}", file=sys.stderr)
    if not summary["success"]:
        print(
            "ERROR: tracking did not initialize or produce any tracked frames. "
            "Check the clip has slow motion and enough texture/parallax, and verify calibration.",
            file=sys.stderr,
        )
        return 3
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vslam", description="Sparse monocular visual SLAM")
    parser.add_argument("--version", action="version", version=f"vslam {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_probe = sub.add_parser("probe", help="inspect video codec/resolution/rotation/fps warnings")
    p_probe.add_argument("video", help="video file (e.g. LocalSend transfer in ~/Downloads)")
    p_probe.set_defaults(func=cmd_probe)

    p_prepare = sub.add_parser(
        "prepare", help="normalize video to 8-bit H.264 CFR with bundled ffmpeg"
    )
    p_prepare.add_argument("video")
    p_prepare.add_argument("-o", "--output", required=True)
    p_prepare.add_argument("--fps", type=float, default=30.0)
    p_prepare.set_defaults(func=cmd_prepare)

    p_cal = sub.add_parser("calibrate", help="calibrate from a checkerboard video")
    p_cal.add_argument("--video", required=True)
    p_cal.add_argument("--pattern", default="9x6", help="inner corners COLSxROWS (default 9x6)")
    p_cal.add_argument("--square-mm", type=float, default=25.0)
    p_cal.add_argument("-o", "--output", required=True, help="output profile JSON")
    p_cal.add_argument("--name", default=None)
    p_cal.add_argument("--sample-fps", type=float, default=3.0)
    p_cal.add_argument("--max-views", type=int, default=60)
    p_cal.add_argument("--min-views", type=int, default=12)
    p_cal.add_argument("--max-frames", type=int, default=None)
    p_cal.set_defaults(func=cmd_calibrate)

    p_run = sub.add_parser("run", help="run offline SLAM on a video")
    p_run.add_argument("--video", required=True)
    group = p_run.add_mutually_exclusive_group(required=True)
    group.add_argument("--calibration", help="calibration profile JSON from `vslam calibrate`")
    group.add_argument(
        "--approx-fov-deg", type=float, help="explicit approximate horizontal FOV (warning)"
    )
    p_run.add_argument("--out", required=True, help="output directory")
    p_run.add_argument("--width", type=int, default=None, help="processing width (default 640)")
    p_run.add_argument("--max-frames", type=int, default=None)
    p_run.add_argument("--seed", type=int, default=None)
    p_run.add_argument("--no-video", action="store_true", help="skip annotated tracking.mp4")
    p_run.add_argument("--config", default=None, help="optional JSON overrides for SlamConfig")
    p_run.add_argument("--verbose", action="store_true")
    p_run.set_defaults(func=cmd_run)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
