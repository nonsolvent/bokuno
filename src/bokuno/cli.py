"""bokuno PATH...: OCR volume folders and write <folder>.mokuro beside each."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from . import __version__
from .models import DEVICES
from .volume import CACHE_DIR, Bokuno


def find_volumes(path: Path, parent_dir: bool) -> list[Path]:
    if not parent_dir:
        return [path]
    return sorted(p for p in path.iterdir() if p.is_dir() and p.name not in ("_ocr", CACHE_DIR))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bokuno", description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path, help="volume folders")
    parser.add_argument("--parent-dir", action="store_true", help="each path holds volume folders")
    parser.add_argument("--force", action="store_true", help="redo volumes and pages already done")
    parser.add_argument("--html", action="store_true", help="also write <folder>.html, a viewer (for done volumes too)")
    parser.add_argument("--ignore-errors", action="store_true", help="skip pages that fail")
    parser.add_argument(
        "--workers", type=int, default=1,
        help="pages read at the same time, each in its own process with its own models (default 1)",
    )
    parser.add_argument(
        "--threads", type=int, default=None,
        help="CPU threads per worker (default: ONNX Runtime's with one worker, else the CPU split between them)",
    )
    parser.add_argument(
        "--device", choices=DEVICES, default="auto",
        help="auto: NVIDIA GPU if usable, else CPU (default); cuda: GPU or fail; cpu",
    )
    parser.add_argument("--model-dir", type=Path, default=None, help="local model folder instead of downloading")
    parser.add_argument("--version", action="version", version=f"bokuno {__version__}")
    args = parser.parse_args(argv)

    volumes = [v for p in args.paths for v in find_volumes(p, args.parent_dir)]
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    with Bokuno(args.model_dir, args.threads, device=args.device, workers=args.workers) as engine:
        return run(engine, volumes, args)


def run(engine: Bokuno, volumes: list[Path], args) -> int:
    failed = 0
    for path in volumes:
        start = time.monotonic()

        def progress(done: int, total: int) -> None:
            device = f" [{engine.ocr.device}]" if engine._ocr else ""
            print(f"\r{path.name}{device}: {done}/{total}", end="", file=sys.stderr, flush=True)

        try:
            out = engine.process_volume(
                path, force=args.force, ignore_errors=args.ignore_errors, progress=progress, html=args.html
            )
        except Exception as e:  # report and go on with the next volume
            print(f"\n{path}: {e}", file=sys.stderr)
            failed += 1
            continue
        if out is None:
            note = ", html written if missing" if args.html else ""
            print(f"{path.name}: already done ({path.name}.mokuro exists, --force to redo{note})", file=sys.stderr)
        else:
            print(f"\n{out} ({time.monotonic() - start:.1f} s)", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
