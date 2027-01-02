"""Command-line entry for the optional local DS process."""

from __future__ import annotations

import argparse
from pathlib import Path

from steward.ds.http import serve


def add_ds_parser(sub) -> None:
    """Register ``steward ds``.

    :param sub: argparse subparsers of the Steward CLI.
    """
    parser = sub.add_parser("ds", help="run the optional local Steward DS service; off unless started")
    parser.add_argument("--host", default="127.0.0.1", help="bind address; first phase stays on loopback")
    parser.add_argument("--port", type=int, default=7430, help="DS HTTP port")
    parser.add_argument("--data-dir", default="var/ds", help="directory for DS object bytes")
    parser.set_defaults(fn=cmd_ds)


def cmd_ds(args) -> int:
    """Start DS until interrupted.

    :param args: parsed CLI arguments.
    :returns: process status.
    """
    serve(Path(args.data_dir), host=args.host, port=args.port)
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run ``python -m steward.ds``.

    :param argv: optional argument list.
    :returns: process status.
    """
    parser = argparse.ArgumentParser(prog="steward ds")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7430)
    parser.add_argument("--data-dir", default="var/ds")
    args = parser.parse_args(argv)
    return cmd_ds(args)
