"""Command line for local backups: create, list, and restore."""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path
from zipfile import BadZipFile

from openagent.config import cli_entry, default_home
from openagent.infrastructure.persistence.backup_restore import BackupRestoreManager
from openagent.infrastructure.persistence.storage import OpenAgentStore


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="openagent-backup", description=__doc__)
    parser.add_argument("--data-dir", default=None, help="OpenAgent data directory.")
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("create", help="Write a new backup archive.")
    create.add_argument("--project", default="default")
    create.add_argument(
        "--no-media", action="store_true", help="Leave stored media out."
    )
    commands.add_parser("list", help="List the backup archives.")
    restore = commands.add_parser(
        "restore", help="Check an archive; replace data only with --confirm."
    )
    restore.add_argument("archive", help="Archive name from 'list', or a path to one.")
    restore.add_argument(
        "--confirm",
        action="store_true",
        help="Replace the current data. Stop OpenAgent and its worker first.",
    )
    return parser


@cli_entry
def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    data_dir = Path(args.data_dir).expanduser() if args.data_dir else default_home()
    try:
        # A mistyped folder must not be created and then reported as empty.
        if not data_dir.exists():
            raise FileNotFoundError(f"Data directory not found: {data_dir}")
        # Only a confirmed restore may change or migrate the database.
        manager = BackupRestoreManager(OpenAgentStore(data_dir, initialize=False))
        status = 0
        if args.command == "create":
            result = manager.create_backup(
                project=args.project, include_media=not args.no_media
            )
        elif args.command == "list":
            result = {"backups": manager.backups()}
        elif args.confirm:
            result = manager.restore(args.archive, confirm=True)
        else:
            result = manager.restore_dry_run(args.archive)
            status = 0 if result["status"] == "ready" else 1
    except (BadZipFile, ValueError, OSError, sqlite3.Error) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
