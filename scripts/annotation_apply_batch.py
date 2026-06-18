from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def main() -> int:
    parser = argparse.ArgumentParser(description="Apply annotation batch to session.json")
    parser.add_argument("--session-dir", type=Path, required=True)
    parser.add_argument("--batch-file", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true", default=False)
    parser.add_argument("--only-unannotated", action="store_true", default=True)
    args = parser.parse_args()

    root = args.session_dir
    session_path = root / "session.json"

    # Backup
    import time
    backup_path = root / f"session.json.bak_apply_v3.0_{time.strftime('%Y%m%d_%H%M%S')}"

    session = json.loads(session_path.read_text(encoding="utf-8"))
    batch = json.loads(args.batch_file.read_text(encoding="utf-8"))

    new_overrides = batch.get("frame_intent_overrides", {})
    existing = session.get("frame_intent_overrides", {})
    if not isinstance(existing, dict):
        existing = {}

    applied = 0
    skipped = 0
    merged = dict(existing)  # Start with existing

    for step_str, value in new_overrides.items():
        if args.only_unannotated and step_str in existing:
            skipped += 1
            continue
        merged[step_str] = value
        applied += 1

    if not args.dry_run:
        # Write backup first
        backup_path.write_text(session_path.read_text(encoding="utf-8"), encoding="utf-8")

        session["frame_intent_overrides"] = merged
        session_path.write_text(json.dumps(session, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({
        "applied": applied,
        "skipped": skipped,
        "total_overrides": len(merged),
        "backup": str(backup_path) if not args.dry_run else "DRY_RUN",
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
