#!/usr/bin/env python3
"""
Export and verify the canonical Laterbox Product Capability Manifest JSON.

Used as the single-source-of-truth bridge between `ai/capability_manifest.py`
and downstream consumers (e.g., `Laterbox-Android/app/src/main/assets/capability_manifest_v3.json`).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Ensure repo root is importable when invoked as scripts/export_capability_manifest.py
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ai.capability_manifest import (
    ProductCapabilityItem,
    compute_manifest_hash,
    get_default_manifest,
)


def export_manifest(out_path: Path) -> int:
    manifest = get_default_manifest()
    payload = manifest.model_dump(mode="json")
    rendered = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(rendered, encoding="utf-8")
    print(
        f"Exported capability manifest v{manifest.manifestVersion} "
        f"({manifest.manifestRevision}, hash={manifest.manifestHash}, "
        f"items={len(manifest.items)}) -> {out_path}"
    )
    return 0


def check_manifest(check_path: Path) -> int:
    if not check_path.is_file():
        print(f"ERROR: Manifest file not found: {check_path}", file=sys.stderr)
        return 1
    try:
        disk_payload = json.loads(check_path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"ERROR: Failed to parse JSON from {check_path}: {exc}", file=sys.stderr)
        return 1

    if not isinstance(disk_payload, dict):
        print(f"ERROR: Expected JSON object in {check_path}", file=sys.stderr)
        return 1

    manifest = get_default_manifest()
    expected_payload = manifest.model_dump(mode="json")
    if disk_payload != expected_payload:
        print(
            f"ERROR: Manifest mismatch in {check_path} vs ai/capability_manifest.py "
            f"(expected v{manifest.manifestVersion} {manifest.manifestRevision} "
            f"hash={manifest.manifestHash}). Re-run with --out to regenerate.",
            file=sys.stderr,
        )
        return 1

    raw_items = disk_payload.get("items")
    disk_version = disk_payload.get("manifestVersion")
    if not isinstance(raw_items, list) or not isinstance(disk_version, int):
        print(f"ERROR: Invalid manifest structure in {check_path}", file=sys.stderr)
        return 1

    try:
        parsed_items = [ProductCapabilityItem(**item) for item in raw_items]
        recomputed_hash = compute_manifest_hash(parsed_items, disk_version)
    except Exception as exc:
        print(f"ERROR: Failed to validate manifest items in {check_path}: {exc}", file=sys.stderr)
        return 1

    if recomputed_hash != disk_payload.get("manifestHash") or recomputed_hash != manifest.manifestHash:
        print(
            f"ERROR: Manifest hash verification failed for {check_path}: "
            f"recomputed={recomputed_hash}, disk={disk_payload.get('manifestHash')}, "
            f"expected={manifest.manifestHash}",
            file=sys.stderr,
        )
        return 1

    print(
        f"OK: capability manifest v{manifest.manifestVersion} "
        f"({manifest.manifestRevision}, hash={manifest.manifestHash}) matches {check_path}"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export or verify canonical Laterbox Product Capability Manifest JSON"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--out", type=Path, help="Output JSON file path to write")
    group.add_argument("--check", type=Path, help="Existing JSON file path to verify")
    args = parser.parse_args()

    if args.out is not None:
        return export_manifest(args.out)
    return check_manifest(args.check)


if __name__ == "__main__":
    sys.exit(main())
