"""Recover Vercel fallback logs or archive already-rolled-up Supabase traces.

Run from a trusted server with the dedicated telemetry project credentials.
No keys, raw payloads or HTTP response bodies are printed.
"""
from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
import re
import sys
import zlib
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from observability.transport import deliver, rpc, settings

FALLBACK = re.compile(r"telemetry_fallback ([0-9a-f-]{36}) (\d+)/(\d+) ([0-9a-f]{64}) ([A-Za-z0-9+/=]+)")
START = re.compile(r"telemetry_start ([0-9a-f-]{36})")
ACK = re.compile(r"telemetry_ack ([0-9a-f-]{36})")


def parse_logs(lines):
    groups = {}
    started = set()
    acked = set()
    for line in lines:
        for trace_id in START.findall(line):
            started.add(trace_id)
        for trace_id in ACK.findall(line):
            acked.add(trace_id)
        for trace_id, part, total, digest, chunk in FALLBACK.findall(line):
            part, total = int(part), int(total)
            if not 1 <= part <= total <= 1024:
                continue
            key = (trace_id, total, digest)
            groups.setdefault(key, {})[part] = chunk
    records = {}
    invalid = set()
    for (trace_id, total, digest), chunks in groups.items():
        if len(chunks) != total:
            invalid.add(trace_id)
            continue
        try:
            compressed = base64.b64decode("".join(chunks[i] for i in range(1, total+1)), validate=True)
            decoder = zlib.decompressobj()
            raw = decoder.decompress(compressed, 2_100_000)
            if not decoder.eof or decoder.unconsumed_tail or hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError("invalid compressed record")
            row = json.loads(raw)
            if row["trace_id"] != trace_id:
                raise ValueError("trace ID mismatch")
            records[trace_id] = row
        except (ValueError, KeyError, zlib.error):
            invalid.add(trace_id)
    return list(records.values()), started, acked, invalid - records.keys()


def recover(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        records, started, acked, invalid = parse_logs(f)
    # One at a time if large; the RPC accepts a list and retries are idempotent.
    for record in records:
        deliver([record])
    recovered = {r["trace_id"] for r in records}
    print(json.dumps({"recovered": len(records), "starts_seen": len(started),
                      "acks_seen": len(acked), "incomplete_fallbacks": len(invalid),
                      "starts_without_ack_or_recovery": len(started - acked - recovered)}))


def archive(days, limit, confirm):
    url, key = settings()
    cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
    headers = {"apikey": key}
    with httpx.Client(timeout=30, follow_redirects=False) as client:
        response = client.get(f"{url}/rest/v1/laterbox_traces", headers=headers, params={
            "select": "trace_id,started_at,received_at,payload",
            "rolled_up": "eq.true", "started_at": "lt."+cutoff, "received_at": "lt."+cutoff,
            "order": "received_at.asc,trace_id.asc", "limit": limit,
        })
        response.raise_for_status()
        records = response.json()
        if not records:
            print("No eligible records")
            return
        raw = b"\n".join(json.dumps(row, separators=(",", ":"), sort_keys=True).encode() for row in records)+b"\n"
        compressed = gzip.compress(raw, mtime=0)
        digest = hashlib.sha256(compressed).hexdigest()
        path = f"laterbox-telemetry-archive/{digest}.jsonl.gz"
        if not confirm:
            print(f"Dry run: {len(records)} records, {len(compressed)} compressed bytes; no mutation")
            return
        # Immutable, content-addressed object; a previous successful upload is reusable.
        response = client.post(f"{url}/storage/v1/object/{path}",
                               headers={**headers, "Content-Type": "application/gzip", "x-upsert": "false"},
                               content=compressed)
        if response.status_code not in (200, 201, 409):
            # Some Storage versions report existing objects as 400; verify instead of trusting the status.
            if response.status_code != 400:
                response.raise_for_status()
        downloaded = client.get(f"{url}/storage/v1/object/authenticated/{path}", headers=headers)
        downloaded.raise_for_status()
        if hashlib.sha256(downloaded.content).hexdigest() != digest:
            raise RuntimeError("archive verification failed; raw records retained")
        count = rpc("laterbox_confirm_archive", {"object_path": path, "sha256": digest,
                                                "ids": [r["trace_id"] for r in records]})
        print(f"Verified archive; {count} raw rows removed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    recovery = sub.add_parser("recover")
    recovery.add_argument("path")
    archival = sub.add_parser("archive")
    archival.add_argument("--days", type=int, default=30)
    archival.add_argument("--limit", type=int, default=50)
    archival.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    if args.command == "recover":
        recover(args.path)
    elif args.days < 7 or not 1 <= args.limit <= 100:
        parser.error("archive requires days >= 7 and 1 <= limit <= 100")
    else:
        archive(args.days, args.limit, args.confirm)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("Telemetry maintenance failed:", type(exc).__name__, file=sys.stderr)
        sys.exit(1)
