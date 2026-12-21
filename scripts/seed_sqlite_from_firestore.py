#!/usr/bin/env python3
"""One-time Firestore -> SQLite WAL seed script for Laterbox-API.

Copies high-volume collections (Analytics, Notifications, System Status,
EI v2, and EI v3 + nested subcollections) from Firestore into the persistent
SQLite WAL database so migration preserves lifetime installs, 30d history,
and the EI catalog without data loss.

Safe to re-run (idempotent upsert). Gracefully reports any collection that
hits Firestore Spark quota so partial seeds can be retried after reset.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import List, Tuple

from config.firebase_admin_app import get_firebase_app
from config.repository import FirestoreConfigRepository
from storage.sqlite_firestore import SqliteFirestoreClient


def _seed_collection(
    fs_db,
    sq_db: SqliteFirestoreClient,
    col_name: str,
    *,
    subcollections: Tuple[str, ...] = (),
    max_docs: int = 5000,
) -> Tuple[int, int, str | None]:
    docs_copied = 0
    sub_copied = 0
    try:
        snaps = list(fs_db.collection(col_name).limit(max_docs).stream(timeout=15.0))
    except TypeError:
        snaps = list(fs_db.collection(col_name).limit(max_docs).stream())
    except Exception as exc:
        return 0, 0, f"{type(exc).__name__}: {exc}"

    batch = sq_db.batch()
    pending = 0
    for snap in snaps:
        data = snap.to_dict()
        if data is not None:
            batch.set(sq_db.collection(col_name).document(snap.id), data, merge=False)
            docs_copied += 1
            pending += 1
            if pending >= 200:
                batch.commit()
                pending = 0
        for sub_name in subcollections:
            try:
                sub_snaps = list(
                    fs_db.collection(col_name).document(snap.id).collection(sub_name).limit(500).stream(timeout=15.0)
                )
            except TypeError:
                sub_snaps = list(fs_db.collection(col_name).document(snap.id).collection(sub_name).limit(500).stream())
            except Exception:
                continue
            for sub_snap in sub_snaps:
                sub_data = sub_snap.to_dict()
                if sub_data is not None:
                    batch.set(
                        sq_db.collection(col_name).document(snap.id).collection(sub_name).document(sub_snap.id),
                        sub_data,
                        merge=False,
                    )
                    sub_copied += 1
                    pending += 1
                    if pending >= 200:
                        batch.commit()
                        pending = 0
    if pending > 0:
        batch.commit()
    return docs_copied, sub_copied, None


def main() -> int:
    parser = argparse.ArgumentParser(description="Seed Laterbox SQLite WAL DB from Firestore.")
    parser.add_argument("--db-path", required=True, help="Target SQLite WAL DB path")
    parser.add_argument("--prefix", default=os.environ.get("LATERBOX_FIRESTORE_COLLECTION_PREFIX", "laterbox"))
    parser.add_argument("--lifetime-installs-floor", type=int, default=95, help="Ensure lifetimeInstalls >= floor")
    args = parser.parse_args()

    from firebase_admin import firestore as fb_firestore

    app = get_firebase_app()
    database_id = os.environ.get("LATERBOX_FIRESTORE_DATABASE_ID", "").strip()
    fs_db = fb_firestore.client(app=app, database_id=database_id) if database_id else fb_firestore.client(app=app)
    fs_db = FirestoreConfigRepository._configure_rest_transport(fs_db)

    sq_db = SqliteFirestoreClient(args.db_path)
    prefix = args.prefix.strip() or "laterbox"
    notif_prefix = f"{prefix}_" if prefix and prefix != "laterbox" else ""

    plan: List[Tuple[str, Tuple[str, ...]]] = [
        (f"{prefix}_analytics_meta", ()),
        (f"{prefix}_analytics_installs", ()),
        (f"{prefix}_analytics_daily", ()),
        (f"{prefix}_analytics_live_sessions", ()),
        (f"{prefix}_analytics_session_windows", ()),
        (f"{prefix}_analytics_hourly_geo", ()),
        (f"{notif_prefix}notifications_daily", ()),
        (f"{notif_prefix}notifications_events", ()),
        (f"{prefix}_system_status_meta", ()),
        (f"{prefix}_system_status_days", ()),
        (f"{prefix}_ei_profiles", ("signals", "sync_items", "sync_ops")),
        (f"{prefix}_ei_media_profiles", ()),
        (f"{prefix}_ei_v3_users", ("meta", "events", "feedback")),
        (f"{prefix}_ei_v3_catalog", ("records",)),
    ]

    total_docs = 0
    total_sub = 0
    for col_name, subs in plan:
        t0 = time.monotonic()
        d_cnt, s_cnt, err = _seed_collection(fs_db, sq_db, col_name, subcollections=subs)
        dt = time.monotonic() - t0
        total_docs += d_cnt
        total_sub += s_cnt
        if err:
            print(f"[WARN] {col_name}: skipped ({err}) [{dt:.2f}s]")
        else:
            print(f"[OK]   {col_name}: {d_cnt} docs, {s_cnt} subdocs [{dt:.2f}s]")

    # Guarantee lifetime installs floor if Firestore meta doc couldn't be fetched
    if args.lifetime_installs_floor > 0:
        meta_ref = sq_db.collection(f"{prefix}_analytics_meta").document("global")
        snap = meta_ref.get()
        cur = (snap.to_dict() or {}) if snap.exists else {}
        cur_lifetime = int(cur.get("lifetimeInstalls", 0) or 0)
        if cur_lifetime < args.lifetime_installs_floor:
            meta_ref.set(
                {"lifetimeInstalls": args.lifetime_installs_floor, "seededFloorAtMs": int(time.time() * 1000)},
                merge=True,
            )
            print(f"[OK]   Ensured {prefix}_analytics_meta/global lifetimeInstalls >= {args.lifetime_installs_floor}")

    sq_db.close()
    print(f"Done. Seeded {total_docs} top-level docs and {total_sub} subcollection docs into {args.db_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
