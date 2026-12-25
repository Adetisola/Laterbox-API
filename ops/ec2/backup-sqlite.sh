#!/usr/bin/env bash
set -euo pipefail
export STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
BACKUP_DIR="/opt/laterbox/backups"
mkdir -p "$BACKUP_DIR"
python3 - <<'PY'
import glob, gzip, os, shutil, sqlite3
stamp = os.environ["STAMP"]
paths = []
for pattern in ("/opt/laterbox/data/prod/*.db", "/opt/laterbox/data/staging/*.db"):
    paths.extend(sorted(glob.glob(pattern)))
if not paths:
    raise SystemExit("No SQLite databases found to back up.")
for db_path in paths:
    base = os.path.basename(db_path)
    tmp_out = f"/opt/laterbox/backups/{base}.{stamp}.bak"
    gz_out = f"{tmp_out}.gz"
    src = sqlite3.connect(db_path, timeout=15.0)
    dst = sqlite3.connect(tmp_out)
    try:
        src.backup(dst)
    finally:
        dst.close()
        src.close()
    with open(tmp_out, "rb") as f_in, gzip.open(gz_out, "wb", compresslevel=6) as f_out:
        shutil.copyfileobj(f_in, f_out)
    os.remove(tmp_out)
PY
find "$BACKUP_DIR" -maxdepth 1 -type f -name "*.gz" -mtime +7 -delete
