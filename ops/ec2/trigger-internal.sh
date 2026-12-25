#!/usr/bin/env bash
set -euo pipefail

JOB="${1:?Usage: trigger-internal.sh <status-tick|ei-cron>}"
case "$JOB" in
  status-tick)
    URL="http://127.0.0.1:8000/config/v1/admin/status/internal-tick"
    ENV_VAR="LATERBOX_STATUS_TICK_SECRET"
    HEADER_NAME="X-Laterbox-Status-Secret"
    HEADER_PREFIX=""
    TIMEOUT="35"
    MAX_BYTES="400"
    ;;
  ei-cron)
    URL="http://127.0.0.1:8000/ei/v3/internal/cron"
    ENV_VAR="CRON_SECRET"
    HEADER_NAME="Authorization"
    HEADER_PREFIX="Bearer "
    TIMEOUT="120"
    MAX_BYTES="600"
    ;;
  *)
    echo "Unknown job: $JOB" >&2
    exit 1
    ;;
esac

exec /usr/bin/docker compose -f /opt/laterbox/docker-compose.yml exec -T api-prod \
  python3 - "$URL" "$ENV_VAR" "$HEADER_NAME" "$HEADER_PREFIX" "$TIMEOUT" "$MAX_BYTES" <<'PY'
import os
import sys
import urllib.error
import urllib.request

url, env_var, header_name, header_prefix, timeout_s, max_bytes_s = sys.argv[1:7]
secret = os.environ.get(env_var, "").strip()
if not secret:
    print(f"ERROR: {env_var} is not configured in api-prod", file=sys.stderr)
    sys.exit(1)

req = urllib.request.Request(
    url,
    method="POST",
    headers={
        header_name: f"{header_prefix}{secret}",
        "Accept": "application/json",
    },
)
try:
    with urllib.request.urlopen(req, timeout=int(timeout_s)) as resp:
        body = resp.read(int(max_bytes_s)).decode("utf-8", "replace")
        print(f"HTTP {resp.status} {body}")
        if resp.status < 200 or resp.status >= 300:
            sys.exit(1)
except urllib.error.HTTPError as exc:
    body = exc.read(int(max_bytes_s)).decode("utf-8", "replace")
    print(f"HTTP {exc.code} {body}", file=sys.stderr)
    sys.exit(1)
PY
