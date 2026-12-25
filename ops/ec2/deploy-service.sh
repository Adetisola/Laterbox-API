#!/usr/bin/env bash
set -euo pipefail

SERVICE="${1:?Usage: deploy-service.sh <api-prod|api-staging|control-centre|website> <tarball>}"
TARBALL="${2:?Usage: deploy-service.sh <service> <tarball>}"
BASE="/opt/laterbox"
IMAGE_NAME="laterbox-${SERVICE}"

case "$SERVICE" in
  api-prod|api-staging|control-centre|website) ;;
  *) echo "Unknown service: $SERVICE" >&2; exit 1 ;;
esac

if [ ! -f "$TARBALL" ]; then
  echo "Tarball not found: $TARBALL" >&2
  exit 1
fi

exec 9>/tmp/laterbox-deploy.lock
flock 9

cd "$BASE"
SRC_DIR="$BASE/src/$SERVICE"
NEXT_DIR="${SRC_DIR}.next"
PREV_DIR="${SRC_DIR}.prev"
HAS_ROLLBACK_IMAGE=0

echo "[deploy] Deploying $SERVICE into $BASE..."

if docker image inspect "${IMAGE_NAME}:latest" >/dev/null 2>&1; then
  docker tag "${IMAGE_NAME}:latest" "${IMAGE_NAME}:rollback"
  HAS_ROLLBACK_IMAGE=1
fi

rm -rf "$NEXT_DIR" "$PREV_DIR"
mkdir -p "$NEXT_DIR"
tar -xzf "$TARBALL" -C "$NEXT_DIR"
rm -f "$TARBALL"

if [ "$SERVICE" = "control-centre" ]; then
  cp "$BASE/env/cc-build.env" "$NEXT_DIR/.env.production"
elif [ "$SERVICE" = "website" ]; then
  cp "$BASE/env/web-build.env" "$NEXT_DIR/.env.production"
fi

if [ -d "$SRC_DIR" ]; then
  mv "$SRC_DIR" "$PREV_DIR"
fi
mv "$NEXT_DIR" "$SRC_DIR"

rollback() {
  local restart_container="${1:-1}"
  echo "[deploy] Rolling back $SERVICE..." >&2
  rm -rf "$SRC_DIR"
  if [ -d "$PREV_DIR" ]; then
    mv "$PREV_DIR" "$SRC_DIR"
  fi
  if [ "$HAS_ROLLBACK_IMAGE" -eq 1 ] && docker image inspect "${IMAGE_NAME}:rollback" >/dev/null 2>&1; then
    docker tag "${IMAGE_NAME}:rollback" "${IMAGE_NAME}:latest"
    if [ "$restart_container" -eq 1 ]; then
      docker compose up -d --no-deps --no-build "$SERVICE" || true
    fi
  fi
}

if ! docker compose build "$SERVICE"; then
  rollback 0
  echo "[deploy] Build failed for $SERVICE; previous source restored." >&2
  exit 1
fi

if ! docker compose up -d --no-deps "$SERVICE"; then
  rollback 1
  echo "[deploy] Container startup failed for $SERVICE; rolled back." >&2
  exit 1
fi

HEALTH_OK=0
for attempt in $(seq 1 12); do
  case "$SERVICE" in
    api-prod|api-staging)
      if docker compose exec -T "$SERVICE" python3 -c "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=5).read().decode())"; then
        HEALTH_OK=1
        break
      fi
      ;;
    control-centre|website)
      if docker compose exec -T "$SERVICE" node -e "fetch('http://127.0.0.1:3000/').then(r=>{console.log('HTTP', r.status); if(r.status>=500) process.exit(1);}).catch(()=>process.exit(1))"; then
        HEALTH_OK=1
        break
      fi
      ;;
  esac
  sleep 3
done

if [ "$HEALTH_OK" -ne 1 ]; then
  echo "[deploy] Healthcheck failed for $SERVICE after 12 attempts; recent logs:" >&2
  docker compose logs --tail=50 "$SERVICE" >&2 || true
  rollback 1
  exit 1
fi

rm -rf "$PREV_DIR"
docker image prune -f >/dev/null || true
docker builder prune -f --keep-storage 1.5GB >/dev/null || true
echo "[deploy] $SERVICE deployed and verified healthy."
