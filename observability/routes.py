from fastapi import APIRouter, Depends, HTTPException, Query

from config.auth import require_admin_auth
from observability.transport import rpc

router = APIRouter(prefix="/config/v1/admin/observability", tags=["observability"],
                   dependencies=[Depends(require_admin_auth)])


@router.get("/summary")
def summary(hours: int = Query(24, ge=1, le=168)):
    try:
        return rpc("laterbox_telemetry_summary", {"hours": hours})
    except Exception:
        raise HTTPException(status_code=503, detail="Observability store unavailable") from None
