"""CallMeBot WhatsApp alerting for confirmed Laterbox service outages and recoveries.

Env vars required to activate:
- LATERBOX_WHATSAPP_ALERT_PHONE  (international format, e.g. +2348012345678)
- LATERBOX_WHATSAPP_ALERT_APIKEY (CallMeBot API key)

Fires ONLY on confirmed `outage` transitions and recoveries (`outage` -> `operational`)
across all 9 monitored services. Never fires on `degraded`, `unknown`, or `maintenance`.
"""

from __future__ import annotations

import logging
import os
import threading
import time
import urllib.parse
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

from status_monitoring.models import (
    SERVICE_DEF_BY_ID,
    ServiceStatus,
    StatusCheckRun,
    sanitize_diagnostic,
)

logger = logging.getLogger("laterbox_status_alerts")

CALLMEBOT_BASE_URL = "https://api.callmebot.com/whatsapp.php"
ALERT_HTTP_TIMEOUT_SEC = 6.0

_alert_state_lock = threading.Lock()
_last_alert_info: Dict[str, Any] = {
    "lastAlertAtIso": None,
    "lastAlertStatus": None,
}


def get_whatsapp_alert_config() -> Tuple[bool, str, str]:
    """Returns (is_configured, phone, apikey)."""
    phone = os.environ.get("LATERBOX_WHATSAPP_ALERT_PHONE", "").strip()
    apikey = os.environ.get("LATERBOX_WHATSAPP_ALERT_APIKEY", "").strip()
    return (bool(phone and apikey), phone, apikey)


def get_alerting_status_summary() -> Dict[str, Any]:
    configured, _, _ = get_whatsapp_alert_config()
    with _alert_state_lock:
        return {
            "configured": configured,
            "provider": "callmebot_whatsapp",
            "triggerRule": "Confirmed Outage & Recovery (all 9 services)",
            "lastAlertAtIso": _last_alert_info["lastAlertAtIso"],
            "lastAlertStatus": _last_alert_info["lastAlertStatus"],
        }


def _default_http_get(url: str, timeout: float) -> Tuple[int, str]:
    import httpx

    resp = httpx.get(url, timeout=timeout)
    return (int(resp.status_code), (resp.text or "")[:160])


def send_whatsapp_message(
    message: str,
    *,
    http_get_fn: Optional[Callable[[str, float], Tuple[int, str]]] = None,
) -> Tuple[bool, str]:
    """Sends a sanitized WhatsApp message via CallMeBot. Never leaks credentials or URLs."""
    configured, phone, apikey = get_whatsapp_alert_config()
    if not configured:
        return (False, "WhatsApp alerting is not configured (set LATERBOX_WHATSAPP_ALERT_PHONE and LATERBOX_WHATSAPP_ALERT_APIKEY).")

    safe_msg = sanitize_diagnostic(message, max_len=360)
    params = urllib.parse.urlencode(
        {
            "phone": phone,
            "text": safe_msg,
            "apikey": apikey,
        }
    )
    url = f"{CALLMEBOT_BASE_URL}?{params}"
    getter = http_get_fn or _default_http_get
    now_iso = datetime.now(tz=timezone.utc).isoformat().replace("+00:00", "Z")
    try:
        code, _ = getter(url, ALERT_HTTP_TIMEOUT_SEC)
        ok = 200 <= code < 300
        with _alert_state_lock:
            _last_alert_info["lastAlertAtIso"] = now_iso
            _last_alert_info["lastAlertStatus"] = "sent" if ok else f"http_{code}"
        if ok:
            return (True, "WhatsApp alert sent via CallMeBot.")
        return (False, f"CallMeBot returned HTTP {code}.")
    except Exception as exc:
        with _alert_state_lock:
            _last_alert_info["lastAlertAtIso"] = now_iso
            _last_alert_info["lastAlertStatus"] = f"error:{type(exc).__name__}"
        logger.warning("WhatsApp alert delivery failed: %s", type(exc).__name__)
        return (False, f"WhatsApp delivery failed ({type(exc).__name__}).")


def evaluate_and_send_transition_alerts(
    prev_statuses: Dict[str, ServiceStatus],
    run: StatusCheckRun,
    *,
    http_get_fn: Optional[Callable[[str, float], Tuple[int, str]]] = None,
) -> List[Dict[str, Any]]:
    """
    Compares previous confirmed service statuses against `run`.
    Sends WhatsApp alerts ONLY for:
    - Confirmed outage transition: prev != 'outage' and curr == 'outage'
    - Recovery from outage: prev == 'outage' and curr == 'operational'
    """
    configured, _, _ = get_whatsapp_alert_config()
    if not configured:
        return []

    outage_lines: List[str] = []
    recovery_lines: List[str] = []
    events: List[Dict[str, Any]] = []

    for sid, res in run.services.items():
        prev = prev_statuses.get(sid)
        curr = res.status
        sdef = SERVICE_DEF_BY_ID.get(sid)
        sname = sdef.name if sdef else sid

        if curr == "outage" and prev != "outage":
            diag = sanitize_diagnostic(res.diagnostic, max_len=110) or "Confirmed outage."
            outage_lines.append(f"- {sname}: {diag}")
            events.append({"serviceId": sid, "transition": "outage"})
        elif prev == "outage" and curr == "operational":
            recovery_lines.append(f"- {sname}: Recovered and operational.")
            events.append({"serviceId": sid, "transition": "recovered"})

    if not outage_lines and not recovery_lines:
        return []

    parts: List[str] = []
    if outage_lines:
        parts.append(f"[LATERBOX OUTAGE] Platform: {run.overallStatus.upper()}")
        parts.extend(outage_lines)
    if recovery_lines:
        parts.append("[LATERBOX RECOVERED]")
        parts.extend(recovery_lines)
    parts.append(f"Checked: {run.checkedAtIso}")

    ok, detail = send_whatsapp_message("\n".join(parts), http_get_fn=http_get_fn)
    for ev in events:
        ev["sent"] = ok
        ev["detail"] = detail
    return events
