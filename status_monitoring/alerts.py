"""Outage and recovery alerting for Laterbox System Status.

Supported providers (auto-selected in priority order):
1. ntfy.sh Push Notifications (zero-signup Android/iOS/desktop push):
   - LATERBOX_NTFY_TOPIC_URL  (e.g. https://ntfy.sh/laterbox-alerts-<secret-slug>)
   - Optional: LATERBOX_NTFY_TOKEN (if using a protected ntfy server/topic)
2. Meta WhatsApp Cloud API:
   - LATERBOX_WHATSAPP_CLOUD_TOKEN
   - LATERBOX_WHATSAPP_PHONE_NUMBER_ID
   - LATERBOX_WHATSAPP_ALERT_PHONE
   - Optional: LATERBOX_WHATSAPP_TEMPLATE_NAME
3. CallMeBot WhatsApp API:
   - LATERBOX_WHATSAPP_ALERT_PHONE
   - LATERBOX_WHATSAPP_ALERT_APIKEY

Fires ONLY on confirmed `outage` transitions and recoveries (`outage` -> `operational`)
across all 9 monitored services. Never fires on `degraded`, `unknown`, or `maintenance`.
"""

from __future__ import annotations

import logging
import os
import re
import threading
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

META_GRAPH_API_VERSION = "v21.0"
CALLMEBOT_BASE_URL = "https://api.callmebot.com/whatsapp.php"
ALERT_HTTP_TIMEOUT_SEC = 8.0

_alert_state_lock = threading.Lock()
_last_alert_info: Dict[str, Any] = {
    "lastAlertAtIso": None,
    "lastAlertStatus": None,
}


def get_whatsapp_alert_config() -> Tuple[bool, str, Dict[str, str]]:
    """Returns (is_configured, provider_name, config_dict) across supported alert providers."""
    ntfy_url = os.environ.get("LATERBOX_NTFY_TOPIC_URL", "").strip()
    if ntfy_url.startswith(("https://", "http://")):
        return (
            True,
            "ntfy",
            {
                "topicUrl": ntfy_url,
                "token": os.environ.get("LATERBOX_NTFY_TOKEN", "").strip(),
            },
        )

    phone = os.environ.get("LATERBOX_WHATSAPP_ALERT_PHONE", "").strip()
    cloud_token = os.environ.get("LATERBOX_WHATSAPP_CLOUD_TOKEN", "").strip()
    phone_number_id = os.environ.get("LATERBOX_WHATSAPP_PHONE_NUMBER_ID", "").strip()
    template_name = os.environ.get("LATERBOX_WHATSAPP_TEMPLATE_NAME", "").strip()
    template_lang = os.environ.get("LATERBOX_WHATSAPP_TEMPLATE_LANG", "en_US").strip() or "en_US"

    if phone and cloud_token and phone_number_id:
        return (
            True,
            "meta_whatsapp_cloud",
            {
                "phone": phone,
                "cloudToken": cloud_token,
                "phoneNumberId": phone_number_id,
                "templateName": template_name,
                "templateLang": template_lang,
            },
        )

    apikey = os.environ.get("LATERBOX_WHATSAPP_ALERT_APIKEY", "").strip()
    if phone and apikey:
        return (
            True,
            "callmebot_whatsapp",
            {
                "phone": phone,
                "apikey": apikey,
            },
        )

    return (False, "ntfy", {})


def get_alerting_status_summary() -> Dict[str, Any]:
    configured, provider, _ = get_whatsapp_alert_config()
    with _alert_state_lock:
        return {
            "configured": configured,
            "provider": provider,
            "triggerRule": "Confirmed Outage & Recovery (all 9 services)",
            "lastAlertAtIso": _last_alert_info["lastAlertAtIso"],
            "lastAlertStatus": _last_alert_info["lastAlertStatus"],
        }


def _default_http_get(url: str, timeout: float) -> Tuple[int, str]:
    import httpx

    resp = httpx.get(url, timeout=timeout)
    return (int(resp.status_code), (resp.text or "")[:160])


def _default_http_post(
    url: str, headers: Dict[str, str], body: Any, timeout: float
) -> Tuple[int, str]:
    import httpx

    if isinstance(body, dict):
        resp = httpx.post(url, headers=headers, json=body, timeout=timeout)
    else:
        resp = httpx.post(url, headers=headers, content=str(body).encode("utf-8"), timeout=timeout)
    return (int(resp.status_code), (resp.text or "")[:200])


def send_whatsapp_message(
    message: str,
    *,
    title: str = "Laterbox Status Alert",
    priority: str = "default",
    tags: str = "bell",
    http_get_fn: Optional[Callable[[str, float], Tuple[int, str]]] = None,
    http_post_fn: Optional[Callable[[str, Dict[str, str], Any, float], Tuple[int, str]]] = None,
) -> Tuple[bool, str]:
    """Sends a sanitized alert via the configured provider (ntfy, Meta WhatsApp Cloud API, or CallMeBot)."""
    configured, provider, cfg = get_whatsapp_alert_config()
    if not configured:
        return (
            False,
            "Alerting is not configured (set LATERBOX_NTFY_TOPIC_URL or WhatsApp credentials in the backend environment).",
        )

    safe_msg = sanitize_diagnostic(message, max_len=400)
    now_iso = datetime.now(tz=timezone.utc).isoformat().replace("+00:00", "Z")

    if provider == "ntfy":
        headers: Dict[str, str] = {
            "Title": title[:80],
            "Priority": priority,
            "Tags": tags,
        }
        if cfg.get("token"):
            headers["Authorization"] = f"Bearer {cfg['token']}"
        poster = http_post_fn or _default_http_post
        try:
            code, _ = poster(cfg["topicUrl"], headers, safe_msg, ALERT_HTTP_TIMEOUT_SEC)
            ok = 200 <= code < 300
            with _alert_state_lock:
                _last_alert_info["lastAlertAtIso"] = now_iso
                _last_alert_info["lastAlertStatus"] = "sent" if ok else f"http_{code}"
            if ok:
                return (True, "Push alert sent via ntfy.")
            return (False, f"ntfy returned HTTP {code}.")
        except Exception as exc:
            with _alert_state_lock:
                _last_alert_info["lastAlertAtIso"] = now_iso
                _last_alert_info["lastAlertStatus"] = f"error:{type(exc).__name__}"
            logger.warning("ntfy alert delivery failed: %s", type(exc).__name__)
            return (False, f"ntfy delivery failed ({type(exc).__name__}).")

    if provider == "meta_whatsapp_cloud":
        to_digits = re.sub(r"\D+", "", cfg["phone"])
        if not to_digits:
            return (False, "LATERBOX_WHATSAPP_ALERT_PHONE is missing valid digits.")
        url = f"https://graph.facebook.com/{META_GRAPH_API_VERSION}/{cfg['phoneNumberId']}/messages"
        headers = {
            "Authorization": f"Bearer {cfg['cloudToken']}",
            "Content-Type": "application/json",
        }
        if cfg.get("templateName"):
            payload: Dict[str, Any] = {
                "messaging_product": "whatsapp",
                "to": to_digits,
                "type": "template",
                "template": {
                    "name": cfg["templateName"],
                    "language": {"code": cfg.get("templateLang") or "en_US"},
                    "components": [
                        {
                            "type": "body",
                            "parameters": [{"type": "text", "text": safe_msg}],
                        }
                    ],
                },
            }
        else:
            payload = {
                "messaging_product": "whatsapp",
                "recipient_type": "individual",
                "to": to_digits,
                "type": "text",
                "text": {"preview_url": False, "body": safe_msg},
            }

        poster = http_post_fn or _default_http_post
        try:
            code, _ = poster(url, headers, payload, ALERT_HTTP_TIMEOUT_SEC)
            ok = 200 <= code < 300
            with _alert_state_lock:
                _last_alert_info["lastAlertAtIso"] = now_iso
                _last_alert_info["lastAlertStatus"] = "sent" if ok else f"http_{code}"
            if ok:
                return (True, "WhatsApp alert sent via Meta WhatsApp Cloud API.")
            return (False, f"Meta WhatsApp Cloud API returned HTTP {code}.")
        except Exception as exc:
            with _alert_state_lock:
                _last_alert_info["lastAlertAtIso"] = now_iso
                _last_alert_info["lastAlertStatus"] = f"error:{type(exc).__name__}"
            logger.warning("Meta WhatsApp alert delivery failed: %s", type(exc).__name__)
            return (False, f"Meta WhatsApp delivery failed ({type(exc).__name__}).")

    # CallMeBot fallback
    params = urllib.parse.urlencode(
        {
            "phone": cfg["phone"],
            "text": safe_msg,
            "apikey": cfg["apikey"],
        }
    )
    url = f"{CALLMEBOT_BASE_URL}?{params}"
    getter = http_get_fn or _default_http_get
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
        logger.warning("CallMeBot WhatsApp alert delivery failed: %s", type(exc).__name__)
        return (False, f"WhatsApp delivery failed ({type(exc).__name__}).")


def evaluate_and_send_transition_alerts(
    prev_statuses: Dict[str, ServiceStatus],
    run: StatusCheckRun,
    *,
    alerted_outage_ids: Optional[set[str]] = None,
    http_get_fn: Optional[Callable[[str, float], Tuple[int, str]]] = None,
    http_post_fn: Optional[Callable[[str, Dict[str, str], Any, float], Tuple[int, str]]] = None,
) -> List[Dict[str, Any]]:
    """
    Compares previous confirmed service statuses (or persisted alerted_outage_ids) against `run`.
    Sends alerts ONLY for:
    - Confirmed outage transition: not already alerted (or prev != 'outage') and curr == 'outage'
    - Recovery from outage: previously alerted (or prev == 'outage') and curr == 'operational'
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

        if alerted_outage_ids is not None:
            was_alerted = sid in alerted_outage_ids
            if curr == "outage" and not was_alerted:
                diag = sanitize_diagnostic(res.diagnostic, max_len=110) or "Confirmed outage."
                outage_lines.append(f"- {sname}: {diag}")
                events.append({"serviceId": sid, "transition": "outage"})
            elif was_alerted and curr == "operational":
                recovery_lines.append(f"- {sname}: Recovered and operational.")
                events.append({"serviceId": sid, "transition": "recovered"})
        else:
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

    title = (
        f"Laterbox Outage ({run.overallStatus.replace('_', ' ').title()})"
        if outage_lines
        else "Laterbox Service Recovered"
    )
    priority = "high" if outage_lines else "default"
    tags = "rotating_light" if outage_lines else "white_check_mark"

    ok, detail = send_whatsapp_message(
        "\n".join(parts),
        title=title,
        priority=priority,
        tags=tags,
        http_get_fn=http_get_fn,
        http_post_fn=http_post_fn,
    )
    for ev in events:
        ev["sent"] = ok
        ev["detail"] = detail
    return events
