"""Strict validation, diffing, and client-capability filtering for Laterbox configuration."""

from __future__ import annotations

from datetime import datetime, timezone
import re
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import urlsplit

from pydantic import ValidationError

from config.models import (
    ALLOWLISTED_DESTINATIONS,
    ALLOWLISTED_FEATURE_SPECS,
    ALLOWLISTED_RAIL_IDS,
    CONFIG_SCHEMA_VERSION,
    ConfigPayload,
    default_features_map,
)

_HTML_OR_SCRIPT_RE = re.compile(r"<\s*/?\s*(script|iframe|object|embed|svg|html|style)\b", re.IGNORECASE)


def _is_valid_action_destination(dest: str) -> bool:
    clean = (dest or "").strip()
    if not clean:
        return True
    if clean in ALLOWLISTED_DESTINATIONS:
        return True
    parsed = urlsplit(clean)
    return parsed.scheme.lower() == "https" and bool(parsed.netloc)


def _contains_unsafe_markup(text: str) -> bool:
    return bool(_HTML_OR_SCRIPT_RE.search(text or ""))


def _parse_iso_dt(raw: Optional[str]) -> Optional[datetime]:
    if not raw or not raw.strip():
        return None
    normalized = raw.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def validate_config_payload(raw_payload: Dict[str, Any]) -> Tuple[Optional[ConfigPayload], List[Dict[str, str]]]:
    """
    Validates a candidate configuration dictionary against the strict schema and
    semantic allowlists. Returns (validated_model, list_of_field_errors).
    """
    errors: List[Dict[str, str]] = []

    if not isinstance(raw_payload, dict):
        return None, [{"field": "$", "message": "Configuration payload must be a JSON object."}]

    try:
        parsed = ConfigPayload.model_validate(raw_payload)
    except ValidationError as exc:
        for err in exc.errors():
            loc = ".".join(str(part) for part in err.get("loc", ())) or "$"
            errors.append({"field": loc, "message": str(err.get("msg", "Invalid value"))})
        return None, errors

    if parsed.schemaVersion != CONFIG_SCHEMA_VERSION:
        errors.append(
            {
                "field": "schemaVersion",
                "message": f"Unsupported schemaVersion {parsed.schemaVersion}; expected {CONFIG_SCHEMA_VERSION}.",
            }
        )

    # Validate expiresAt if provided
    if parsed.expiresAt:
        try:
            _parse_iso_dt(parsed.expiresAt)
        except ValueError:
            errors.append(
                {
                    "field": "expiresAt",
                    "message": "expiresAt must be a valid ISO-8601 timestamp.",
                }
            )

    # Validate version policy semantics
    vp = parsed.versionPolicy
    if (
        vp.minimumSupportedVersionCode > 0
        and vp.recommendedVersionCode > 0
        and vp.minimumSupportedVersionCode > vp.recommendedVersionCode
    ):
        errors.append(
            {
                "field": "versionPolicy.minimumSupportedVersionCode",
                "message": "minimumSupportedVersionCode cannot exceed recommendedVersionCode.",
            }
        )
    if vp.enforcementEnabled and vp.minimumSupportedVersionCode <= 0:
        errors.append(
            {
                "field": "versionPolicy.minimumSupportedVersionCode",
                "message": "minimumSupportedVersionCode must be > 0 when enforcementEnabled is true.",
            }
        )
    if _contains_unsafe_markup(vp.updateMessage):
        errors.append({"field": "versionPolicy.updateMessage", "message": "HTML/script markup is not permitted."})

    # Validate maintenance semantics
    maint = parsed.maintenance
    if maint.enabled and maint.mode == "none":
        errors.append(
            {
                "field": "maintenance.mode",
                "message": "maintenance.mode cannot be 'none' while maintenance.enabled is true.",
            }
        )
    if not maint.enabled and maint.mode != "none":
        errors.append(
            {
                "field": "maintenance.mode",
                "message": "maintenance.mode must be 'none' when maintenance.enabled is false.",
            }
        )
    if maint.enabled and not maint.title.strip():
        errors.append({"field": "maintenance.title", "message": "Maintenance title is required when enabled."})
    if _contains_unsafe_markup(maint.title) or _contains_unsafe_markup(maint.message):
        errors.append({"field": "maintenance", "message": "HTML/script markup is not permitted."})

    # Validate features allowlist and fill missing defaults cleanly
    unknown_features = [k for k in parsed.features.keys() if k not in ALLOWLISTED_FEATURE_SPECS]
    if unknown_features:
        errors.append(
            {
                "field": "features",
                "message": f"Unknown feature flag(s): {', '.join(sorted(unknown_features))}",
            }
        )
    merged_features = default_features_map()
    for k, v in parsed.features.items():
        if k in merged_features:
            merged_features[k] = bool(v)
    parsed.features = merged_features

    # Validate announcements
    seen_ann_ids: Set[str] = set()
    for idx, ann in enumerate(parsed.announcements):
        if ann.id in seen_ann_ids:
            errors.append({"field": f"announcements[{idx}].id", "message": f"Duplicate announcement id '{ann.id}'."})
        seen_ann_ids.add(ann.id)
        if ann.maxVersionCode > 0 and ann.minVersionCode > ann.maxVersionCode:
            errors.append(
                {
                    "field": f"announcements[{idx}].minVersionCode",
                    "message": "minVersionCode cannot exceed maxVersionCode.",
                }
            )
        if not _is_valid_action_destination(ann.actionDestination):
            errors.append(
                {
                    "field": f"announcements[{idx}].actionDestination",
                    "message": "Destination must be an allowlisted screen name or https:// URL.",
                }
            )
        if _contains_unsafe_markup(ann.title) or _contains_unsafe_markup(ann.message):
            errors.append({"field": f"announcements[{idx}]", "message": "HTML/script markup is not permitted."})

    # Validate UI components
    seen_ui_ids: Set[str] = set()
    for idx, comp in enumerate(parsed.ui.components):
        if comp.id in seen_ui_ids:
            errors.append({"field": f"ui.components[{idx}].id", "message": f"Duplicate UI component id '{comp.id}'."})
        seen_ui_ids.add(comp.id)
        if comp.maxVersionCode > 0 and comp.minVersionCode > comp.maxVersionCode:
            errors.append(
                {
                    "field": f"ui.components[{idx}].minVersionCode",
                    "message": "minVersionCode cannot exceed maxVersionCode.",
                }
            )
        if comp.type == "content_rail":
            if not comp.railId or comp.railId not in ALLOWLISTED_RAIL_IDS:
                errors.append(
                    {
                        "field": f"ui.components[{idx}].railId",
                        "message": "content_rail component requires a valid allowlisted railId.",
                    }
                )
        if comp.type == "announcement_banner" and not comp.title.strip():
            errors.append(
                {
                    "field": f"ui.components[{idx}].title",
                    "message": "announcement_banner component requires a non-empty title.",
                }
            )
        if comp.type == "featured_callout_card":
            if not comp.title.strip():
                errors.append(
                    {
                        "field": f"ui.components[{idx}].title",
                        "message": "featured_callout_card component requires a non-empty title.",
                    }
                )
            if not comp.actionDestination or not _is_valid_action_destination(comp.actionDestination):
                errors.append(
                    {
                        "field": f"ui.components[{idx}].actionDestination",
                        "message": "featured_callout_card requires an allowlisted screen name or https:// URL.",
                    }
                )
        elif not _is_valid_action_destination(comp.actionDestination):
            errors.append(
                {
                    "field": f"ui.components[{idx}].actionDestination",
                    "message": "Destination must be an allowlisted screen name or https:// URL.",
                }
            )
        if _contains_unsafe_markup(comp.title) or _contains_unsafe_markup(comp.subtitle):
            errors.append({"field": f"ui.components[{idx}]", "message": "HTML/script markup is not permitted."})

    if errors:
        return None, errors
    return parsed, []


def compute_config_diff(previous: ConfigPayload, candidate: ConfigPayload) -> List[str]:
    """Produces concise human-readable diff summary lines for preview & audit logs."""
    changes: List[str] = []

    if previous.general != candidate.general:
        changes.append(
            f"general: refresh={previous.general.minRefreshIntervalSeconds}s->{candidate.general.minRefreshIntervalSeconds}s"
        )
    if previous.versionPolicy != candidate.versionPolicy:
        changes.append(
            "versionPolicy: "
            f"min={previous.versionPolicy.minimumSupportedVersionCode}->{candidate.versionPolicy.minimumSupportedVersionCode}, "
            f"rec={previous.versionPolicy.recommendedVersionCode}->{candidate.versionPolicy.recommendedVersionCode}, "
            f"enforce={previous.versionPolicy.enforcementEnabled}->{candidate.versionPolicy.enforcementEnabled}"
        )
    if previous.maintenance != candidate.maintenance:
        if (
            previous.maintenance.mode == candidate.maintenance.mode
            and previous.maintenance.enabled == candidate.maintenance.enabled
        ):
            changes.append(
                f"maintenance: {candidate.maintenance.mode}({candidate.maintenance.enabled}) (banner copy/options updated)"
            )
        else:
            changes.append(
                f"maintenance: {previous.maintenance.mode}({previous.maintenance.enabled})->{candidate.maintenance.mode}({candidate.maintenance.enabled})"
            )
    for key in sorted(ALLOWLISTED_FEATURE_SPECS.keys()):
        old_val = previous.features.get(key)
        new_val = candidate.features.get(key)
        if old_val != new_val:
            changes.append(f"feature.{key}: {old_val}->{new_val}")

    if previous.announcements != candidate.announcements:
        changes.append(f"announcements: {len(previous.announcements)}->{len(candidate.announcements)} item(s)")
    if previous.ui.components != candidate.ui.components:
        changes.append(
            f"ui.components: {len(previous.ui.components)}->{len(candidate.ui.components)} component(s)"
        )
    if previous.expiresAt != candidate.expiresAt:
        changes.append(f"expiresAt: {previous.expiresAt}->{candidate.expiresAt}")
    return changes


def filter_config_for_client(
    config: ConfigPayload,
    *,
    client_version_code: Optional[int] = None,
    client_capabilities: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    """
    Filters published configuration so clients only receive features and native UI
    components compatible with their declared versionCode and capabilities.
    """
    data = config.model_dump(mode="json")
    vcode = client_version_code if client_version_code and client_version_code > 0 else None

    if client_capabilities is not None:
        # Only emit feature keys the client explicitly declares support for (or allowlisted defaults if empty set omitted)
        data["features"] = {
            k: v
            for k, v in data["features"].items()
            if k in ALLOWLISTED_FEATURE_SPECS
            and (
                not client_capabilities
                or f"feature:{k}" in client_capabilities
                or k in client_capabilities
            )
            and (vcode is None or vcode >= ALLOWLISTED_FEATURE_SPECS[k].min_supported_version_code)
        }

    if vcode is not None:
        data["announcements"] = [
            ann
            for ann in data["announcements"]
            if ann.get("enabled", True)
            and (ann.get("minVersionCode", 0) <= 0 or vcode >= ann["minVersionCode"])
            and (ann.get("maxVersionCode", 0) <= 0 or vcode <= ann["maxVersionCode"])
        ]
        filtered_components = []
        for comp in data["ui"]["components"]:
            if comp.get("minVersionCode", 0) > 0 and vcode < comp["minVersionCode"]:
                continue
            if comp.get("maxVersionCode", 0) > 0 and vcode > comp["maxVersionCode"]:
                continue
            if client_capabilities and f"ui:{comp['type']}" not in client_capabilities and comp["type"] not in client_capabilities:
                continue
            filtered_components.append(comp)
        data["ui"]["components"] = sorted(filtered_components, key=lambda c: c.get("order", 0))
    else:
        data["ui"]["components"] = sorted(data["ui"]["components"], key=lambda c: c.get("order", 0))

    return data
