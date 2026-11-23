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
_HERO_ASSET_PATH_RE = re.compile(r"^/config/v1/assets/hero_[a-f0-9]{16,32}$")


def _is_valid_action_destination(dest: str) -> bool:
    clean = (dest or "").strip()
    if not clean:
        return True
    if clean in ALLOWLISTED_DESTINATIONS:
        return True
    parsed = urlsplit(clean)
    return parsed.scheme.lower() == "https" and bool(parsed.netloc)


def _is_valid_hero_image_url(url: str) -> bool:
    clean = (url or "").strip()
    if not clean:
        return True
    if _HERO_ASSET_PATH_RE.match(clean):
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

    # Validate & synchronize version policy semantics
    vp = parsed.versionPolicy
    raw_vp = raw_payload.get("versionPolicy") if isinstance(raw_payload.get("versionPolicy"), dict) else {}
    if "enforcementMode" not in raw_vp:
        vp.enforcementMode = "enforce" if vp.enforcementEnabled else "disabled"

    if vp.enforcementMode == "disabled":
        vp.enforcementEnabled = False
        vp.minimumSupportedVersionCode = 0
        vp.minimumSupportedTag = ""
        vp.recommendedVersionCode = 0
        vp.recommendedTag = ""
    elif vp.enforcementMode == "monitor":
        vp.enforcementEnabled = False
        if vp.recommendedVersionCode <= 0:
            vp.recommendedVersionCode = 0
            vp.recommendedTag = ""
        if vp.minimumSupportedVersionCode <= 0:
            errors.append(
                {
                    "field": "versionPolicy.minimumSupportedVersionCode",
                    "message": "minimumSupportedVersionCode must be > 0 when Monitor only mode is active.",
                }
            )
    else:  # enforce
        vp.enforcementMode = "enforce"
        vp.enforcementEnabled = True
        if vp.minimumSupportedVersionCode <= 0:
            errors.append(
                {
                    "field": "versionPolicy.minimumSupportedVersionCode",
                    "message": "minimumSupportedVersionCode must be > 0 when blocking enforcement is enabled.",
                }
            )
        if vp.recommendedVersionCode <= 0:
            errors.append(
                {
                    "field": "versionPolicy.recommendedVersionCode",
                    "message": "recommendedVersionCode must be > 0 when blocking enforcement is enabled.",
                }
            )

    if (
        vp.enforcementMode != "disabled"
        and vp.minimumSupportedVersionCode > 0
        and vp.recommendedVersionCode > 0
        and vp.minimumSupportedVersionCode > vp.recommendedVersionCode
    ):
        errors.append(
            {
                "field": "versionPolicy.minimumSupportedVersionCode",
                "message": "minimumSupportedVersionCode cannot exceed recommendedVersionCode.",
            }
        )
    if (
        _contains_unsafe_markup(vp.updateMessage)
        or _contains_unsafe_markup(vp.minimumSupportedTag)
        or _contains_unsafe_markup(vp.recommendedTag)
    ):
        errors.append({"field": "versionPolicy.updateMessage", "message": "HTML/script markup is not permitted."})

    # Validate analytics control settings
    if _contains_unsafe_markup(parsed.analytics.pausedReason):
        errors.append({"field": "analytics.pausedReason", "message": "HTML/script markup is not permitted."})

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

    # Validate announcements and normalize single/multi surface targeting
    seen_ann_ids: Set[str] = set()
    for idx, ann in enumerate(parsed.announcements):
        if ann.id in seen_ann_ids:
            errors.append({"field": f"announcements[{idx}].id", "message": f"Duplicate announcement id '{ann.id}'."})
        seen_ann_ids.add(ann.id)
        dedup_surfaces = []
        for s in (ann.surfaces or [ann.surface]):
            if s not in dedup_surfaces:
                dedup_surfaces.append(s)
        ann.surfaces = dedup_surfaces or [ann.surface]
        ann.surface = ann.surfaces[0]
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
        if (
            _contains_unsafe_markup(ann.title)
            or _contains_unsafe_markup(ann.message)
            or _contains_unsafe_markup(ann.actionLabel)
        ):
            errors.append({"field": f"announcements[{idx}]", "message": "HTML/script markup is not permitted."})

    # Validate UI components
    seen_ui_ids: Set[str] = set()
    active_featured_count = 0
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
        if comp.type == "announcement_banner" and not comp.title.strip() and not comp.subtitle.strip():
            errors.append(
                {
                    "field": f"ui.components[{idx}].title",
                    "message": "announcement_banner component requires text.",
                }
            )
        if comp.type == "hero_carousel":
            seen_slide_ids: Set[str] = set()
            for s_idx, slide in enumerate(comp.slides):
                if slide.id in seen_slide_ids:
                    errors.append(
                        {
                            "field": f"ui.components[{idx}].slides[{s_idx}].id",
                            "message": f"Duplicate hero slide id '{slide.id}'.",
                        }
                    )
                seen_slide_ids.add(slide.id)
                if not _is_valid_hero_image_url(slide.imageUrl):
                    errors.append(
                        {
                            "field": f"ui.components[{idx}].slides[{s_idx}].imageUrl",
                            "message": "Slide image must be an uploaded Laterbox asset path or https:// URL.",
                        }
                    )
                if not _is_valid_action_destination(slide.actionDestination):
                    errors.append(
                        {
                            "field": f"ui.components[{idx}].slides[{s_idx}].actionDestination",
                            "message": "Slide destination must be an allowlisted screen name or https:// URL.",
                        }
                    )
                if (
                    _contains_unsafe_markup(slide.heading)
                    or _contains_unsafe_markup(slide.subtitle)
                    or _contains_unsafe_markup(slide.actionLabel)
                ):
                    errors.append(
                        {
                            "field": f"ui.components[{idx}].slides[{s_idx}]",
                            "message": "HTML/script markup is not permitted.",
                        }
                    )
                if slide.enabled and not slide.imageUrl.strip() and not slide.heading.strip():
                    errors.append(
                        {
                            "field": f"ui.components[{idx}].slides[{s_idx}].heading",
                            "message": "Each enabled hero slide needs an image or heading.",
                        }
                    )
            comp.slides = sorted(comp.slides, key=lambda s: s.order)
        if comp.type == "featured_callout_card":
            if comp.visible:
                active_featured_count += 1
                if active_featured_count > 1:
                    errors.append(
                        {
                            "field": f"ui.components[{idx}]",
                            "message": "Only one active Featured Card is allowed in Home Layout.",
                        }
                    )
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
            f"mode={previous.versionPolicy.enforcementMode}->{candidate.versionPolicy.enforcementMode}"
        )
    if previous.analytics != candidate.analytics:
        changes.append(
            f"analytics.collectionEnabled: {previous.analytics.collectionEnabled}->{candidate.analytics.collectionEnabled}"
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
    Filters published configuration so clients only receive features, multi-surface
    notices, and native UI components compatible with their versionCode and capabilities.
    """
    data = config.model_dump(mode="json")
    vcode = client_version_code if client_version_code and client_version_code > 0 else None

    if client_capabilities is not None:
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

    supports_multi_surface = (
        client_capabilities is None
        or "multi_surface" in client_capabilities
        or "surface:collections" in client_capabilities
        or "ui:floating_notice" in client_capabilities
    )
    legacy_surfaces = {"inbox", "movies"}

    filtered_announcements: List[Dict[str, Any]] = []
    for ann in data["announcements"]:
        if vcode is not None:
            if not ann.get("enabled", True):
                continue
            if ann.get("minVersionCode", 0) > 0 and vcode < ann["minVersionCode"]:
                continue
            if ann.get("maxVersionCode", 0) > 0 and vcode > ann["maxVersionCode"]:
                continue
        raw_surfaces = ann.get("surfaces") or [ann.get("surface", "inbox")]
        dedup_surfaces = []
        for s in raw_surfaces:
            if s not in dedup_surfaces:
                dedup_surfaces.append(s)
        if not supports_multi_surface:
            compat_surfaces = [s for s in dedup_surfaces if s in legacy_surfaces]
            if not compat_surfaces:
                continue
            ann["surfaces"] = compat_surfaces
            ann["surface"] = compat_surfaces[0]
        else:
            ann["surfaces"] = dedup_surfaces
            ann["surface"] = dedup_surfaces[0]
        filtered_announcements.append(ann)
    data["announcements"] = filtered_announcements

    filtered_components = []
    for comp in data["ui"]["components"]:
        if vcode is not None:
            if comp.get("minVersionCode", 0) > 0 and vcode < comp["minVersionCode"]:
                continue
            if comp.get("maxVersionCode", 0) > 0 and vcode > comp["maxVersionCode"]:
                continue
            if client_capabilities and f"ui:{comp['type']}" not in client_capabilities and comp["type"] not in client_capabilities:
                continue
        if comp.get("type") == "hero_carousel":
            comp["slides"] = sorted(
                [slide for slide in comp.get("slides", []) if slide.get("enabled", True)],
                key=lambda s: s.get("order", 0),
            )
        filtered_components.append(comp)
    data["ui"]["components"] = sorted(filtered_components, key=lambda c: c.get("order", 0))

    return data
