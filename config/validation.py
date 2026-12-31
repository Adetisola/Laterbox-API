"""Strict validation, diffing, and client-capability filtering for Laterbox configuration."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import functools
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
_MONTH_DAY_RE = re.compile(r"^(0[1-9]|1[0-2])-(0[1-9]|[12][0-9]|3[01])$")


def _is_valid_month_day(value: str) -> bool:
    clean = (value or "").strip()
    if not _MONTH_DAY_RE.match(clean):
        return False
    month, day = int(clean[:2]), int(clean[3:])
    try:
        # Validate against a leap year (2024) so 02-29 is accepted and 02-30/04-31 rejected.
        datetime(2024, month, day)
        return True
    except ValueError:
        return False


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


@functools.lru_cache(maxsize=256)
def _parse_iso_dt_cached(normalized: str) -> datetime:
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _parse_iso_dt(raw: Optional[str]) -> Optional[datetime]:
    if not raw or not raw.strip():
        return None
    return _parse_iso_dt_cached(raw.strip())


def _format_utc_iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _normalize_notice_schedule(
    notice: Any,
    raw_notice: Any,
    field_prefix: str,
    errors: List[Dict[str, str]],
    now_dt: datetime,
) -> None:
    notice.starts_at = (notice.starts_at or "").strip() or None
    notice.ends_at = (notice.ends_at or "").strip() or None
    notice.expires_at = (notice.expires_at or "").strip() or None

    starts_dt: Optional[datetime] = None
    ends_dt: Optional[datetime] = None
    explicit_exp_dt: Optional[datetime] = None

    if notice.starts_at:
        try:
            starts_dt = _parse_iso_dt(notice.starts_at)
            if starts_dt is not None:
                notice.starts_at = _format_utc_iso(starts_dt)
        except ValueError:
            errors.append({"field": f"{field_prefix}.starts_at", "message": "starts_at must be a valid ISO-8601 timestamp."})

    if notice.ends_at:
        try:
            ends_dt = _parse_iso_dt(notice.ends_at)
            if ends_dt is not None:
                notice.ends_at = _format_utc_iso(ends_dt)
        except ValueError:
            errors.append({"field": f"{field_prefix}.ends_at", "message": "ends_at must be a valid ISO-8601 timestamp."})

    if notice.expires_at:
        try:
            explicit_exp_dt = _parse_iso_dt(notice.expires_at)
            if explicit_exp_dt is not None:
                notice.expires_at = _format_utc_iso(explicit_exp_dt)
        except ValueError:
            errors.append({"field": f"{field_prefix}.expires_at", "message": "expires_at must be a valid ISO-8601 timestamp."})

    if starts_dt is not None and ends_dt is not None and ends_dt <= starts_dt:
        errors.append({"field": f"{field_prefix}.ends_at", "message": "ends_at must be after starts_at."})
        return
    if starts_dt is not None and ends_dt is None and explicit_exp_dt is not None and explicit_exp_dt <= starts_dt:
        errors.append({"field": f"{field_prefix}.expires_at", "message": "expires_at must be after starts_at."})
        return

    raw_dict = raw_notice if isinstance(raw_notice, dict) else {}
    raw_has_expires = bool(str(raw_dict.get("expires_at") or "").strip())

    if ends_dt is not None:
        notice.expires_at = _format_utc_iso(ends_dt)
    elif float(notice.duration_hours or 0.0) > 0.0:
        if not raw_has_expires or notice.expires_at is None:
            base_dt = starts_dt or now_dt
            notice.expires_at = _format_utc_iso(base_dt + timedelta(hours=float(notice.duration_hours)))
    elif not raw_has_expires:
        notice.expires_at = None


def is_notice_active_at(
    starts_at: Optional[str],
    ends_at: Optional[str],
    expires_at: Optional[str],
    now_dt: Optional[datetime] = None,
) -> bool:
    ref = now_dt or datetime.now(timezone.utc)
    if starts_at:
        try:
            s_dt = _parse_iso_dt(starts_at)
            if s_dt is not None and s_dt > ref:
                return False
        except ValueError:
            return False
    exp_raw = ends_at or expires_at
    if exp_raw:
        try:
            e_dt = _parse_iso_dt(exp_raw)
            if e_dt is not None and e_dt < ref:
                return False
        except ValueError:
            return False
    return True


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
            parts = err.get("loc", ())
            loc = ""
            for part in parts:
                if isinstance(part, int):
                    loc += f"[{part}]"
                else:
                    loc = f"{loc}.{part}" if loc else str(part)
            errors.append({"field": loc or "$", "message": str(err.get("msg", "Invalid value"))})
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

    if vp.enforcementMode != "monitor":
        vp.recommendLatestRelease = False
    if vp.recommendLatestRelease:
        vp.recommendedVersionCode = 0
        vp.recommendedTag = ""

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

    # Validate Notification Intelligence & Intelligence control settings
    if _contains_unsafe_markup(parsed.notifications.pausedReason):
        errors.append({"field": "notifications.pausedReason", "message": "HTML/script markup is not permitted."})
    if _contains_unsafe_markup(parsed.intelligence.pausedReason):
        errors.append({"field": "intelligence.pausedReason", "message": "HTML/script markup is not permitted."})

    # Validate retention policy semantics
    ret_pol = parsed.retention
    if ret_pol.qualifiedWatchMinMs > ret_pol.qualifiedWatchMaxMs:
        errors.append(
            {
                "field": "retention.qualifiedWatchMinMs",
                "message": "qualifiedWatchMinMs cannot exceed qualifiedWatchMaxMs.",
            }
        )

    # Validate experiments policy list
    seen_exp_ids: Set[str] = set()
    for e_idx, exp in enumerate(parsed.experiments.experiments):
        if exp.id in seen_exp_ids:
            errors.append({"field": f"experiments.experiments[{e_idx}].id", "message": f"Duplicate experiment id '{exp.id}'."})
        seen_exp_ids.add(exp.id)
        if (
            _contains_unsafe_markup(exp.name)
            or _contains_unsafe_markup(exp.primaryMetric)
            or _contains_unsafe_markup(exp.policyVersion)
            or any(_contains_unsafe_markup(v) for v in exp.variants)
            or any(_contains_unsafe_markup(g) for g in exp.guardrails)
        ):
            errors.append({"field": f"experiments.experiments[{e_idx}]", "message": "HTML/script markup is not permitted."})

    now_dt = datetime.now(timezone.utc)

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
    _normalize_notice_schedule(maint, raw_payload.get("maintenance"), "maintenance", errors, now_dt)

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
    raw_anns = raw_payload.get("announcements") if isinstance(raw_payload.get("announcements"), list) else []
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
        if not ann.message.strip():
            errors.append(
                {
                    "field": f"announcements[{idx}].message",
                    "message": "Announcement message cannot be empty or whitespace only.",
                }
            )
        if (
            _contains_unsafe_markup(ann.title)
            or _contains_unsafe_markup(ann.message)
            or _contains_unsafe_markup(ann.actionLabel)
        ):
            errors.append({"field": f"announcements[{idx}]", "message": "HTML/script markup is not permitted."})
        raw_ann = raw_anns[idx] if idx < len(raw_anns) else None
        _normalize_notice_schedule(ann, raw_ann, f"announcements[{idx}]", errors, now_dt)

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

    # Validate Festive Experience configuration
    fe = parsed.festiveExperience
    wa = fe.winterAtmosphere
    xmas = fe.christmas
    ny = fe.newYear

    for field_path, md_val in (
        ("festiveExperience.winterAtmosphere.startMonthDay", wa.startMonthDay),
        ("festiveExperience.winterAtmosphere.endMonthDay", wa.endMonthDay),
        ("festiveExperience.christmas.startMonthDay", xmas.startMonthDay),
        ("festiveExperience.christmas.endMonthDay", xmas.endMonthDay),
        ("festiveExperience.christmas.greetingStartMonthDay", xmas.greetingStartMonthDay),
        ("festiveExperience.christmas.greetingEndMonthDay", xmas.greetingEndMonthDay),
    ):
        if not _is_valid_month_day(md_val):
            errors.append(
                {
                    "field": field_path,
                    "message": "Date must be a valid calendar MM-DD value (e.g., 12-18 or 01-01).",
                }
            )

    xmas.greetingText = xmas.greetingText.strip()
    xmas.modal.headline = xmas.modal.headline.strip()
    xmas.modal.message = xmas.modal.message.strip()
    ny.celebration.headlineLine1 = ny.celebration.headlineLine1.strip()
    ny.celebration.headlineLine2 = ny.celebration.headlineLine2.strip()
    ny.celebration.message = ny.celebration.message.strip()

    for field_path, text_val in (
        ("festiveExperience.christmas.greetingText", xmas.greetingText),
        ("festiveExperience.christmas.modal.headline", xmas.modal.headline),
        ("festiveExperience.christmas.modal.message", xmas.modal.message),
        ("festiveExperience.newYear.celebration.headlineLine1", ny.celebration.headlineLine1),
        ("festiveExperience.newYear.celebration.headlineLine2", ny.celebration.headlineLine2),
        ("festiveExperience.newYear.celebration.message", ny.celebration.message),
    ):
        if _contains_unsafe_markup(text_val):
            errors.append({"field": field_path, "message": "HTML/script markup is not permitted."})

    if xmas.greetingEnabled and not xmas.greetingText:
        errors.append(
            {
                "field": "festiveExperience.christmas.greetingText",
                "message": "Christmas header greeting text cannot be empty when enabled.",
            }
        )
    if xmas.modal.enabled:
        if not xmas.modal.headline:
            errors.append(
                {
                    "field": "festiveExperience.christmas.modal.headline",
                    "message": "Christmas modal headline cannot be empty when enabled.",
                }
            )
        if not xmas.modal.message:
            errors.append(
                {
                    "field": "festiveExperience.christmas.modal.message",
                    "message": "Christmas modal message cannot be empty when enabled.",
                }
            )
    if ny.celebration.enabled:
        if not ny.celebration.headlineLine1:
            errors.append(
                {
                    "field": "festiveExperience.newYear.celebration.headlineLine1",
                    "message": "New Year celebration first headline line cannot be empty when enabled.",
                }
            )
        if not ny.celebration.headlineLine2:
            errors.append(
                {
                    "field": "festiveExperience.newYear.celebration.headlineLine2",
                    "message": "New Year celebration second headline line cannot be empty when enabled.",
                }
            )

    seen_seasonal_ids: set[str] = set()
    for s_idx, rule in enumerate(parsed.seasonalCategoryRules):
        rule_id = rule.id.strip()
        rule.id = rule_id
        rule.label = rule.label.strip()
        rule.keywords = [kw.strip() for kw in rule.keywords if kw.strip()]
        if not rule_id:
            errors.append({"field": f"seasonalCategoryRules[{s_idx}].id", "message": "Rule id cannot be empty."})
        elif rule_id in seen_seasonal_ids:
            errors.append({"field": f"seasonalCategoryRules[{s_idx}].id", "message": f"Duplicate seasonal rule id '{rule_id}'."})
        else:
            seen_seasonal_ids.add(rule_id)
        for field_name, val in (("id", rule.id), ("label", rule.label)):
            if _contains_unsafe_markup(val):
                errors.append({"field": f"seasonalCategoryRules[{s_idx}].{field_name}", "message": "HTML/script markup is not permitted."})
        for kw_idx, kw in enumerate(rule.keywords):
            if _contains_unsafe_markup(kw):
                errors.append({"field": f"seasonalCategoryRules[{s_idx}].keywords[{kw_idx}]", "message": "HTML/script markup is not permitted."})
        for m in rule.months:
            if not isinstance(m, int) or m < 1 or m > 12:
                errors.append({"field": f"seasonalCategoryRules[{s_idx}].months", "message": "Months must be integers between 1 and 12."})
                break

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
            f"auto={previous.versionPolicy.recommendLatestRelease}->{candidate.versionPolicy.recommendLatestRelease}, "
            f"mode={previous.versionPolicy.enforcementMode}->{candidate.versionPolicy.enforcementMode}"
        )
    if previous.analytics != candidate.analytics:
        changes.append(
            f"analytics.collectionEnabled: {previous.analytics.collectionEnabled}->{candidate.analytics.collectionEnabled}"
        )
    if previous.intelligence != candidate.intelligence:
        prev_intel = previous.intelligence.model_dump(mode="json")
        cand_intel = candidate.intelligence.model_dump(mode="json")
        changed_intel = [
            k for k in sorted(cand_intel.keys()) if prev_intel.get(k) != cand_intel.get(k)
        ]
        if changed_intel:
            preview_keys = ", ".join(changed_intel[:5])
            suffix = f" (+{len(changed_intel) - 5} more)" if len(changed_intel) > 5 else ""
            changes.append(
                f"intelligence: updated {preview_keys}{suffix} "
                f"(globalPaused={candidate.intelligence.globalPaused}, eiV3Enabled={candidate.intelligence.eiV3Enabled})"
            )
        else:
            changes.append(
                f"intelligence.globalPaused: {previous.intelligence.globalPaused}->{candidate.intelligence.globalPaused}"
            )
    if previous.notifications != candidate.notifications:
        prev_notif = previous.notifications.model_dump(mode="json")
        cand_notif = candidate.notifications.model_dump(mode="json")
        changed_notif = [k for k in sorted(cand_notif.keys()) if prev_notif.get(k) != cand_notif.get(k)]
        if changed_notif:
            preview_keys = ", ".join(changed_notif[:5])
            suffix = f" (+{len(changed_notif) - 5} more)" if len(changed_notif) > 5 else ""
            changes.append(
                f"notifications: updated {preview_keys}{suffix} "
                f"(globalPaused={candidate.notifications.globalPaused}, dailyCap={candidate.notifications.defaultDailyTier3Cap})"
            )
    if previous.retention != candidate.retention:
        changes.append(
            f"retention: min={previous.retention.qualifiedWatchMinMs}->{candidate.retention.qualifiedWatchMinMs}ms, "
            f"max={previous.retention.qualifiedWatchMaxMs}->{candidate.retention.qualifiedWatchMaxMs}ms, "
            f"ratio={previous.retention.qualifiedWatchRatio}->{candidate.retention.qualifiedWatchRatio}"
        )
    if previous.experiments != candidate.experiments:
        changes.append(
            f"experiments: {len(previous.experiments.experiments)}->{len(candidate.experiments.experiments)} experiment(s)"
        )
    if previous.maintenance != candidate.maintenance:
        if (
            previous.maintenance.mode == candidate.maintenance.mode
            and previous.maintenance.enabled == candidate.maintenance.enabled
        ):
            tone_note = (
                f", bannerTone {previous.maintenance.bannerTone}->{candidate.maintenance.bannerTone}"
                if previous.maintenance.bannerTone != candidate.maintenance.bannerTone
                else ""
            )
            changes.append(
                f"maintenance: {candidate.maintenance.mode}({candidate.maintenance.enabled}) (banner copy/options updated{tone_note})"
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
    if previous.seasonalCategoryRules != candidate.seasonalCategoryRules:
        changes.append(
            f"seasonalCategoryRules: {len(previous.seasonalCategoryRules)}->{len(candidate.seasonalCategoryRules)} rule(s)"
        )
    if previous.festiveExperience != candidate.festiveExperience:
        prev_fe = previous.festiveExperience
        cand_fe = candidate.festiveExperience
        if prev_fe.enabled != cand_fe.enabled:
            changes.append(f"festiveExperience.enabled: {prev_fe.enabled}->{cand_fe.enabled}")
        if prev_fe.winterAtmosphere != cand_fe.winterAtmosphere:
            changes.append(
                f"festiveExperience.winterAtmosphere: enabled={cand_fe.winterAtmosphere.enabled}, "
                f"snow={cand_fe.winterAtmosphere.snowEnabled}({cand_fe.winterAtmosphere.snowIntensity}%), "
                f"window={cand_fe.winterAtmosphere.startMonthDay}..{cand_fe.winterAtmosphere.endMonthDay}"
            )
        if prev_fe.christmas != cand_fe.christmas:
            changes.append(
                f"festiveExperience.christmas: enabled={cand_fe.christmas.enabled}, "
                f"hat={cand_fe.christmas.santaHatEnabled}, greeting={cand_fe.christmas.greetingEnabled}, "
                f"modal={cand_fe.christmas.modal.enabled}"
            )
        if prev_fe.newYear != cand_fe.newYear:
            changes.append(
                f"festiveExperience.newYear: enabled={cand_fe.newYear.enabled}, "
                f"countdown={cand_fe.newYear.countdown.enabled}({cand_fe.newYear.countdown.leadDays}d), "
                f"celebration={cand_fe.newYear.celebration.enabled}(fireworks={cand_fe.newYear.celebration.fireworksIntensity}%)"
            )
    if previous.expiresAt != candidate.expiresAt:
        changes.append(f"expiresAt: {previous.expiresAt}->{candidate.expiresAt}")
    return changes


def filter_config_for_client(
    config: ConfigPayload,
    *,
    client_version_code: Optional[int] = None,
    client_capabilities: Optional[Set[str]] = None,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """
    Filters published configuration so clients only receive features, multi-surface
    notices, and native UI components compatible with their versionCode, capabilities,
    and active notice schedule timers.
    """
    data = config.model_dump(mode="json", exclude={"intelligence"})
    # Expose only safe, non-secret active experiment definitions to clients
    raw_exps = (data.get("experiments") or {}).get("experiments") or []
    active_exps = [
        {
            "id": exp["id"],
            "name": exp["name"],
            "enabled": True,
            "rolloutPercent": exp.get("rolloutPercent", 0),
            "variants": list(exp.get("variants") or []),
            "primaryMetric": exp.get("primaryMetric", "weekly_qualified_return_watchers"),
            "guardrails": list(exp.get("guardrails") or []),
            "minSampleSize": exp.get("minSampleSize", 100),
            "policyVersion": exp.get("policyVersion", "v1"),
        }
        for exp in raw_exps
        if isinstance(exp, dict) and exp.get("enabled")
    ]
    data["experiments"] = {"experiments": active_exps}
    vcode = client_version_code if client_version_code and client_version_code > 0 else None
    current_dt = now or datetime.now(timezone.utc)

    maint = data.get("maintenance") or {}
    if (maint.get("enabled") or maint.get("showBannerInNormalMode")) and not is_notice_active_at(
        maint.get("starts_at"),
        maint.get("ends_at"),
        maint.get("expires_at"),
        now_dt=current_dt,
    ):
        # If Normal-mode banner is turned on with duration_hours == 0 and only stale past
        # maintenance timestamps remain (ends_at/expires_at already in the past, starts_at not in the future),
        # clear the stale maintenance timestamps instead of silently hiding the banner.
        raw_dur = float(maint.get("duration_hours") or 0.0)
        starts_at_invalid = False
        try:
            start_dt = _parse_iso_dt(maint.get("starts_at"))
        except ValueError:
            start_dt = None
            starts_at_invalid = True
        is_future_start = start_dt is not None and start_dt > current_dt
        if (
            not starts_at_invalid
            and (not maint.get("enabled"))
            and maint.get("showBannerInNormalMode")
            and raw_dur <= 0.0
            and not is_future_start
        ):
            data["maintenance"] = {
                **maint,
                "starts_at": None,
                "ends_at": None,
                "expires_at": None,
            }
        else:
            data["maintenance"] = {
                **maint,
                "enabled": False,
                "mode": "none",
                "showBannerInNormalMode": False,
            }

    # Omit None schedule keys so Android org.json.JSONObject.optString() never coerces JSON null -> "null"
    cleaned_maint = dict(data.get("maintenance") or {})
    for ts_key in ("starts_at", "ends_at", "expires_at"):
        if cleaned_maint.get(ts_key) is None:
            cleaned_maint.pop(ts_key, None)
    data["maintenance"] = cleaned_maint

    if client_capabilities is not None or vcode is not None:
        data["features"] = {
            k: v
            for k, v in data["features"].items()
            if k in ALLOWLISTED_FEATURE_SPECS
            and (
                client_capabilities is None
                or not client_capabilities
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
        if not is_notice_active_at(
            ann.get("starts_at"),
            ann.get("ends_at"),
            ann.get("expires_at"),
            now_dt=current_dt,
        ):
            continue
        if not ann.get("enabled", True):
            continue
        if vcode is not None:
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
        for ts_key in ("starts_at", "ends_at", "expires_at"):
            if ann.get(ts_key) is None:
                ann.pop(ts_key, None)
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
