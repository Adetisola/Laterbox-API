"""Tests for Laterbox AI voice policy, capability manifest sync/evaluation, and contextual title generation."""

from __future__ import annotations

from unittest.mock import patch

from fastapi.testclient import TestClient

import api
import security
from ai import capability_manifest, titles, voice_policy
from config.models import ConfigPayload


def test_capability_manifest_hash_is_deterministic_and_nonempty():
    from ai import orchestrator

    m1 = capability_manifest.get_default_manifest()
    m2 = capability_manifest.get_default_manifest()
    assert m1.manifestVersion == 3
    assert m1.manifestRevision == "2026.11.27-v3"
    assert capability_manifest.MANIFEST_REVISION == "2026.11.27-v3"
    assert len(m1.manifestHash) == 64
    assert m1.manifestHash == m2.manifestHash
    assert len(m1.items) == 13

    # Verify item order independence vs nested list order preservation
    reversed_hash = capability_manifest.compute_manifest_hash(list(reversed(m1.items)), 3)
    assert reversed_hash == m1.manifestHash

    first_with_reordered_actions = m1.items[0].model_copy(
        update={"availableActions": list(reversed(m1.items[0].availableActions))}
    )
    reordered_items = [first_with_reordered_actions, *m1.items[1:]]
    assert capability_manifest.compute_manifest_hash(reordered_items, 3) != m1.manifestHash

    # Verify every item has ASCII-safe strings and allowlisted actions
    for item in m1.items:
        dumped = item.model_dump(mode="json")
        assert len(dumped) == 16
        for text_field in (item.id, item.section, item.title, item.description, item.conditionNote or ""):
            assert text_field.isascii()
        for act in item.availableActions:
            assert act in orchestrator.ACTION_CATEGORY_MAP, f"Action {act!r} missing from ACTION_CATEGORY_MAP"
            assert act.isascii()
        for pre in item.preconditions:
            assert pre.isascii()
        for eff in item.sideEffects:
            assert eff.isascii()
        for rec in item.failureRecoveryPaths:
            assert rec.condition.isascii()
            assert rec.explanation.isascii()
            assert rec.recoveryDestination.isascii()


def test_online_blocked_ids_and_maintenance_evaluation():
    from config.models import MaintenanceConfig

    default_ids = {i.id for i in capability_manifest._DEFAULT_CAPABILITY_ITEMS}
    expected_blocked = {
        "movies.discovery_and_library",
        "movies.recommendations",
        "movies.pip_and_mini_player",
        "assistant.chat_and_actions",
        "downloads.youtube_transcripts",
    }
    assert capability_manifest.ONLINE_BLOCKED_CAPABILITY_IDS == expected_blocked
    assert capability_manifest.ONLINE_BLOCKED_CAPABILITY_IDS.issubset(default_ids)

    remote_maint = ConfigPayload(
        maintenance=MaintenanceConfig(
            enabled=True,
            mode="partial",
            message="Online services paused for catalogue maintenance.",
        )
    )
    res_maint = capability_manifest.evaluate_capabilities(
        runtime=capability_manifest.RuntimeCapabilitySnapshot(clientVersionCode=70),
        remote_config=remote_maint,
    )
    by_id_maint = {c["id"]: c for c in res_maint["capabilities"]}
    for blocked_id in expected_blocked:
        assert by_id_maint[blocked_id]["status"] == "DISABLED"
        assert "catalogue maintenance" in (by_id_maint[blocked_id]["reason"] or "")
    assert by_id_maint["downloads.media_extraction"]["status"] == "CONDITIONALLY_AVAILABLE"

    res_paused = capability_manifest.evaluate_capabilities(
        runtime=capability_manifest.RuntimeCapabilitySnapshot(
            clientVersionCode=70,
            onlineServicesPaused=True,
        ),
        remote_config=ConfigPayload(),
    )
    by_id_paused = {c["id"]: c for c in res_paused["capabilities"]}
    for blocked_id in expected_blocked:
        assert by_id_paused[blocked_id]["status"] == "DISABLED"
    assert by_id_paused["downloads.media_extraction"]["status"] == "CONDITIONALLY_AVAILABLE"


def test_evaluate_capabilities_reflects_remote_flags_version_and_runtime():
    remote = ConfigPayload()
    remote.features["movies_recommendations_enabled"] = False
    remote.features["smart_reminders_enabled"] = True

    runtime = capability_manifest.RuntimeCapabilitySnapshot(
        clientVersionCode=61,
        clientVersionName="1.0.61",
        manifestHash="stale-hash",
        ytDlpState="FAILED",
        youtubeTranscriptsReady=True,
        assistantEnabled=True,
        smartRemindersEnabled=False,
        configuredExportFolderName="Documents/Laterbox",
        configuredExportFolderWritable=True,
    )

    result = capability_manifest.evaluate_capabilities(runtime=runtime, remote_config=remote)
    assert result["manifestSynced"] is False
    by_id = {c["id"]: c for c in result["capabilities"]}

    assert by_id["movies.recommendations"]["status"] == "DISABLED"
    assert by_id["reminders.smart_and_scheduled"]["status"] == "DISABLED"
    assert by_id["movies.pip_and_mini_player"]["status"] == "UNAVAILABLE"
    assert by_id["sharing.deep_links_and_files"]["status"] == "UNAVAILABLE"
    assert by_id["downloads.youtube_transcripts"]["status"] == "CONDITIONALLY_AVAILABLE"
    assert by_id["downloads.saf_export"]["status"] == "SUPPORTED"


def test_voice_policy_and_title_sanitization():
    prompt = voice_policy.build_system_prompt(
        effective_capabilities_block="Cap block",
        runtime_context_block="Ctx block",
        external_search_enabled=True,
    )
    assert "friendly, calm, clear" in prompt
    assert "NEVER expose internal architecture" in prompt

    assert voice_policy.sanitize_title_text('"New conversation"') == ""
    assert voice_policy.sanitize_title_text("  'Sci-Fi Thrillers for Tonight.'  ") == "Sci-Fi Thrillers for Tonight"


def test_title_generation_fallback_and_routes(monkeypatch):
    monkeypatch.setenv("MOVIEBOX_API_KEY", "test-key")
    monkeypatch.setenv("MOVIEBOX_REQUIRE_APP_CHECK", "false")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    title, source = titles.generate_conversation_title(
        first_user_message="Can you please recommend some 90s sci-fi thrillers for tonight?",
    )
    assert source == "fallback"
    assert title.startswith("Recommend some 90s sci-fi")

    client = TestClient(api.app)
    health_resp = client.get("/ai/v1/health")
    assert health_resp.status_code == 200
    health = health_resp.json()
    assert health["status"] == "ok"
    assert health["voicePolicyVersion"] == voice_policy.VOICE_POLICY_VERSION

    manifest_resp = client.get(
        f"/ai/v1/capabilities/manifest?clientHash={health['manifestHash']}",
        headers={"X-API-Key": "test-key"},
    )
    assert manifest_resp.status_code == 200
    assert manifest_resp.json()["clientInSync"] is True

    eval_resp = client.post(
        "/ai/v1/capabilities/evaluate",
        headers={"X-API-Key": "test-key"},
        json={"clientVersionCode": 62, "manifestHash": health["manifestHash"]},
    )
    assert eval_resp.status_code == 200
    assert eval_resp.json()["manifestSynced"] is True

    title_resp = client.post(
        "/ai/v1/titles/generate",
        headers={"X-API-Key": "test-key"},
        json={"firstUserMessage": "Check my downloaded movies offline"},
    )
    assert title_resp.status_code == 200
    assert title_resp.json()["title"] == "Check my downloaded movies offline"
    assert title_resp.json()["source"] == "fallback"


def test_title_generation_uses_gemini_when_configured(monkeypatch):
    monkeypatch.setenv("MOVIEBOX_API_KEY", "test-key")
    monkeypatch.setenv("MOVIEBOX_REQUIRE_APP_CHECK", "false")
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaFakeTestKey1234567890")

    class _FakeResp:
        is_success = True

        @staticmethod
        def json():
            return {
                "candidates": [
                    {"content": {"parts": [{"text": "90s Sci-Fi Thriller Picks"}]}}
                ]
            }

    with patch("ai.titles.httpx.Client") as mock_client_cls:
        mock_client_cls.return_value.__enter__.return_value.post.return_value = _FakeResp()
        title, source = titles.generate_conversation_title(
            first_user_message="Recommend good 90s sci-fi thrillers"
        )
    assert source == "gemini"
    assert title == "90s Sci-Fi Thriller Picks"


def test_extract_actions_ignores_deprecated_run_health_check():
    from ai import orchestrator

    assert "RUN_HEALTH_CHECK" not in orchestrator.ACTION_CATEGORY_MAP
    raw = (
        "Here are your links.\n"
        "[ACTIONS]\n"
        '[{"type":"RUN_HEALTH_CHECK"},{"type":"SEARCH_LINKS","query":"movies"}]\n'
        "[/ACTIONS]"
    )
    display, actions = orchestrator.extract_actions_and_display_text(raw)
    assert display == "Here are your links."
    assert actions == [{"type": "SEARCH_LINKS", "query": "movies"}]


def test_evaluate_capabilities_intro_skip_pip_and_provider_propagation():
    # 1. playerIntroSkipEnabled=False and moviesTvEnabled=False (disables discovery + pip)
    runtime_disabled = capability_manifest.RuntimeCapabilitySnapshot(
        clientVersionCode=70,
        moviesTvEnabled=False,
        playerIntroSkipEnabled=False,
    )
    res_disabled = capability_manifest.evaluate_capabilities(
        runtime=runtime_disabled,
        remote_config=ConfigPayload(),
    )
    by_id_disabled = {c["id"]: c for c in res_disabled["capabilities"]}
    assert by_id_disabled["movies.discovery_and_library"]["status"] == "DISABLED"
    assert by_id_disabled["movies.pip_and_mini_player"]["status"] == "DISABLED"
    assert by_id_disabled["movies.intro_skip"]["status"] == "DISABLED"
    assert by_id_disabled["movies.intro_skip"]["reason"] == "Skip intro controls are turned off."

    # 2. Partial provider disable (MovieBox disabled in runtime, TVMaze disabled in remote config)
    remote_partial = ConfigPayload()
    remote_partial.features["provider_tvmaze_enabled"] = False
    runtime_partial = capability_manifest.RuntimeCapabilitySnapshot(
        clientVersionCode=70,
        moviesTvEnabled=True,
        providerMovieboxEnabled=False,
        providerInternetArchiveEnabled=True,
        providerTvmazeEnabled=True,
    )
    res_partial = capability_manifest.evaluate_capabilities(
        runtime=runtime_partial,
        remote_config=remote_partial,
    )
    by_id_partial = {c["id"]: c for c in res_partial["capabilities"]}
    assert by_id_partial["movies.discovery_and_library"]["status"] == "CONDITIONALLY_AVAILABLE"
    assert "Classic Film Catalogue" in (by_id_partial["movies.discovery_and_library"]["reason"] or "")
    assert "Streaming Catalogue" in (by_id_partial["movies.discovery_and_library"]["reason"] or "")
    assert "TV Episode Guide" in (by_id_partial["movies.discovery_and_library"]["reason"] or "")
    assert (
        "- Active Laterbox Catalogue Services: Streaming Catalogue=off, Classic Film Catalogue=on, TV Episode Guide=off"
        in res_partial["summaryBlock"]
    )

    # 3. All providers disabled
    runtime_none = capability_manifest.RuntimeCapabilitySnapshot(
        clientVersionCode=70,
        providerMovieboxEnabled=False,
        providerInternetArchiveEnabled=False,
        providerTvmazeEnabled=False,
    )
    res_none = capability_manifest.evaluate_capabilities(
        runtime=runtime_none,
        remote_config=ConfigPayload(),
    )
    by_id_none = {c["id"]: c for c in res_none["capabilities"]}
    assert by_id_none["movies.discovery_and_library"]["status"] == "CONDITIONALLY_AVAILABLE"
    assert "All online catalogue services are currently disabled" in (
        by_id_none["movies.discovery_and_library"]["reason"] or ""
    )
    assert (
        "- Active Laterbox Catalogue Services: Streaming Catalogue=off, Classic Film Catalogue=off, TV Episode Guide=off"
        in res_none["summaryBlock"]
    )


def test_manifest_v2_backward_compatibility_and_mismatch_rejection(monkeypatch):
    import json
    from ai import orchestrator

    monkeypatch.setenv("MOVIEBOX_API_KEY", "test-key")
    monkeypatch.setenv("MOVIEBOX_REQUIRE_APP_CHECK", "false")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    v3_hash = capability_manifest.get_default_manifest().manifestHash
    v2_hash = capability_manifest.MANIFEST_V2_HASH
    assert v2_hash == "6ed39aead335cfd17c4e8525a4d7bcb16fc00fd6750ffbca1b51ca4d04ff9edc"
    assert v2_hash != v3_hash

    # Direct helper checks
    assert capability_manifest.is_manifest_hash_synced(v2_hash, client_manifest_version=2) is True
    assert capability_manifest.is_manifest_hash_synced(v2_hash, client_manifest_version=None, allow_v2_without_version=False) is False
    assert capability_manifest.is_manifest_hash_synced(v2_hash, client_manifest_version=None, allow_v2_without_version=True) is True
    assert capability_manifest.is_manifest_hash_synced(v2_hash, client_manifest_version=3, allow_v2_without_version=True) is False
    assert capability_manifest.is_manifest_hash_synced(v3_hash, client_manifest_version=3) is True
    assert capability_manifest.is_manifest_hash_synced(v3_hash, client_manifest_version=None) is True
    assert capability_manifest.is_manifest_hash_synced(v3_hash, client_manifest_version=2) is False
    assert capability_manifest.is_manifest_hash_synced("stale-hash", client_manifest_version=2) is False

    # evaluate_capabilities() checks
    v2_ok = capability_manifest.evaluate_capabilities(
        runtime=capability_manifest.RuntimeCapabilitySnapshot(
            clientVersionCode=70,
            manifestVersion=2,
            manifestRevision="2026.11.21-v2",
            manifestHash=v2_hash,
        )
    )
    assert v2_ok["manifestSynced"] is True

    v3_with_v2_hash = capability_manifest.evaluate_capabilities(
        runtime=capability_manifest.RuntimeCapabilitySnapshot(
            clientVersionCode=71,
            manifestVersion=3,
            manifestHash=v2_hash,
        )
    )
    assert v3_with_v2_hash["manifestSynced"] is False

    v2_stale = capability_manifest.evaluate_capabilities(
        runtime=capability_manifest.RuntimeCapabilitySnapshot(
            clientVersionCode=70,
            manifestVersion=2,
            manifestHash="stale-hash",
        )
    )
    assert v2_stale["manifestSynced"] is False

    client = TestClient(api.app)

    # GET /ai/v1/capabilities/manifest checks (v1.0.84 omits clientVersion)
    resp_v2_no_ver = client.get(
        f"/ai/v1/capabilities/manifest?clientHash={v2_hash}",
        headers={"X-API-Key": "test-key"},
    )
    assert resp_v2_no_ver.status_code == 200
    assert resp_v2_no_ver.json()["clientInSync"] is True

    resp_v2_with_ver = client.get(
        f"/ai/v1/capabilities/manifest?clientHash={v2_hash}&clientVersion=2",
        headers={"X-API-Key": "test-key"},
    )
    assert resp_v2_with_ver.status_code == 200
    assert resp_v2_with_ver.json()["clientInSync"] is True

    resp_v3_with_v2_hash = client.get(
        f"/ai/v1/capabilities/manifest?clientHash={v2_hash}&clientVersion=3",
        headers={"X-API-Key": "test-key"},
    )
    assert resp_v3_with_v2_hash.status_code == 200
    assert resp_v3_with_v2_hash.json()["clientInSync"] is False

    resp_eval_v2 = client.post(
        "/ai/v1/capabilities/evaluate",
        headers={"X-API-Key": "test-key"},
        json={"clientVersionCode": 70, "manifestVersion": 2, "manifestHash": v2_hash},
    )
    assert resp_eval_v2.status_code == 200
    assert resp_eval_v2.json()["manifestSynced"] is True

    # POST /ai/v1/chat/stream emits manifestSynced in response_start SSE event
    stream_v2 = client.post(
        "/ai/v1/chat/stream",
        headers={"X-API-Key": "test-key"},
        json={
            "conversationId": "conv_v2_compat",
            "messages": [{"role": "user", "text": "Hi"}],
            "runtimeSnapshot": {
                "clientVersionCode": 70,
                "manifestVersion": 2,
                "manifestHash": v2_hash,
            },
        },
    )
    assert stream_v2.status_code == 200
    first_data_line = next(
        line[5:].strip() for line in stream_v2.text.splitlines() if line.startswith("data:")
    )
    assert json.loads(first_data_line)["manifestSynced"] is True

    stream_bad = client.post(
        "/ai/v1/chat/stream",
        headers={"X-API-Key": "test-key"},
        json={
            "conversationId": "conv_v3_mismatch",
            "messages": [{"role": "user", "text": "Hi"}],
            "runtimeSnapshot": {
                "clientVersionCode": 71,
                "manifestVersion": 3,
                "manifestHash": v2_hash,
            },
        },
    )
    assert stream_bad.status_code == 200
    bad_data_line = next(
        line[5:].strip() for line in stream_bad.text.splitlines() if line.startswith("data:")
    )
    assert json.loads(bad_data_line)["manifestSynced"] is False


def test_movies_recommendations_cascades_when_movies_tv_disabled():
    # 1. Runtime moviesTvEnabled=False disables movies.recommendations
    res_runtime = capability_manifest.evaluate_capabilities(
        runtime=capability_manifest.RuntimeCapabilitySnapshot(
            clientVersionCode=70,
            moviesTvEnabled=False,
        ),
        remote_config=ConfigPayload(),
    )
    by_id_runtime = {c["id"]: c for c in res_runtime["capabilities"]}
    assert by_id_runtime["movies.discovery_and_library"]["status"] == "DISABLED"
    assert by_id_runtime["movies.pip_and_mini_player"]["status"] == "DISABLED"
    assert by_id_runtime["movies.recommendations"]["status"] == "DISABLED"
    assert by_id_runtime["movies.recommendations"]["reason"] == "Movies & TV section is currently disabled."

    # 2. Remote features["movies_tv_enabled"] = False disables movies.recommendations
    remote_off = ConfigPayload()
    remote_off.features["movies_tv_enabled"] = False
    res_remote = capability_manifest.evaluate_capabilities(
        runtime=capability_manifest.RuntimeCapabilitySnapshot(clientVersionCode=70),
        remote_config=remote_off,
    )
    by_id_remote = {c["id"]: c for c in res_remote["capabilities"]}
    assert by_id_remote["movies.recommendations"]["status"] == "DISABLED"
    assert by_id_remote["movies.recommendations"]["reason"] == "Movies & TV section is currently disabled."

    # 3. Explicit moviesRecommendationsEnabled=False keeps its specific reason intact
    res_explicit = capability_manifest.evaluate_capabilities(
        runtime=capability_manifest.RuntimeCapabilitySnapshot(
            clientVersionCode=70,
            moviesTvEnabled=False,
            moviesRecommendationsEnabled=False,
        ),
        remote_config=ConfigPayload(),
    )
    by_id_explicit = {c["id"]: c for c in res_explicit["capabilities"]}
    assert by_id_explicit["movies.recommendations"]["status"] == "DISABLED"
    assert by_id_explicit["movies.recommendations"]["reason"] == "Personalized recommendations are turned off."


def test_export_capability_manifest_script_out_and_check(tmp_path):
    import json
    import subprocess
    import sys

    out_file = tmp_path / "nested" / "capability_manifest_v3.json"
    export_proc = subprocess.run(
        [sys.executable, "scripts/export_capability_manifest.py", "--out", str(out_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert export_proc.returncode == 0, export_proc.stderr
    assert out_file.is_file()

    check_ok = subprocess.run(
        [sys.executable, "scripts/export_capability_manifest.py", "--check", str(out_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert check_ok.returncode == 0, check_ok.stderr

    # Drift detection: tamper with manifestHash and ensure --check fails non-zero
    payload = json.loads(out_file.read_text(encoding="utf-8"))
    assert payload["manifestVersion"] == 3
    assert len(payload["items"]) == 13
    payload["manifestHash"] = "0" * 64
    out_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    check_drift = subprocess.run(
        [sys.executable, "scripts/export_capability_manifest.py", "--check", str(out_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert check_drift.returncode == 1
    assert "mismatch" in check_drift.stderr.lower() or "error" in check_drift.stderr.lower()


def test_movies_intro_skip_cascades_when_movies_tv_disabled():
    # 1. Runtime moviesTvEnabled=False with playerIntroSkipEnabled=True cascades to DISABLED
    res_runtime = capability_manifest.evaluate_capabilities(
        runtime=capability_manifest.RuntimeCapabilitySnapshot(
            clientVersionCode=70,
            moviesTvEnabled=False,
            playerIntroSkipEnabled=True,
        ),
        remote_config=ConfigPayload(),
    )
    by_id_runtime = {c["id"]: c for c in res_runtime["capabilities"]}
    assert by_id_runtime["movies.intro_skip"]["status"] == "DISABLED"
    assert by_id_runtime["movies.intro_skip"]["reason"] == "Movies & TV section is currently disabled."

    # 2. Remote features["movies_tv_enabled"] = False with playerIntroSkipEnabled=True cascades to DISABLED
    remote_off = ConfigPayload()
    remote_off.features["movies_tv_enabled"] = False
    res_remote = capability_manifest.evaluate_capabilities(
        runtime=capability_manifest.RuntimeCapabilitySnapshot(
            clientVersionCode=70,
            moviesTvEnabled=True,
            playerIntroSkipEnabled=True,
        ),
        remote_config=remote_off,
    )
    by_id_remote = {c["id"]: c for c in res_remote["capabilities"]}
    assert by_id_remote["movies.intro_skip"]["status"] == "DISABLED"
    assert by_id_remote["movies.intro_skip"]["reason"] == "Movies & TV section is currently disabled."

    # 3. Explicit playerIntroSkipEnabled=False keeps its specific reason
    res_explicit_runtime = capability_manifest.evaluate_capabilities(
        runtime=capability_manifest.RuntimeCapabilitySnapshot(
            clientVersionCode=70,
            moviesTvEnabled=False,
            playerIntroSkipEnabled=False,
        ),
        remote_config=ConfigPayload(),
    )
    by_id_explicit = {c["id"]: c for c in res_explicit_runtime["capabilities"]}
    assert by_id_explicit["movies.intro_skip"]["status"] == "DISABLED"
    assert by_id_explicit["movies.intro_skip"]["reason"] == "Skip intro controls are turned off."

    # 4. Explicit remote player_intro_skip_enabled=False keeps its remote config reason
    remote_skip_off = ConfigPayload()
    remote_skip_off.features["movies_tv_enabled"] = False
    remote_skip_off.features["player_intro_skip_enabled"] = False
    res_explicit_remote = capability_manifest.evaluate_capabilities(
        runtime=capability_manifest.RuntimeCapabilitySnapshot(clientVersionCode=70),
        remote_config=remote_skip_off,
    )
    by_id_explicit_remote = {c["id"]: c for c in res_explicit_remote["capabilities"]}
    assert by_id_explicit_remote["movies.intro_skip"]["status"] == "DISABLED"
    assert by_id_explicit_remote["movies.intro_skip"]["reason"] == "Currently turned off in Remote Configuration."


