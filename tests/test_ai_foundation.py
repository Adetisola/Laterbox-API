"""Tests for Laterbox AI voice policy, capability manifest sync/evaluation, and contextual title generation."""

from __future__ import annotations

from unittest.mock import patch

from fastapi.testclient import TestClient

import api
import security
from ai import capability_manifest, titles, voice_policy
from config.models import ConfigPayload


def test_capability_manifest_hash_is_deterministic_and_nonempty():
    m1 = capability_manifest.get_default_manifest()
    m2 = capability_manifest.get_default_manifest()
    assert m1.manifestVersion == 2
    assert m1.manifestRevision == capability_manifest.MANIFEST_REVISION
    assert len(m1.manifestHash) == 64
    assert m1.manifestHash == m2.manifestHash
    assert len(m1.items) >= 10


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

