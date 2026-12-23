"""End-to-end integration tests for Laterbox Experience Intelligence 2.0 backend modules."""

from __future__ import annotations

import json
import time
from typing import Any, Dict

from fastapi.testclient import TestClient

import api
import security
from ei.repository import InMemoryEiRepository, set_ei_repository_for_testing
from gateway import (
    GatewayRuntimeConfig,
    ModelGateway,
    reset_model_gateway_for_testing,
)


class _SyntheticCloudAdapter:
    """Mock provider adapter returning realistic structured outputs for synthetic EI profiles & catalogue."""

    def __init__(self, *, configured: bool = True) -> None:
        self.configured = configured
        self.prompts_seen = []

    def is_configured(self) -> bool:
        return self.configured

    async def generate_content(self, *, model: str, payload: Dict[str, Any], timeout_sec: float) -> Dict[str, Any]:
        sys_txt = ""
        if "system_instruction" in payload:
            sys_txt = payload["system_instruction"]["parts"][0]["text"]
        user_parts = payload.get("contents", [{}])[0].get("parts", [{}])
        user_txt = str(user_parts[0].get("text") or "")
        self.prompts_seen.append(user_txt)

        if "User Understanding synthesis engine" in sys_txt:
            out = {
                "narrativePreferences": {"unreliable_narrator": 1.6, "puzzle_box": 1.4},
                "tonalPreferences": {"cerebral": 1.7, "tense_suspense": 1.3},
                "characterDynamics": {"moral_ambiguity": 1.2},
                "pacingPreferences": {"propulsive": 1.0},
                "settingPreferences": {"sci_fi_lab": 0.9},
                "regionalPreferences": {},
                "avoidancePreferences": {"slapstick_comedy": 1.4},
                "inferredFacets": [
                    {
                        "facetKey": "mind_bending_thrillers",
                        "facetType": "ENDURING_INTEREST",
                        "displayLabel": "Mind-bending thrillers",
                        "score": 1.9,
                        "confidence": 0.85,
                        "evidenceSummary": "Strong affinity for cerebral mystery & puzzle narratives.",
                        "sourceEventIds": ["ev-like-1", "ev-watch-1"],
                    }
                ],
                "summaryNarrative": "Drawn to cerebral thrillers with puzzle-box plots and moral tension, avoiding broad slapstick.",
            }
        elif "Media Content Understanding analyzer" in sys_txt:
            out = {
                "subgenres": ["cerebral_scifi", "psychological_thriller"],
                "narrativeThemes": ["time_memory", "identity_self"],
                "emotionalTone": ["cerebral", "tense_suspense"],
                "storyStructure": ["non_linear"],
                "characterDynamics": ["moral_ambiguity"],
                "settings": ["research_facility"],
                "pacing": "PROPULSIVE",
                "visualStyle": "LIVE_ACTION",
                "audienceClass": "MATURE",
                "franchiseStem": "",
                "synopsisEvidence": ["memory manipulation conspiracy"],
                "confidence": 0.89,
            }
        elif "Recommendation Orchestrator" in sys_txt:
            out = {
                "adjustments": [
                    {"mediaKey": "cand_match", "bonus": 2.1, "reason": "Strong cerebral puzzle-box match"}
                ]
            }
        elif "Android notification title" in sys_txt:
            out = {"title": "3 cerebral reads waiting", "body": "Jump back into your saved thriller essays tonight."}
        else:
            out = {"title": "Synthesized output", "body": "Done"}
            return {
                "candidates": [{"content": {"parts": [{"text": "Play Inception tonight"}]}}],
                "usageMetadata": {"promptTokenCount": 40, "candidatesTokenCount": 8},
            }

        return {
            "candidates": [{"content": {"parts": [{"text": json.dumps(out)}]}}],
            "usageMetadata": {"promptTokenCount": 180, "candidatesTokenCount": 60},
        }

    async def decide(self, *, model: str, payload: Dict[str, Any], timeout_sec: float) -> Dict[str, Any]:
        questions = payload.get("questions") or {}
        answers: Dict[str, Any] = {}
        for k, q in questions.items():
            qtype = q["type"]
            if qtype == "noul":
                is_mismatch = "mismatch" in k and "cand_avoid" in (q.get("instructions") or "")
                prob = 0.84 if is_mismatch else (0.91 if k == "has_sufficient_metadata" else 0.12)
                answers[k] = {"type": "noul", "noul": prob, "confidence": max(prob, 1.0 - prob)}
            elif qtype == "choice":
                answers[k] = {
                    "type": "choice",
                    "choice": "MATURE",
                    "probabilities": {"KIDS_FAMILY": 0.02, "YOUNG_ADULT": 0.12, "GENERAL": 0.18, "MATURE": 0.65, "other": 0.03},
                    "confidence": 0.65,
                }
            else:
                if "cand_match" in (q.get("instructions") or "") or k == "fit_0":
                    probs = {"0": 0.02, "1": 0.03, "2": 0.10, "3": 0.35, "4": 0.50}
                    score = sum(int(lvl) * p for lvl, p in probs.items())
                    answers[k] = {"type": "score", "score": score, "probabilities": probs, "confidence": 0.50}
                else:
                    probs = {"0": 0.10, "1": 0.25, "2": 0.45, "3": 0.15, "4": 0.05}
                    score = sum(int(lvl) * p for lvl, p in probs.items())
                    answers[k] = {"type": "score", "score": score, "probabilities": probs, "confidence": 0.45}
        return {"answers": answers, "usage": {"total_input_tokens": 220, "total_output_tokens": 0}}


def _setup_synthetic_env(monkeypatch):
    monkeypatch.delenv("MOVIEBOX_REQUIRE_AUTH", raising=False)
    monkeypatch.delenv("MOVIEBOX_REQUIRE_APPCHECK", raising=False)
    monkeypatch.delenv("MOVIEBOX_API_KEY", raising=False)
    monkeypatch.delenv("FIREBASE_PROJECT_NUMBER", raising=False)
    repo = InMemoryEiRepository()
    set_ei_repository_for_testing(repo)
    adapter = _SyntheticCloudAdapter()
    gw = ModelGateway(adapter=adapter, policy_loader=lambda: GatewayRuntimeConfig())
    reset_model_gateway_for_testing(gw)
    return repo, adapter, gw


def test_ei2_full_pipeline_signals_understanding_media_recommendations_and_assistant(monkeypatch):
    from ei.v3_repository import EiV3Repository, reset_ei_v3_repository_for_testing

    _setup_synthetic_env(monkeypatch)
    reset_ei_v3_repository_for_testing(EiV3Repository())
    client = TestClient(api.app)
    headers = {"X-Laterbox-Install-Id": "synth-install-1"}
    assert client.post(
        "/ei/v3/consent",
        headers=headers,
        json={"cloudPersonalizationConsent": True, "consentSource": "test_opt_in"},
    ).status_code == 200
    now_ms = int(time.time() * 1000)

    # 1. Signal ingestion + deduplication + synthetic Cloud User Understanding
    sig_resp = client.post(
        "/ei/v2/signals/batch",
        headers=headers,
        json={
            "deviceId": "dev-pixel",
            "refreshProfile": True,
            "events": [
                {
                    "eventId": "ev-like-1",
                    "signalType": "TITLE_LIKE",
                    "surfaceScope": "MOVIES",
                    "targetKey": "mb_memento",
                    "topics": ["Thriller", "Mystery"],
                    "isMediaCue": True,
                    "createdAtMs": now_ms - 5000,
                    "metadata": {"mediaKey": "mb_memento", "title": "Memento", "genres": ["Thriller", "Mystery"]},
                },
                {
                    "eventId": "ev-watch-1",
                    "signalType": "WATCH_COMPLETED",
                    "surfaceScope": "MOVIES",
                    "targetKey": "mb_primer",
                    "topics": ["Sci-Fi", "Thriller"],
                    "isMediaCue": True,
                    "createdAtMs": now_ms - 3000,
                },
                {
                    "eventId": "ev-search-1",
                    "signalType": "SEARCH_QUERY",
                    "surfaceScope": "MOVIES",
                    "targetKey": "search:hash123",
                    "topics": ["Cooking"],
                    "isMediaCue": False,
                    "createdAtMs": now_ms - 2000,
                },
                {
                    "eventId": "ev-dislike-1",
                    "signalType": "TITLE_DISLIKE",
                    "surfaceScope": "MOVIES",
                    "targetKey": "cand_disliked",
                    "topics": ["Comedy"],
                    "isMediaCue": True,
                    "createdAtMs": now_ms - 1000,
                    "metadata": {"mediaKey": "cand_disliked", "title": "Broad Slapstick", "genres": ["Comedy"]},
                },
                # Duplicate ID must dedupe cleanly
                {
                    "eventId": "ev-watch-1",
                    "signalType": "WATCH_COMPLETED",
                    "surfaceScope": "MOVIES",
                    "targetKey": "mb_primer",
                    "topics": ["Sci-Fi", "Thriller"],
                    "isMediaCue": True,
                    "createdAtMs": now_ms - 3000,
                },
            ],
        },
    )
    assert sig_resp.status_code == 200
    sig_data = sig_resp.json()
    assert sig_data["acceptedCount"] == 4
    assert sig_data["deduplicatedCount"] == 1
    assert sig_data["synthesizedWithCloudModel"] is True

    prof = sig_data["profile"]
    assert prof["narrativePreferences"]["unreliable_narrator"] == 1.6
    # Search intent humility: single search-only facet remains capped <= 0.48
    cook_facets = [f for f in prof["facets"] if f["displayLabel"] == "cooking"]
    assert len(cook_facets) == 1
    assert cook_facets[0]["score"] <= 0.48
    # Explicit feedback authoritative
    fb_map = {f["mediaKey"]: f["reaction"] for f in prof["explicitTitleFeedback"]}
    assert fb_map["mb_memento"] == "LIKE"
    assert fb_map["cand_disliked"] == "DISLIKE"

    # 2. Media Content Understanding with Decision 1 validation & metadata-version dedupe
    media_resp = client.post(
        "/ei/v2/media/analyze",
        headers=headers,
        json={
            "items": [
                {
                    "mediaKey": "cand_match",
                    "title": "Coherence Labyrinth",
                    "genres": ["Thriller", "Sci-Fi"],
                    "synopsis": "A nonlinear psychological memory conspiracy mystery unfolds over one night.",
                    "cast": ["Actor One"],
                    "director": "Director A",
                }
            ]
        },
    )
    assert media_resp.status_code == 200
    mdata = media_resp.json()
    assert mdata["cloudEnrichedCount"] == 1
    mprof = mdata["profiles"][0]
    assert mprof["audienceClass"] == "MATURE"
    assert mprof["decision1AudienceConfidence"] == 0.65
    assert "time_memory" in mprof["narrativeThemes"]

    # Second identical metadata call hits cache
    media_resp2 = client.post(
        "/ei/v2/media/analyze",
        headers=headers,
        json={
            "items": [
                {
                    "mediaKey": "cand_match",
                    "title": "Coherence Labyrinth",
                    "genres": ["Thriller", "Sci-Fi"],
                    "synopsis": "A nonlinear psychological memory conspiracy mystery unfolds over one night.",
                    "cast": ["Actor One"],
                    "director": "Director A",
                }
            ]
        },
    )
    assert media_resp2.status_code == 200
    assert media_resp2.json()["cacheHits"] == 1

    # 3. Recommendation Intelligence 2.0 (excludes disliked, combines Decision 1 + semantic + MMR)
    rec_resp = client.post(
        "/ei/v2/recommendations",
        headers=headers,
        json={
            "candidates": [
                {
                    "mediaKey": "cand_match",
                    "title": "Coherence Labyrinth",
                    "genres": ["Thriller", "Sci-Fi"],
                    "synopsis": "A nonlinear psychological memory conspiracy mystery unfolds over one night.",
                    "addedAtMs": now_ms - 10000,
                    "imdbRating": 8.1,
                },
                {
                    "mediaKey": "cand_disliked",
                    "title": "Broad Slapstick",
                    "genres": ["Comedy"],
                    "synopsis": "Silly prank competition.",
                    "addedAtMs": now_ms - 100,
                },
                {
                    "mediaKey": "cand_recent",
                    "title": "Harbor Drama",
                    "genres": ["Drama"],
                    "synopsis": "Quiet coastal drama about reconciliation.",
                    "addedAtMs": now_ms,
                    "releaseDate": "2026-11-20",
                },
            ],
            "watchHistoryKeys": ["mb_primer"],
        },
    )
    assert rec_resp.status_code == 200
    rdata = rec_resp.json()
    assert rdata["usedDecision1"] is True
    assert rdata["usedCloudModel"] is True
    picked_keys = [p["mediaKey"] for p in rdata["pickedForYou"]]
    assert "cand_disliked" not in picked_keys
    assert picked_keys[0] == "cand_match"
    assert rdata["recentlyAdded"][0]["mediaKey"] == "cand_recent"

    # 4. Controlled Assistant Context obeys opt-in permission strictly
    denied_ctx = client.post(
        "/ei/v2/assistant/context",
        headers=headers,
        json={"personalContextEnabled": False, "remoteIntelligenceEnabled": True},
    )
    assert denied_ctx.status_code == 200
    assert denied_ctx.json()["permitted"] is False
    assert denied_ctx.json()["summaryBlock"] == ""

    allowed_ctx = client.post(
        "/ei/v2/assistant/context",
        headers=headers,
        json={"personalContextEnabled": True, "remoteIntelligenceEnabled": True},
    )
    assert allowed_ctx.status_code == 200
    cdata = allowed_ctx.json()
    assert cdata["permitted"] is True
    assert "cerebral" in cdata["summaryBlock"].lower()
    assert "Memento" in cdata["explicitLikes"]
    assert "Broad Slapstick" in cdata["explicitDislikes"]
    assert "ev-like-1" not in cdata["summaryBlock"]


def test_account_isolation_sync_guest_linking_and_digest_transcribe(monkeypatch):
    _setup_synthetic_env(monkeypatch)
    from config import auth as config_auth

    class _FakeAuth:
        @staticmethod
        def verify_id_token(token: str, app=None, check_revoked: bool = True):
            if token == "acct-a":
                return {"uid": "uid-A", "sub": "uid-A", "email": "a@example.com", "firebase": {"sign_in_provider": "google.com"}}
            if token == "acct-b":
                return {"uid": "uid-B", "sub": "uid-B", "email": "b@example.com", "firebase": {"sign_in_provider": "password"}}
            if token == "guest-g1":
                return {"uid": "uid-G1", "sub": "uid-G1", "firebase": {"sign_in_provider": "anonymous"}}
            raise ValueError("invalid")

    monkeypatch.setenv("FIREBASE_PROJECT_NUMBER", "936855916350")
    monkeypatch.setenv("MOVIEBOX_ALLOW_GUEST_AUTH", "1")
    monkeypatch.setattr(config_auth, "firebase_admin", object())
    monkeypatch.setattr(config_auth, "fb_auth", _FakeAuth)
    monkeypatch.setattr(config_auth, "get_firebase_app", lambda: object())

    client = TestClient(api.app)

    # Guest saves watchlist item
    g_push = client.post(
        "/ei/v2/sync/push",
        headers={"X-Firebase-Auth": "guest-g1"},
        json={
            "deviceId": "dev-1",
            "items": [
                {
                    "entityType": "movie_watchlist",
                    "entityId": "mb_999",
                    "updatedAtMs": 1000,
                    "payload": {"title": "Arrival"},
                }
            ],
        },
    )
    assert g_push.status_code == 200

    # Account A links guest session cryptographically
    link_resp = client.post(
        "/ei/v2/sync/link-guest",
        headers={"X-Laterbox-User-Token": "acct-a", "X-Laterbox-Guest-Token": "guest-g1"},
        json={"deviceId": "dev-1"},
    )
    assert link_resp.status_code == 200
    assert link_resp.json()["movedSyncItems"] == 1

    # Account A pulls item cleanly; Account B is completely isolated
    a_pull = client.get("/ei/v2/sync/pull?sinceMs=0", headers={"X-Laterbox-User-Token": "acct-a"})
    assert a_pull.status_code == 200
    assert len(a_pull.json()["items"]) == 1
    assert a_pull.json()["items"][0]["entityId"] == "mb_999"

    b_pull = client.get("/ei/v2/sync/pull?sinceMs=0", headers={"X-Laterbox-User-Token": "acct-b"})
    assert b_pull.status_code == 200
    assert b_pull.json()["items"] == []

    # Account A deletes cloud data cleanly
    del_resp = client.delete("/ei/v2/account/data", headers={"X-Laterbox-User-Token": "acct-a"})
    assert del_resp.status_code == 200
    assert del_resp.json()["deleted"] is True

    # Digest & Transcribe routes go cleanly through ModelGateway
    digest_resp = client.post(
        "/ai/v1/digest",
        headers={"X-Laterbox-User-Token": "acct-b"},
        json={"pendingCount": 3, "topTopics": ["thriller"], "digestType": "EVENING"},
    )
    assert digest_resp.status_code == 200
    assert digest_resp.json()["title"] == "3 cerebral reads waiting"

    tr_resp = client.post(
        "/ai/v1/transcribe",
        headers={"X-Laterbox-User-Token": "acct-b"},
        json={"audioBase64": "QUFBQUFBQUFBQQ==", "mimeType": "audio/mp4"},
    )
    assert tr_resp.status_code == 200
    assert tr_resp.json()["text"] == "Play Inception tonight"
