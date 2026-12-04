import os
from fastapi.testclient import TestClient

import api
from ei import v3_catalog, v3_composer


def test_diagnostics_cpu_header_only_when_enabled(monkeypatch):
    client = TestClient(api.app)

    monkeypatch.delenv("MOVIEBOX_ENABLE_DIAGNOSTICS", raising=False)
    r_off = client.get("/health")
    assert r_off.status_code == 200
    assert "X-Laterbox-Cpu-Ms" not in r_off.headers

    monkeypatch.setenv("MOVIEBOX_ENABLE_DIAGNOSTICS", "1")
    r_on = client.get("/health")
    assert r_on.status_code == 200
    assert "X-Laterbox-Cpu-Ms" in r_on.headers
    assert float(r_on.headers["X-Laterbox-Cpu-Ms"]) >= 0.0


def test_home_filtered_payload_cached_and_indexed_once(monkeypatch):
    api._HOME_FILTERED_CACHE.clear()
    api._HOME_INDEXED_IDS.clear()

    raw_payload = {
        "data": {
            "operatingList": [
                {
                    "type": "SUBJECTS_MOVIE",
                    "title": "Trending",
                    "subjects": [{"subjectId": "101", "title": "Sample Movie", "subjectType": 1}],
                }
            ]
        }
    }
    filter_calls = 0
    index_calls = 0

    def fake_get_home(_eng=None):
        return raw_payload

    def fake_filter(raw, kind=None):
        nonlocal filter_calls
        filter_calls += 1
        return {"filtered": True, "kind": kind, "raw": raw}

    def fake_index(payload, *, provider_id="moviebox"):
        nonlocal index_calls
        index_calls += 1
        return 1

    monkeypatch.setattr(api, "_get_home_payload_cached", fake_get_home)
    monkeypatch.setattr(api, "_filter_home_payload", fake_filter)
    monkeypatch.setattr(v3_catalog, "index_upstream_payload_safely", fake_index)
    monkeypatch.setattr(api.security, "require_api_auth", lambda: None)

    api.app.dependency_overrides[api.security.require_api_auth] = lambda: None
    try:
        client = TestClient(api.app)
        r1 = client.get("/home")
        r2 = client.get("/home")
        assert r1.status_code == 200
        assert r2.status_code == 200
        assert filter_calls == 1
        assert index_calls == 1
    finally:
        api.app.dependency_overrides.pop(api.security.require_api_auth, None)


def test_passive_catalog_index_kill_switch(monkeypatch):
    monkeypatch.setenv("LATERBOX_DISABLE_PASSIVE_CATALOG_INDEX", "1")
    assert v3_catalog.index_upstream_payload_safely({"items": [{"subjectId": "1"}]}) == 0


def test_non_personalized_composition_cache_avoids_repeated_catalog_scans(monkeypatch):
    v3_composer._NON_PERS_CACHE.clear()
    list_calls = 0

    class FakeRepo:
        def list_all_catalog_records(self):
            nonlocal list_calls
            list_calls += 1
            return []

    repo = FakeRepo()
    c1 = v3_composer._get_or_build_non_personalized_cached(
        repo=repo,
        scope_key="user_a",
        excluded_keys=set(),
        consent_active=False,
        status="NON_PERSONALIZED",
        now_ms=1_700_000_000_000,
    )
    c2 = v3_composer._get_or_build_non_personalized_cached(
        repo=repo,
        scope_key="user_b",
        excluded_keys=set(),
        consent_active=False,
        status="NON_PERSONALIZED",
        now_ms=1_700_000_001_000,
    )
    assert list_calls == 1
    assert c1.scopeKey == "user_a"
    assert c2.scopeKey == "user_b"


def test_cloud_run_adc_detection_without_json_key(monkeypatch):
    from config import auth as config_auth
    from config import service as config_service

    monkeypatch.delenv("FIREBASE_SERVICE_ACCOUNT_JSON", raising=False)
    monkeypatch.delenv("FIREBASE_CREDENTIALS_JSON", raising=False)
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
    monkeypatch.delenv("FIREBASE_PROJECT_ID", raising=False)
    monkeypatch.delenv("K_SERVICE", raising=False)
    assert config_auth.has_firebase_adc_or_env() is False

    monkeypatch.setenv("K_SERVICE", "laterbox-api")
    assert config_auth.has_firebase_adc_or_env() is True
    assert config_service._is_repo_configured_fast() is True

