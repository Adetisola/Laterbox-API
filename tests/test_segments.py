"""Tests for lazy playback segment resolution, provider isolation, bounds validation, and feature toggles."""

from __future__ import annotations

import httpx
from fastapi.testclient import TestClient

import api
import security
from config import service as config_service
from config.models import ALLOWLISTED_FEATURE_SPECS, ConfigPayload, PublishedConfigRecord
from segments.models import (
    MatchClassification,
    SegmentMarker,
    SegmentProvider,
    SegmentType,
)
from segments.providers import (
    INTRODB_ATTRIBUTION,
    INTRODB_LICENSE_ID,
    SKIPDB_ATTRIBUTION,
    SKIPDB_LICENSE_ID,
    ProviderFetchResult,
    ProviderRateLimitedError,
    ProviderTransientError,
    fetch_introdb_segments,
    fetch_skipdb_segments,
)
from segments.resolver import (
    get_segment_provider_flags,
    reset_segment_resolver_state,
    resolve_segments_for_title,
)


def _client_factory_from_transport(transport: httpx.MockTransport):
    return lambda: httpx.Client(transport=transport)


def test_introdb_normalization_and_absent_flags():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/segments"
        assert request.url.params["imdb_id"] == "tt0944947"
        assert request.url.params["season"] == "1"
        assert request.url.params["episode"] == "2"
        return httpx.Response(
            200,
            json={
                "intro": {"start_ms": 12_000, "end_ms": 96_000, "confidence": 0.92, "submission_count": 5},
                "outro": {"start_ms": 3_100_000, "end_ms": 3_250_000, "confidence": 0.81},
                "no_recap": True,
            },
        )

    res = fetch_introdb_segments(
        imdb_id="tt0944947",
        media_type="tv",
        season=1,
        episode=2,
        canonical_content_id="mb:123:s01e02",
        stream_duration_ms=3_300_000,
        http_client_factory=_client_factory_from_transport(httpx.MockTransport(handler)),
    )
    assert res.hit is True
    assert SegmentType.RECAP in res.confirmed_absent
    assert len(res.markers) == 2
    assert res.markers[0].source == SegmentProvider.INTRODB
    assert res.markers[0].matchType == MatchClassification.VERIFIED
    assert res.attribution == INTRODB_ATTRIBUTION
    assert res.provider_name == "IntroDB"
    assert res.license_id == INTRODB_LICENSE_ID


def test_skipdb_normalization_attribution_movie_support_and_out_of_range_filtered():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "api.skipdb.tv"
        assert request.url.path == "/api/segments"
        assert request.url.params["adjust"] == "conservative"
        assert request.url.params["duration"] == "1440"
        return httpx.Response(
            200,
            json={
                "segments": {
                    "intro": {"start_ms": 85_000, "end_ms": 175_000, "match": "shifted", "adjusted": True, "confidence": 0.88},
                    "recap": {"start_ms": 0, "end_ms": 0, "match": "exact", "adjusted": False, "confidence": 1.0},
                    "outro": {"start_ms": 1_320_000, "end_ms": 1_410_000, "match": "exact", "adjusted": False, "confidence": 0.91},
                    "preview": {"start_ms": 1_450_000, "end_ms": 1_490_000, "match": "out-of-range", "adjusted": False, "confidence": 0.95},
                }
            },
        )

    res = fetch_skipdb_segments(
        imdb_id="tt0409591",
        media_type="tv",
        season=2,
        episode=3,
        stream_duration_ms=1_440_000,
        http_client_factory=_client_factory_from_transport(httpx.MockTransport(handler)),
    )
    assert res.hit is True
    assert len(res.markers) == 2
    assert res.markers[0].matchType == MatchClassification.SHIFTED
    assert res.markers[0].adjusted is True
    assert res.markers[0].source == SegmentProvider.SKIPDB
    assert SegmentType.RECAP in res.confirmed_absent
    assert all(m.segmentType != SegmentType.PREVIEW for m in res.markers)
    assert res.attribution == SKIPDB_ATTRIBUTION
    assert res.provider_name == "SkipDB"
    assert res.license_id == SKIPDB_LICENSE_ID
    assert res.license_url == "https://skipdb.tv/license"

    def movie_handler(request: httpx.Request) -> httpx.Response:
        assert "season" not in request.url.params
        assert "episode" not in request.url.params
        assert request.url.params["imdb_id"] == "tt0371746"
        return httpx.Response(
            200,
            json={
                "segments": {
                    "outro": {"start_ms": 7_000_000, "end_ms": 7_450_000, "match": "exact", "adjusted": False, "confidence": 0.90},
                }
            },
        )

    movie_res = fetch_skipdb_segments(
        imdb_id="tt0371746",
        media_type="movie",
        season=0,
        episode=0,
        stream_duration_ms=7_500_000,
        http_client_factory=_client_factory_from_transport(httpx.MockTransport(movie_handler)),
    )
    assert movie_res.hit is True
    assert len(movie_res.markers) == 1
    assert movie_res.markers[0].mediaType == "movie"
    assert movie_res.markers[0].seasonNumber is None
    assert movie_res.markers[0].episodeNumber is None
    assert movie_res.attribution == SKIPDB_ATTRIBUTION


def test_resolver_isolates_provider_failures_and_caches():
    reset_segment_resolver_state()
    calls = {"intro": 0, "skip": 0}

    def failing_introdb(**kwargs):
        calls["intro"] += 1
        raise ProviderTransientError("introdb", "HTTP 503")

    def working_skipdb(**kwargs):
        calls["skip"] += 1
        return ProviderFetchResult(
            provider=SegmentProvider.SKIPDB,
            markers=[
                SegmentMarker(
                    canonicalContentId=kwargs["canonical_content_id"],
                    imdbId=kwargs["imdb_id"],
                    mediaType="tv",
                    seasonNumber=1,
                    episodeNumber=1,
                    segmentType=SegmentType.INTRO,
                    startMs=10_000,
                    endMs=95_000,
                    source=SegmentProvider.SKIPDB,
                    confidence=0.90,
                    matchType=MatchClassification.EXACT,
                    adjusted=False,
                )
            ],
            hit=True,
        )

    resp1 = resolve_segments_for_title(
        subject_id="sub_1",
        season=1,
        episode=1,
        stream_duration_ms=2_400_000,
        imdb_id_override="tt1234567",
        season_metadata_resolver=lambda sid, se, imdb: {"episodes": [{"episode": 1}]},
        introdb_fetcher=failing_introdb,
        skipdb_fetcher=working_skipdb,
        provider_flags_override=(True, True),
    )
    assert resp1.mappingVerified is True
    assert resp1.cached is False
    assert len(resp1.segments) == 1
    assert resp1.segments[0].source == SegmentProvider.SKIPDB
    assert resp1.segments[0].safeForAutoSeek is True
    assert calls == {"intro": 1, "skip": 1}

    resp2 = resolve_segments_for_title(
        subject_id="sub_1",
        season=1,
        episode=1,
        stream_duration_ms=2_400_000,
        imdb_id_override="tt1234567",
        season_metadata_resolver=lambda sid, se, imdb: {"episodes": [{"episode": 1}]},
        introdb_fetcher=failing_introdb,
        skipdb_fetcher=working_skipdb,
        provider_flags_override=(True, True),
    )
    assert resp2.cached is True
    assert calls == {"intro": 1, "skip": 1}


def test_resolver_skips_off_by_default_skipdb_and_respects_rate_limit():
    reset_segment_resolver_state()
    skip_calls = {"count": 0}

    def ratelimited_introdb(**kwargs):
        raise ProviderRateLimitedError("introdb", retry_after_sec=60.0)

    def should_not_call_skipdb(**kwargs):
        skip_calls["count"] += 1
        return ProviderFetchResult(provider=SegmentProvider.SKIPDB)

    resp = resolve_segments_for_title(
        subject_id="sub_rl",
        season=1,
        episode=2,
        stream_duration_ms=1_800_000,
        imdb_id_override="tt7654321",
        season_metadata_resolver=lambda sid, se, imdb: {"episodes": [{"episode": 2}]},
        introdb_fetcher=ratelimited_introdb,
        skipdb_fetcher=should_not_call_skipdb,
        provider_flags_override=(True, False),
        use_cache=False,
    )
    assert resp.providersQueried == ["introdb"]
    assert skip_calls["count"] == 0
    assert resp.segments == []

    # Circuit breaker cooldown prevents hammering IntroDB immediately on next uncached request.
    intro_calls = {"count": 0}

    def counted_introdb(**kwargs):
        intro_calls["count"] += 1
        return ProviderFetchResult(provider=SegmentProvider.INTRODB)

    resp2 = resolve_segments_for_title(
        subject_id="sub_rl_2",
        season=1,
        episode=3,
        stream_duration_ms=1_800_000,
        imdb_id_override="tt7654321",
        season_metadata_resolver=lambda sid, se, imdb: {"episodes": [{"episode": 3}]},
        introdb_fetcher=counted_introdb,
        provider_flags_override=(True, False),
        use_cache=False,
    )
    assert intro_calls["count"] == 0
    assert resp2.providersQueried == []


def test_resolver_blocks_aired_episode_mismatch_and_out_of_bounds_segments():
    reset_segment_resolver_state()
    provider_calls = {"count": 0}

    def tracked_intro(**kwargs):
        provider_calls["count"] += 1
        return ProviderFetchResult(provider=SegmentProvider.INTRODB)

    # Mismatched episode number vs aired season count
    mismatch = resolve_segments_for_title(
        subject_id="anime_1",
        season=1,
        episode=1050,
        stream_duration_ms=1_400_000,
        imdb_id_override="tt0388629",
        season_metadata_resolver=lambda sid, se, imdb: {"episodes": [{"episode": 1}, {"episode": 2}]},
        introdb_fetcher=tracked_intro,
        provider_flags_override=(True, False),
    )
    assert mismatch.mappingVerified is False
    assert mismatch.mappingReason == "episode_not_in_aired_season"
    assert provider_calls["count"] == 0

    # Valid episode with invalid / out-of-bounds timestamps gets filtered
    def noisy_intro(**kwargs):
        return ProviderFetchResult(
            provider=SegmentProvider.INTRODB,
            markers=[
                # Out of range beyond duration
                SegmentMarker(
                    segmentType=SegmentType.OUTRO,
                    startMs=1_420_000,
                    endMs=1_500_000,
                    source=SegmentProvider.INTRODB,
                    confidence=0.9,
                    matchType=MatchClassification.EXACT,
                ),
                # Low confidence
                SegmentMarker(
                    segmentType=SegmentType.INTRO,
                    startMs=10_000,
                    endMs=80_000,
                    source=SegmentProvider.INTRODB,
                    confidence=0.30,
                    matchType=MatchClassification.EXACT,
                ),
            ],
            hit=True,
        )

    filtered = resolve_segments_for_title(
        subject_id="show_2",
        season=1,
        episode=1,
        stream_duration_ms=1_400_000,
        imdb_id_override="tt1111111",
        season_metadata_resolver=lambda sid, se, imdb: {"episodes": [{"episode": 1}]},
        introdb_fetcher=noisy_intro,
        provider_flags_override=(True, False),
    )
    assert filtered.segments == []


def test_resolver_does_not_blindly_merge_conflicting_providers():
    reset_segment_resolver_state()

    def intro_provider(**kwargs):
        return ProviderFetchResult(
            provider=SegmentProvider.INTRODB,
            markers=[
                SegmentMarker(
                    segmentType=SegmentType.INTRO,
                    startMs=15_000,
                    endMs=95_000,
                    source=SegmentProvider.INTRODB,
                    confidence=0.80,
                    matchType=MatchClassification.EXACT,
                )
            ],
            hit=True,
        )

    def skip_provider(**kwargs):
        return ProviderFetchResult(
            provider=SegmentProvider.SKIPDB,
            markers=[
                SegmentMarker(
                    segmentType=SegmentType.INTRO,
                    startMs=120_000,
                    endMs=210_000,
                    source=SegmentProvider.SKIPDB,
                    confidence=0.82,
                    matchType=MatchClassification.EXACT,
                )
            ],
            hit=True,
        )

    resp = resolve_segments_for_title(
        subject_id="conflict_1",
        season=1,
        episode=1,
        stream_duration_ms=2_500_000,
        imdb_id_override="tt2222222",
        season_metadata_resolver=lambda sid, se, imdb: {"episodes": [{"episode": 1}]},
        introdb_fetcher=intro_provider,
        skipdb_fetcher=skip_provider,
        provider_flags_override=(True, True),
    )
    assert resp.segments == []


def test_api_segments_endpoint_lazy_route_and_attribution(monkeypatch):
    reset_segment_resolver_state()
    config_service.set_config_repository_for_testing(None)

    class _FakeRepo:
        def get_published(self):
            return PublishedConfigRecord(
                revision=1,
                etag="etag-1",
                publishedAt="2026-12-01T00:00:00Z",
                config=ConfigPayload(
                    features={"segments_introdb_enabled": True, "segments_skipdb_enabled": False}
                ),
            )

    config_service.set_config_repository_for_testing(_FakeRepo())
    try:
        class _FakeEngine:
            def get_details(self, subject_id: str):
                return {
                    "subject_id": subject_id,
                    "subject_type": 2,
                    "imdb_id": "tt0944947",
                    "duration_sec": 3000,
                    "seasons": [{"se": 1, "maxEp": 10}],
                }

            def get_playback_markers(self, subject_id: str, season: int, episode: int):
                return {}

        monkeypatch.setattr(api, "_get_engine", lambda: _FakeEngine())
        monkeypatch.setattr(
            "segments.resolver.fetch_introdb_segments",
            lambda **kwargs: ProviderFetchResult(
                provider=SegmentProvider.INTRODB,
                markers=[
                    SegmentMarker(
                        canonicalContentId=kwargs["canonical_content_id"],
                        imdbId=kwargs["imdb_id"],
                        mediaType="tv",
                        seasonNumber=1,
                        episodeNumber=1,
                        segmentType=SegmentType.INTRO,
                        startMs=5_000,
                        endMs=90_000,
                        source=SegmentProvider.INTRODB,
                        confidence=0.92,
                        matchType=MatchClassification.VERIFIED,
                    )
                ],
                attribution=INTRODB_ATTRIBUTION,
                hit=True,
            ),
        )
        monkeypatch.setattr(
            "metadata_enrichment.resolve_season_episode_metadata",
            lambda sid, se, imdb_id=None: {"episodes": [{"episode": 1}]},
        )

        # Verify security auth is active (or override for unit test if auth disabled)
        monkeypatch.setenv("LATERBOX_ALLOW_UNVERIFIED_DEV", "true")
        with TestClient(api.app) as client:
            resp = client.get("/api/segments/12345?se=1&ep=1&duration_ms=3000000")
        assert resp.status_code == 200
        body = resp.json()
        assert body["subjectId"] == "12345"
        assert body["imdbId"] == "tt0944947"
        assert body["mappingVerified"] is True
        assert body["providersQueried"] == ["introdb"]
        assert body["attribution"] == [INTRODB_ATTRIBUTION]
        assert len(body["providerAttributions"]) == 1
        assert body["providerAttributions"][0]["provider"] == "introdb"
        assert body["providerAttributions"][0]["licenseId"] == INTRODB_LICENSE_ID
        assert len(body["segments"]) == 1
        assert body["segments"][0]["segmentType"] == "intro"
        assert body["segments"][0]["safeForAutoSeek"] is True
    finally:
        config_service.set_config_repository_for_testing(None)


def test_provider_toggle_defaults_and_independent_configuration():
    assert ALLOWLISTED_FEATURE_SPECS["segments_introdb_enabled"].default_enabled is True
    assert ALLOWLISTED_FEATURE_SPECS["segments_skipdb_enabled"].default_enabled is True

    config_service.set_config_repository_for_testing(None)
    try:
        assert get_segment_provider_flags() == (True, True)

        class _FlagRepo:
            def __init__(self, features):
                self._features = features

            def get_published(self):
                return PublishedConfigRecord(
                    revision=2,
                    etag="etag-2",
                    publishedAt="2026-12-01T00:00:00Z",
                    config=ConfigPayload(features=self._features),
                )

        # Disabling SkipDB leaves IntroDB enabled
        config_service.set_config_repository_for_testing(
            _FlagRepo({"segments_introdb_enabled": True, "segments_skipdb_enabled": False})
        )
        config_service.reset_config_cache()
        assert get_segment_provider_flags() == (True, False)

        # Disabling IntroDB leaves SkipDB enabled
        config_service.set_config_repository_for_testing(
            _FlagRepo({"segments_introdb_enabled": False, "segments_skipdb_enabled": True})
        )
        config_service.reset_config_cache()
        assert get_segment_provider_flags() == (False, True)

        # Empty feature overrides still default both to True
        config_service.set_config_repository_for_testing(_FlagRepo({}))
        config_service.reset_config_cache()
        assert get_segment_provider_flags() == (True, True)
    finally:
        config_service.set_config_repository_for_testing(None)
        config_service.reset_config_cache()


def test_resolver_exposes_skipdb_and_introdb_attribution_and_provider_metadata():
    reset_segment_resolver_state()

    def intro_fn(**kwargs):
        return ProviderFetchResult(
            provider=SegmentProvider.INTRODB,
            markers=[
                SegmentMarker(
                    segmentType=SegmentType.INTRO,
                    startMs=10_000,
                    endMs=90_000,
                    source=SegmentProvider.INTRODB,
                    confidence=0.92,
                    matchType=MatchClassification.VERIFIED,
                )
            ],
            attribution=INTRODB_ATTRIBUTION,
            provider_name="IntroDB",
            license_id=INTRODB_LICENSE_ID,
            hit=True,
        )

    def skip_fn(**kwargs):
        return ProviderFetchResult(
            provider=SegmentProvider.SKIPDB,
            markers=[
                SegmentMarker(
                    segmentType=SegmentType.OUTRO,
                    startMs=2_200_000,
                    endMs=2_350_000,
                    source=SegmentProvider.SKIPDB,
                    confidence=0.88,
                    matchType=MatchClassification.EXACT,
                    adjusted=False,
                )
            ],
            attribution=SKIPDB_ATTRIBUTION,
            provider_name="SkipDB",
            license_id=SKIPDB_LICENSE_ID,
            hit=True,
        )

    resp = resolve_segments_for_title(
        subject_id="both_1",
        season=1,
        episode=4,
        stream_duration_ms=2_400_000,
        imdb_id_override="tt0944947",
        season_metadata_resolver=lambda sid, se, imdb: {"episodes": [{"episode": 4}]},
        introdb_fetcher=intro_fn,
        skipdb_fetcher=skip_fn,
        provider_flags_override=(True, True),
    )
    assert resp.providersQueried == ["introdb", "skipdb"]
    assert {m.source for m in resp.segments} == {SegmentProvider.INTRODB, SegmentProvider.SKIPDB}
    assert resp.attribution == [INTRODB_ATTRIBUTION, SKIPDB_ATTRIBUTION]
    assert [pa.provider for pa in resp.providerAttributions] == [SegmentProvider.INTRODB, SegmentProvider.SKIPDB]
    assert all(pa.licenseId == "ODbL-1.0" for pa in resp.providerAttributions)

    # SkipDB-only (e.g. IntroDB disabled) still carries SkipDB attribution
    skip_only = resolve_segments_for_title(
        subject_id="skip_only_1",
        season=1,
        episode=4,
        stream_duration_ms=2_400_000,
        imdb_id_override="tt0944947",
        season_metadata_resolver=lambda sid, se, imdb: {"episodes": [{"episode": 4}]},
        introdb_fetcher=intro_fn,
        skipdb_fetcher=skip_fn,
        provider_flags_override=(False, True),
    )
    assert skip_only.providersQueried == ["skipdb"]
    assert skip_only.attribution == [SKIPDB_ATTRIBUTION]
    assert len(skip_only.providerAttributions) == 1
    assert skip_only.providerAttributions[0].providerName == "SkipDB"


def test_safe_for_auto_seek_requires_reliable_duration_exact_unshifted_match_and_non_protected_type():
    reset_segment_resolver_state()

    def mixed_markers(**kwargs):
        return ProviderFetchResult(
            provider=SegmentProvider.SKIPDB,
            markers=[
                # Shifted/adjusted intro: preserved for manual skip, NOT safeForAutoSeek
                SegmentMarker(
                    segmentType=SegmentType.INTRO,
                    startMs=15_000,
                    endMs=95_000,
                    source=SegmentProvider.SKIPDB,
                    confidence=0.92,
                    matchType=MatchClassification.SHIFTED,
                    adjusted=True,
                ),
                # Protected post-credits: NEVER safeForAutoSeek even with high confidence
                SegmentMarker(
                    segmentType=SegmentType.POST_CREDITS,
                    startMs=2_320_000,
                    endMs=2_370_000,
                    source=SegmentProvider.INTRODB,
                    confidence=0.95,
                    matchType=MatchClassification.VERIFIED,
                    adjusted=False,
                ),
                # Protected preview: NEVER safeForAutoSeek
                SegmentMarker(
                    segmentType=SegmentType.PREVIEW,
                    startMs=2_370_000,
                    endMs=2_395_000,
                    source=SegmentProvider.SKIPDB,
                    confidence=0.95,
                    matchType=MatchClassification.EXACT,
                    adjusted=False,
                ),
            ],
            hit=True,
        )

    with_dur = resolve_segments_for_title(
        subject_id="safe_1",
        season=1,
        episode=1,
        stream_duration_ms=2_400_000,
        imdb_id_override="tt1234567",
        season_metadata_resolver=lambda sid, se, imdb: {"episodes": [{"episode": 1}]},
        introdb_fetcher=lambda **kwargs: ProviderFetchResult(provider=SegmentProvider.INTRODB),
        skipdb_fetcher=mixed_markers,
        provider_flags_override=(True, True),
    )
    assert len(with_dur.segments) == 3
    assert all(m.safeForAutoSeek is False for m in with_dur.segments)

    # Missing or unreliable duration (None or 0) must NEVER produce safeForAutoSeek=True
    def exact_intro(**kwargs):
        return ProviderFetchResult(
            provider=SegmentProvider.INTRODB,
            markers=[
                SegmentMarker(
                    segmentType=SegmentType.INTRO,
                    startMs=10_000,
                    endMs=85_000,
                    source=SegmentProvider.INTRODB,
                    confidence=0.95,
                    matchType=MatchClassification.VERIFIED,
                    adjusted=False,
                )
            ],
            hit=True,
        )

    no_dur = resolve_segments_for_title(
        subject_id="no_dur_1",
        season=1,
        episode=1,
        stream_duration_ms=None,
        imdb_id_override="tt1234567",
        season_metadata_resolver=lambda sid, se, imdb: {"episodes": [{"episode": 1}]},
        introdb_fetcher=exact_intro,
        skipdb_fetcher=lambda **kwargs: ProviderFetchResult(provider=SegmentProvider.SKIPDB),
        provider_flags_override=(True, True),
    )
    assert len(no_dur.segments) == 1
    assert no_dur.segments[0].safeForAutoSeek is False


def test_segments_route_is_guest_allowlisted():
    assert ("GET", "/api/segments/{subject_id}") in security.GUEST_ALLOWED_ROUTES


def test_skipdb_omitted_outro_end_ms_defaults_to_duration_and_allows_12_min_outro():
    reset_segment_resolver_state()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "segments": {
                    "intro": None,
                    "recap": None,
                    "outro": {"start_ms": 6_480_000, "match": "exact", "adjusted": False, "confidence": 0.90},
                    "preview": None,
                }
            },
        )

    res = fetch_skipdb_segments(
        imdb_id="tt4154796",
        media_type="movie",
        season=0,
        episode=0,
        stream_duration_ms=7_200_000,  # 120m movie, 12m outro
        http_client_factory=_client_factory_from_transport(httpx.MockTransport(handler)),
    )
    assert res.hit is True
    assert len(res.markers) == 1
    assert res.markers[0].segmentType == SegmentType.OUTRO
    assert res.markers[0].startMs == 6_480_000
    assert res.markers[0].endMs == 7_200_000

    resolved = resolve_segments_for_title(
        subject_id="epic_movie_1",
        stream_duration_ms=7_200_000,
        imdb_id_override="tt4154796",
        introdb_fetcher=lambda **kwargs: ProviderFetchResult(provider=SegmentProvider.INTRODB),
        skipdb_fetcher=lambda **kwargs: res,
        provider_flags_override=(True, True),
    )
    assert len(resolved.segments) == 1
    assert resolved.segments[0].segmentType == SegmentType.OUTRO
    assert resolved.segments[0].safeForAutoSeek is True


def test_introdb_sec_fallback_post_credits_and_missing_imdb_resolution():
    reset_segment_resolver_state()

    def intro_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "intro": {"start_sec": 10.5, "end_sec": 85.0, "confidence": 0.80, "submission_count": 2},
                "post-credits": {"start_ms": 5_300_000, "end_ms": 5_350_000, "confidence": 0.90},
                "no_recap": True,
            },
        )

    fetched = fetch_introdb_segments(
        imdb_id="tt0903747",
        media_type="tv",
        season=1,
        episode=1,
        stream_duration_ms=5_400_000,
        http_client_factory=_client_factory_from_transport(httpx.MockTransport(intro_handler)),
    )
    assert any(m.segmentType == SegmentType.INTRO and m.startMs == 10_500 and m.endMs == 85_000 for m in fetched.markers)
    assert any(m.segmentType == SegmentType.POST_CREDITS for m in fetched.markers)

    # Details lack imdb_id; imdb_resolver supplies tt0903747 and SkipDB shifted disagreement still keeps IntroDB for manual pill
    def skip_shifted(**kwargs):
        return ProviderFetchResult(
            provider=SegmentProvider.SKIPDB,
            markers=[
                SegmentMarker(
                    segmentType=SegmentType.INTRO,
                    startMs=25_000,
                    endMs=99_000,
                    source=SegmentProvider.SKIPDB,
                    confidence=0.82,
                    matchType=MatchClassification.SHIFTED,
                    adjusted=True,
                )
            ],
            hit=True,
        )

    resolved = resolve_segments_for_title(
        subject_id="no_imdb_title_1",
        season=1,
        episode=1,
        stream_duration_ms=5_400_000,
        details_fetcher=lambda sid: {"subject_id": sid, "title": "Breaking Bad", "subject_type": 2, "release_date": "2008-01-20"},
        imdb_resolver=lambda **kwargs: "tt0903747",
        season_metadata_resolver=lambda sid, se, imdb: {"episodes": [{"episode": 1}]},
        introdb_fetcher=lambda **kwargs: fetched,
        skipdb_fetcher=skip_shifted,
        provider_flags_override=(True, True),
    )
    assert resolved.mappingVerified is True
    assert resolved.imdbId == "tt0903747"
    intro = next(m for m in resolved.segments if m.segmentType == SegmentType.INTRO)
    assert intro.source == SegmentProvider.INTRODB
    assert intro.safeForAutoSeek is False


def test_segments_route_calls_get_playback_markers_and_agnostic_is_manual_only(monkeypatch):
    reset_segment_resolver_state()
    marker_calls = []

    class _FakeEngine:
        def get_details(self, sid: str):
            return {
                "subject_id": sid,
                "title": "Severance",
                "subject_type": 2,
                "imdb_id": "tt11280740",
                "seasons": [{"se": 2, "maxEp": 10}],
            }

        def get_playback_markers(self, sid: str, season: int, episode: int):
            marker_calls.append((sid, season, episode))
            return {"intro_start_ms": 5_000, "intro_end_ms": 65_000}

    monkeypatch.setattr(api, "_get_engine", lambda: _FakeEngine())
    monkeypatch.setattr(security, "require_api_auth", lambda: None)

    def _agnostic_skip(**kwargs):
        return ProviderFetchResult(
            provider=SegmentProvider.SKIPDB,
            markers=[
                SegmentMarker(
                    canonicalContentId=kwargs["canonical_content_id"],
                    imdbId=kwargs["imdb_id"],
                    mediaType="tv",
                    seasonNumber=2,
                    episodeNumber=1,
                    segmentType=SegmentType.OUTRO,
                    startMs=2_700_000,
                    endMs=2_850_000,
                    source=SegmentProvider.SKIPDB,
                    confidence=0.88,
                    matchType=MatchClassification.AGNOSTIC,
                    adjusted=False,
                )
            ],
            hit=True,
        )

    import segments.resolver as seg_resolver

    monkeypatch.setattr(
        seg_resolver,
        "fetch_introdb_segments",
        lambda **kwargs: ProviderFetchResult(provider=SegmentProvider.INTRODB),
    )
    monkeypatch.setattr(seg_resolver, "fetch_skipdb_segments", _agnostic_skip)
    monkeypatch.setattr(seg_resolver, "get_segment_provider_flags", lambda: (True, True))

    client = TestClient(api.app)
    resp = client.get(
        "/api/segments/sub_sev?se=2&ep=1&duration_ms=2900000",
        headers={"X-Laterbox-Guest": "test-guest"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert marker_calls == [("sub_sev", 2, 1)]
    outro = next(m for m in body["segments"] if m["segmentType"] == "outro")
    assert outro["matchType"] == "agnostic"
    assert outro["confidence"] >= 0.75
    assert outro["safeForAutoSeek"] is False
    intro = next(m for m in body["segments"] if m["segmentType"] == "intro")
    assert intro["source"] == "moviebox"


def test_imdb_title_resolution_strips_season_suffixes_and_clear_caches_resets():
    import metadata_enrichment

    metadata_enrichment.clear_caches()
    seen_queries = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_queries.append(request.url.params.get("q"))
        return httpx.Response(
            200,
            json={
                "name": "Severance",
                "premiered": "2022-02-18",
                "externals": {"imdb": "tt11280740"},
            },
        )

    factory = _client_factory_from_transport(httpx.MockTransport(handler))
    imdb = metadata_enrichment.resolve_imdb_id_for_title(
        subject_id="mb_sev_s2",
        title="Severance S2",
        release_year=2022,
        media_type="tv",
        http_client_factory=factory,
    )
    assert imdb == "tt11280740"
    assert any(q == "Severance" for q in seen_queries)

    imdb_range = metadata_enrichment.resolve_imdb_id_for_title(
        subject_id="mb_op",
        title="One Piece S1-S5",
        release_year=2023,
        media_type="tv",
        http_client_factory=_client_factory_from_transport(
            httpx.MockTransport(
                lambda r: httpx.Response(
                    200,
                    json={"name": "One Piece", "premiered": "2023-08-31", "externals": {"imdb": "tt11737520"}},
                )
            )
        ),
    )
    assert imdb_range == "tt11737520"

    # clear_caches() must evict _imdb_title_resolve_cache too
    metadata_enrichment.clear_caches()
    assert len(metadata_enrichment._imdb_title_resolve_cache) == 0


def test_resolver_queries_introdb_and_skipdb_in_parallel():
    import threading
    import time

    reset_segment_resolver_state()
    barrier = threading.Barrier(2, timeout=2.0)
    entered = []

    def intro_sync(**kwargs):
        entered.append("introdb")
        barrier.wait()
        return ProviderFetchResult(
            provider=SegmentProvider.INTRODB,
            markers=[
                SegmentMarker(
                    segmentType=SegmentType.INTRO,
                    startMs=15_000,
                    endMs=80_000,
                    source=SegmentProvider.INTRODB,
                    confidence=0.90,
                    matchType=MatchClassification.VERIFIED,
                )
            ],
            hit=True,
        )

    def skip_sync(**kwargs):
        entered.append("skipdb")
        barrier.wait()
        return ProviderFetchResult(
            provider=SegmentProvider.SKIPDB,
            markers=[
                SegmentMarker(
                    segmentType=SegmentType.OUTRO,
                    startMs=2_200_000,
                    endMs=2_350_000,
                    source=SegmentProvider.SKIPDB,
                    confidence=0.88,
                    matchType=MatchClassification.EXACT,
                )
            ],
            hit=True,
        )

    start = time.monotonic()
    resp = resolve_segments_for_title(
        subject_id="parallel_sub",
        season=1,
        episode=1,
        stream_duration_ms=2_400_000,
        imdb_id_override="tt0944947",
        season_metadata_resolver=lambda sid, se, imdb: {"episodes": [{"episode": 1}]},
        introdb_fetcher=intro_sync,
        skipdb_fetcher=skip_sync,
        provider_flags_override=(True, True),
    )
    elapsed = time.monotonic() - start
    assert elapsed < 1.8
    assert set(entered) == {"introdb", "skipdb"}
    assert resp.providersQueried == ["introdb", "skipdb"]
    assert {m.segmentType for m in resp.segments} == {SegmentType.INTRO, SegmentType.OUTRO}



