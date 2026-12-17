from ei.v3_models import (
    CatalogRecordV3,
    EiV3Event,
    FeedbackEventV3,
    UserUnderstandingProfileV3,
)
from ei.v3_understanding import apply_events_deterministic_v3


def test_ei_v3_models_accept_episode_and_timestamp_fields():
    ev = EiV3Event(
        eventId="evt_ep_like_1",
        signalType="EPISODE_LIKE",
        targetKey="moviebox:ted_1:s2:e6",
        seasonNumber=2,
        episodeNumber=6,
        positionMs=720_000,
        durationMs=1_980_000,
        createdAtMs=1_760_000_000_000,
        metadata={"reactionScope": "episode"},
    )
    assert ev.seasonNumber == 2
    assert ev.episodeNumber == 6
    assert ev.positionMs == 720_000
    assert ev.durationMs == 1_980_000

    fb = FeedbackEventV3(
        feedbackId="fb_ep_1",
        recommendationId="rec_1",
        mediaKey="moviebox:ted_1",
        action="explicit_like",
        seasonNumber=2,
        episodeNumber=6,
        positionMs=720_000,
        durationMs=1_980_000,
        createdAtMs=1_760_000_000_000,
    )
    assert fb.seasonNumber == 2
    assert fb.episodeNumber == 6
    assert fb.positionMs == 720_000


def test_episode_like_joins_series_catalog_and_weights_mid_playback_timestamp():
    profile = UserUnderstandingProfileV3(uid="u_test")
    series_rec = CatalogRecordV3(
        mediaKey="moviebox:ted_1",
        providerId="moviebox",
        titleId="ted_1",
        title="Ted",
        kind="TV_SERIES",
        genres=["Comedy"],
        themes=["coming_of_age"],
    )

    early_event = EiV3Event(
        eventId="evt_early_1",
        signalType="EPISODE_LIKE",
        targetKey="moviebox:ted_1:s2:e1",
        seasonNumber=2,
        episodeNumber=1,
        positionMs=30_000,
        durationMs=1_980_000,
        createdAtMs=1_760_000_000_000,
    )
    late_event = EiV3Event(
        eventId="evt_late_1",
        signalType="EPISODE_LIKE",
        targetKey="moviebox:ted_1:s2:e6",
        seasonNumber=2,
        episodeNumber=6,
        positionMs=900_000,
        durationMs=1_980_000,
        createdAtMs=1_760_000_001_000,
    )

    early_profile = apply_events_deterministic_v3(
        profile=profile,
        events=[early_event],
        catalog_by_key={"moviebox:ted_1": series_rec},
        now_ms=1_760_000_005_000,
    )
    late_profile = apply_events_deterministic_v3(
        profile=profile,
        events=[late_event],
        catalog_by_key={"moviebox:ted_1": series_rec},
        now_ms=1_760_000_005_000,
    )

    assert early_profile.explicitPreferences.get("comedy", 0.0) > 0.0
    assert early_profile.longTermInterests.get("comedy", 0.0) > 0.0
    assert late_profile.explicitPreferences.get("comedy", 0.0) > early_profile.explicitPreferences.get("comedy", 0.0)
    assert late_profile.longTermInterests.get("comedy", 0.0) > early_profile.longTermInterests.get("comedy", 0.0)

    dislike_event = EiV3Event(
        eventId="evt_ep_dislike_1",
        signalType="EPISODE_DISLIKE",
        targetKey="moviebox:ted_1:s2:e3",
        seasonNumber=2,
        episodeNumber=3,
        positionMs=600_000,
        durationMs=1_980_000,
        createdAtMs=1_760_000_002_000,
    )
    disliked_profile = apply_events_deterministic_v3(
        profile=profile,
        events=[dislike_event],
        catalog_by_key={"moviebox:ted_1": series_rec},
        now_ms=1_760_000_005_000,
    )
    assert "episode:moviebox:ted_1:s2:e3" in disliked_profile.negativePreferences
    assert "title:moviebox:ted_1" not in disliked_profile.negativePreferences
