"""Normalized Pydantic models for media playback segment timestamps."""

from __future__ import annotations

from enum import Enum
from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class SegmentType(str, Enum):
    INTRO = "intro"
    RECAP = "recap"
    OUTRO = "outro"
    POST_CREDITS = "post_credits"
    PREVIEW = "preview"


class SegmentProvider(str, Enum):
    INTRODB = "introdb"
    SKIPDB = "skipdb"
    MOVIEBOX = "moviebox"


class MatchClassification(str, Enum):
    EXACT = "exact"
    SHIFTED = "shifted"
    AGNOSTIC = "agnostic"
    OUT_OF_RANGE = "out_of_range"
    VERIFIED = "verified"


class SegmentMarker(BaseModel):
    canonicalContentId: Optional[str] = None
    imdbId: Optional[str] = None
    mediaType: Literal["movie", "tv"] = "tv"
    seasonNumber: Optional[int] = None
    episodeNumber: Optional[int] = None
    segmentType: SegmentType
    startMs: int = Field(ge=0)
    endMs: int = Field(gt=0)
    source: SegmentProvider
    confidence: float = Field(ge=0.0, le=1.0)
    matchType: MatchClassification = MatchClassification.AGNOSTIC
    adjusted: bool = False
    streamDurationMs: Optional[int] = Field(default=None, ge=0)
    updatedAt: Optional[str] = None
    safeForAutoSeek: bool = False


class ProviderAttribution(BaseModel):
    provider: SegmentProvider
    providerName: str
    attributionText: str
    licenseId: str
    licenseUrl: Optional[str] = None
    sourceUrl: Optional[str] = None


class SegmentsResponse(BaseModel):
    subjectId: str
    canonicalContentId: Optional[str] = None
    imdbId: Optional[str] = None
    mediaType: Literal["movie", "tv"] = "tv"
    seasonNumber: Optional[int] = None
    episodeNumber: Optional[int] = None
    streamDurationMs: Optional[int] = None
    mappingVerified: bool = False
    mappingReason: Optional[str] = None
    segments: List[SegmentMarker] = Field(default_factory=list)
    confirmedAbsent: List[SegmentType] = Field(default_factory=list)
    providersQueried: List[str] = Field(default_factory=list)
    attribution: List[str] = Field(default_factory=list)
    providerAttributions: List[ProviderAttribution] = Field(default_factory=list)
    cached: bool = False
