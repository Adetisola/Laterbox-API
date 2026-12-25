"""FastAPI routes for Laterbox AI foundation: capability manifest sync, health, title generation, and chat."""

from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

import security
from ai import capability_manifest, digest_transcribe, orchestrator, titles, voice_policy
from config import service as config_service
from gateway import GatewayError, GatewayErrorKind, get_model_gateway

router = APIRouter(prefix="/ai/v1", tags=["ai"])


class TitleGenerateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    firstUserMessage: str = Field(min_length=1, max_length=2000)
    firstAssistantReply: Optional[str] = Field(default=None, max_length=4000)
    currentTitle: Optional[str] = Field(default=None, max_length=120)


@router.get("/health")
def get_ai_health():
    manifest = capability_manifest.get_default_manifest()
    gw = get_model_gateway()
    metrics = gw.get_metrics_snapshot()
    return {
        "status": "ok",
        "geminiConfigured": bool(titles.get_gemini_api_key()),
        "gatewayPaused": bool(metrics.get("globalPaused", False)),
        "voicePolicyVersion": voice_policy.VOICE_POLICY_VERSION,
        "manifestVersion": manifest.manifestVersion,
        "manifestRevision": manifest.manifestRevision,
        "manifestHash": manifest.manifestHash,
    }


@router.get("/capabilities/manifest", dependencies=[Depends(security.require_api_auth)])
def get_capability_manifest(
    clientHash: Optional[str] = Query(default=None, max_length=128),
    clientVersion: Optional[int] = Query(default=None, ge=1),
):
    manifest = capability_manifest.get_default_manifest()
    clean_hash = (clientHash or "").strip()
    in_sync = (
        capability_manifest.is_manifest_hash_synced(
            clean_hash,
            client_manifest_version=clientVersion,
            allow_v2_without_version=True,
        )
        if clean_hash
        else None
    )
    return {
        "manifestVersion": manifest.manifestVersion,
        "manifestRevision": manifest.manifestRevision,
        "manifestHash": manifest.manifestHash,
        "clientInSync": in_sync,
        "items": [item.model_dump(mode="json") for item in manifest.items],
    }


@router.post("/capabilities/evaluate", dependencies=[Depends(security.require_api_auth)])
def evaluate_runtime_capabilities(
    snapshot: capability_manifest.RuntimeCapabilitySnapshot,
):
    remote_cfg = None
    try:
        published = config_service.get_published_policy_cached()
        remote_cfg = published.config
    except Exception:
        remote_cfg = None
    return capability_manifest.evaluate_capabilities(
        runtime=snapshot,
        remote_config=remote_cfg,
    )


@router.post("/titles/generate", dependencies=[Depends(security.require_api_auth)])
def post_generate_title(body: TitleGenerateRequest):
    title, source = titles.generate_conversation_title(
        first_user_message=body.firstUserMessage,
        first_assistant_reply=body.firstAssistantReply,
        current_title=body.currentTitle,
    )
    return {"title": title, "source": source}


@router.post("/digest", dependencies=[Depends(security.require_api_auth)])
async def post_generate_digest(request: Request, body: digest_transcribe.DigestRequest):
    identity = security.resolve_ei_identity(request)
    return await digest_transcribe.generate_digest_copy(body, install_key=identity.scope_key)


@router.post("/transcribe", dependencies=[Depends(security.require_api_auth)])
async def post_transcribe_audio(request: Request, body: digest_transcribe.TranscribeRequest):
    identity = security.resolve_ei_identity(request)
    try:
        return await digest_transcribe.transcribe_speech_audio(body, rate_limit_key=identity.scope_key)
    except GatewayError as exc:
        if exc.kind == GatewayErrorKind.NOT_CONFIGURED:
            raise HTTPException(status_code=503, detail={"code": "AI_NOT_CONFIGURED", "message": exc.message}) from exc
        if exc.kind == GatewayErrorKind.RATE_LIMITED or exc.kind == GatewayErrorKind.QUOTA_EXHAUSTED:
            raise HTTPException(status_code=429, detail={"code": exc.kind.value, "message": exc.message}) from exc
        if exc.kind == GatewayErrorKind.INVALID_REQUEST:
            raise HTTPException(status_code=400, detail={"code": exc.kind.value, "message": exc.message}) from exc
        raise HTTPException(status_code=502, detail={"code": exc.kind.value, "message": exc.message}) from exc


@router.post("/chat/stream", dependencies=[Depends(security.require_api_auth)])
async def post_chat_stream(request: Request, body: orchestrator.ChatStreamRequest):
    identity = security.resolve_ei_identity(request)
    return StreamingResponse(
        orchestrator.stream_chat_events(body, scope_key=identity.scope_key),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/chat/action-result", dependencies=[Depends(security.require_api_auth)])
def post_chat_action_result(request: Request, body: orchestrator.ActionResultReport):
    identity = security.resolve_ei_identity(request)
    return orchestrator.record_action_result(body, scope_key=identity.scope_key)


@router.post("/chat/summarize", dependencies=[Depends(security.require_api_auth)])
async def post_chat_summarize(request: Request, body: orchestrator.SummarizeThreadRequest):
    identity = security.resolve_ei_identity(request)
    return await orchestrator.summarize_conversation(body, scope_key=identity.scope_key)

