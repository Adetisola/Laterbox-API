"""Input validation, Unicode grapheme counting, normalization, and scrypt passcode hashing."""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import unicodedata
from typing import Any, Dict, Optional

_INVITE_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]{16,64}$")
_WHITESPACE_RUN_RE = re.compile(r"\s+")

_SCRYPT_N = 16384
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_DKLEN = 32
_SCRYPT_SALT_BYTES = 16
_SCRYPT_MAXMEM = 64 * 1024 * 1024

PARTY_NAME_MIN_GRAPHEMES = 3
PARTY_NAME_MAX_GRAPHEMES = 50
ALIAS_MAX_GRAPHEMES = 24
PASSCODE_MIN_LEN = 4
PASSCODE_MAX_LEN = 32

ALLOWED_REACTION_IDS = (
    "heart",
    "laugh",
    "wow",
    "heart_eyes",
    "clap",
    "fire",
    "sob",
    "mind_blown",
    "scream",
    "thinking",
    "raised_hands",
    "thumbs_up",
    "thumbs_down",
    "cry",
    "skull",
)
_ALLOWED_REACTION_ID_SET = frozenset(ALLOWED_REACTION_IDS)


def validate_reaction_id(raw: Optional[str]) -> str:
    if not isinstance(raw, str):
        raise WatchPartyError("invalid_reaction", "Unsupported reaction identifier.", 400)
    cleaned = raw.strip()
    if not cleaned or len(cleaned) > 32 or cleaned not in _ALLOWED_REACTION_ID_SET:
        raise WatchPartyError("invalid_reaction", "Unsupported reaction identifier.", 400)
    return cleaned


class WatchPartyError(Exception):
    """Typed domain error mapped to HTTPException(detail={'code': ..., 'message': ...})."""

    def __init__(
        self,
        code: str,
        message: str,
        status_code: int = 400,
        headers: Optional[dict] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.headers = headers or None
        self.extra = extra or None


def _is_regional_indicator(ch: str) -> bool:
    cp = ord(ch)
    return 0x1F1E6 <= cp <= 0x1F1FF


def _is_skin_tone_modifier(ch: str) -> bool:
    cp = ord(ch)
    return 0x1F3FB <= cp <= 0x1F3FF


def _is_variation_selector(ch: str) -> bool:
    cp = ord(ch)
    return cp in (0xFE0E, 0xFE0F) or (0xE0100 <= cp <= 0xE01EF)


def _is_combining_mark(ch: str) -> bool:
    return unicodedata.category(ch) in ("Mn", "Mc", "Me")


def _is_extend(ch: str) -> bool:
    return _is_combining_mark(ch) or _is_variation_selector(ch) or _is_skin_tone_modifier(ch)


def count_graphemes(text: str) -> int:
    """Count user-perceived Unicode grapheme clusters.

    Handles combining marks (Mn/Mc/Me), variation selectors (FE0E/FE0F),
    ZWJ sequences (U+200D), regional indicator flag pairs (U+1F1E6..U+1F1FF),
    and Fitzpatrick skin-tone modifiers (U+1F3FB..U+1F3FF).
    """
    if not text:
        return 0
    count = 0
    ri_count = 0
    zwj_pending = False
    for ch in text:
        if ch == "\u200d":
            if count > 0:
                zwj_pending = True
            ri_count = 0
            continue
        if _is_extend(ch):
            if count == 0:
                count = 1
            zwj_pending = False
            ri_count = 0
            continue
        if zwj_pending:
            zwj_pending = False
            ri_count = 0
            continue
        if _is_regional_indicator(ch):
            if ri_count == 1:
                ri_count = 0
            else:
                count += 1
                ri_count = 1
            continue
        ri_count = 0
        count += 1
    return count


def _contains_disallowed_control_chars(text: str) -> bool:
    for ch in text:
        cat = unicodedata.category(ch)
        if cat in ("Cc", "Cs"):
            return True
        if cat == "Cf" and ch != "\u200d":
            return True
    return False


def validate_party_name(raw: Optional[str]) -> str:
    if raw is None or not isinstance(raw, str):
        raise WatchPartyError("invalid_party_name", "Party name must be between 3 and 50 characters.", 400)
    cleaned = raw.strip()
    if not cleaned:
        raise WatchPartyError("invalid_party_name", "Party name cannot be empty.", 400)
    if _contains_disallowed_control_chars(cleaned):
        raise WatchPartyError("invalid_party_name", "Party name contains unsupported control characters.", 400)
    length = count_graphemes(cleaned)
    if length < PARTY_NAME_MIN_GRAPHEMES or length > PARTY_NAME_MAX_GRAPHEMES:
        raise WatchPartyError(
            "invalid_party_name",
            f"Party name must be between {PARTY_NAME_MIN_GRAPHEMES} and {PARTY_NAME_MAX_GRAPHEMES} characters.",
            400,
        )
    return cleaned


def validate_alias(raw: Optional[str]) -> Optional[str]:
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise WatchPartyError("invalid_alias", "Display name must be a valid string.", 400)
    cleaned = raw.strip()
    if not cleaned:
        return None
    if _contains_disallowed_control_chars(cleaned):
        raise WatchPartyError("invalid_alias", "Display name contains unsupported control characters.", 400)
    if count_graphemes(cleaned) > ALIAS_MAX_GRAPHEMES:
        raise WatchPartyError(
            "invalid_alias",
            f"Display name must be {ALIAS_MAX_GRAPHEMES} characters or fewer.",
            400,
        )
    return cleaned


def normalize_alias(raw: str) -> str:
    collapsed = _WHITESPACE_RUN_RE.sub(" ", raw.strip())
    return unicodedata.normalize("NFKC", collapsed).casefold()


def validate_invite_token(raw: Optional[str]) -> bool:
    if not raw or not isinstance(raw, str):
        return False
    return bool(_INVITE_TOKEN_RE.match(raw.strip()))


def generate_invite_token() -> str:
    return secrets.token_urlsafe(16)


def validate_passcode(raw: Optional[str]) -> Optional[str]:
    if raw is None or raw == "":
        return None
    if not isinstance(raw, str):
        raise WatchPartyError("invalid_passcode_format", "Passcode must be between 4 and 32 characters.", 400)
    cleaned = raw.strip()
    if len(cleaned) < PASSCODE_MIN_LEN or len(cleaned) > PASSCODE_MAX_LEN:
        raise WatchPartyError(
            "invalid_passcode_format",
            f"Passcode must be between {PASSCODE_MIN_LEN} and {PASSCODE_MAX_LEN} characters.",
            400,
        )
    if _contains_disallowed_control_chars(cleaned):
        raise WatchPartyError("invalid_passcode_format", "Passcode contains unsupported control characters.", 400)
    return cleaned


def hash_passcode(raw: str) -> str:
    salt = secrets.token_bytes(_SCRYPT_SALT_BYTES)
    dk = hashlib.scrypt(
        raw.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        dklen=_SCRYPT_DKLEN,
        maxmem=_SCRYPT_MAXMEM,
    )
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${salt.hex()}${dk.hex()}"


def verify_passcode(raw: Optional[str], stored: Optional[str]) -> bool:
    if not raw or not stored or not isinstance(raw, str) or not isinstance(stored, str):
        return False
    parts = stored.split("$")
    if len(parts) != 6 or parts[0] != "scrypt":
        return False
    try:
        n = int(parts[1])
        r = int(parts[2])
        p = int(parts[3])
        salt = bytes.fromhex(parts[4])
        expected_dk = bytes.fromhex(parts[5])
    except ValueError:
        return False
    if n <= 0 or r <= 0 or p <= 0 or not salt or not expected_dk:
        return False
    try:
        actual_dk = hashlib.scrypt(
            raw.encode("utf-8"),
            salt=salt,
            n=n,
            r=r,
            p=p,
            dklen=len(expected_dk),
            maxmem=_SCRYPT_MAXMEM,
        )
    except ValueError:
        return False
    return hmac.compare_digest(actual_dk, expected_dk)


def validate_optional_text(raw: Optional[str], *, max_len: int = 300) -> Optional[str]:
    if raw is None:
        return None
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None
    if _contains_disallowed_control_chars(cleaned):
        return None
    return cleaned[:max_len]


def validate_optional_url(raw: Optional[str], *, max_len: int = 1024) -> Optional[str]:
    if raw is None or not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    if not cleaned or len(cleaned) > max_len:
        return None
    if not (cleaned.startswith("https://") or cleaned.startswith("http://")):
        return None
    if _contains_disallowed_control_chars(cleaned):
        return None
    return cleaned
