"""Deterministic runtime/feature-flag helpers (never log or return env values)."""
import os

_TRUTHY = ("1", "true", "yes", "on")


def env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in _TRUTHY


def is_serverless_runtime() -> bool:
    """True on Vercel / Lambda-style runtimes. Checks several markers so a single
    missing variable does not flip production into long-lived-server behaviour."""
    return any(
        os.environ.get(k, "").strip()
        for k in ("VERCEL", "VERCEL_ENV", "VERCEL_URL", "VERCEL_REGION", "AWS_LAMBDA_FUNCTION_NAME", "LAMBDA_TASK_ROOT")
    )
