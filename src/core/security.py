"""Privacy and input-safety utilities (HMAC-SHA256 pseudonymisation & filename allowlist)."""

from __future__ import annotations

import hashlib
import hmac
import re
from pathlib import Path

from src.core.errors import InvalidRequestError

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

ALLOWED_ARTIFACTS: frozenset[str] = frozenset(
    {
        "tradeoff_curve.png",
        "subject_skew.png",
        "tradeoff_results.csv",
        "tradeoff_results.json",
    }
)


def hash_patron_token(patron_token: str, salt: str) -> str:
    """Return a deterministic 64-char lowercase HMAC-SHA256 digest for a patron token."""
    cleaned = patron_token.strip()
    if not cleaned:
        raise InvalidRequestError("Patron token must not be empty.")
    return hmac.new(
        salt.encode("utf-8"),
        cleaned.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def resolve_user_hash(
    user_hash: str | None,
    patron_token: str | None,
    salt: str,
) -> str:
    """Accept either a pre-hashed 64-hex digest or a raw token hashed immediately."""
    if user_hash is not None and user_hash.strip():
        candidate = user_hash.strip().lower()
        if not _HEX64_RE.match(candidate):
            raise InvalidRequestError(
                "user_hash must be a 64-character lowercase hexadecimal HMAC-SHA256 digest."
            )
        return candidate
    if patron_token is not None and patron_token.strip():
        return hash_patron_token(patron_token, salt)
    raise InvalidRequestError("Either user_hash or patron_token must be provided.")


def safe_artifact_path(artifacts_dir: Path, filename: str) -> Path:
    """Resolve an evaluation artifact strictly against an explicit allowlist."""
    if filename not in ALLOWED_ARTIFACTS or "/" in filename or "\\" in filename or ".." in filename:
        raise InvalidRequestError(
            "Requested artifact filename is not allowed.",
            details={"allowed": sorted(ALLOWED_ARTIFACTS)},
        )
    base = artifacts_dir.resolve()
    target = (base / filename).resolve()
    if target.parent != base:
        raise InvalidRequestError("Invalid artifact path.")
    return target
