"""Constant-time webhook signature verification and replay window enforcement."""

from __future__ import annotations

import hashlib
import hmac


class SignatureError(ValueError):
    """Raised when an incoming webhook payload fails authenticity checks."""


def verify_signed_notification(
    payload_bytes: bytes,
    timestamp: int,
    provided_sig: str,
    shared_secret: str,
    current_time: int,
    max_skew_seconds: int = 300,
) -> bool:
    """Validate HMAC-SHA256 digest without timing side channels and reject stale timestamps."""
    if abs(current_time - timestamp) > max_skew_seconds:
        raise SignatureError("Notification timestamp outside allowed drift window")
    signed_blob = f"{timestamp}.".encode("utf-8") + payload_bytes
    expected_mac = hmac.new(
        shared_secret.encode("utf-8"), signed_blob, hashlib.sha256
    ).hexdigest()
    expected_header = f"sha256={expected_mac}"
    if not hmac.compare_digest(expected_header, provided_sig):
        raise SignatureError("Digest mismatch on incoming notification")
    return True
