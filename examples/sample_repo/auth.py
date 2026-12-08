"""Authentication and password verification helpers."""

from __future__ import annotations

import hashlib
import hmac
import time


class TokenExpiredError(Exception):
    """Raised when an authentication token has passed its expiry timestamp."""


class PasswordHasher:
    """Salted SHA-256 password hashing utility."""

    def __init__(self, salt: str) -> None:
        self.salt = salt

    def hash_password(self, plain_text: str) -> str:
        """Compute deterministic salted digest for a password."""
        payload = f"{self.salt}:{plain_text}".encode()
        return hashlib.sha256(payload).hexdigest()

    def verify_password(self, plain_text: str, expected_hash: str) -> bool:
        """Compare candidate password against stored hash in constant time."""
        candidate = self.hash_password(plain_text)
        return hmac.compare_digest(candidate, expected_hash)


def verify_token(token_timestamp: float, ttl_seconds: float) -> bool:
    """Validate whether a token issued at token_timestamp is still active."""
    if time.time() - token_timestamp > ttl_seconds:
        raise TokenExpiredError("Session token has expired.")
    return True
