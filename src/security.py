"""Fernet symmetric encryption for feedback text at rest."""

from __future__ import annotations

from cryptography.fernet import Fernet


def encrypt_text(plain: str, fernet_key: str) -> bytes:
    """Encrypt UTF-8 text; returns token bytes."""
    f = Fernet(fernet_key.encode() if isinstance(fernet_key, str) else fernet_key)
    return f.encrypt(plain.encode("utf-8"))


def decrypt_text(token: bytes, fernet_key: str) -> str:
    """Decrypt token to UTF-8 string."""
    f = Fernet(fernet_key.encode() if isinstance(fernet_key, str) else fernet_key)
    return f.decrypt(token).decode("utf-8")
