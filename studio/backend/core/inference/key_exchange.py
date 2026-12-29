# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""RSA-OAEP wraps a per-request AES-256-GCM key; the keypair lives only in memory, new per start."""

from __future__ import annotations

import base64
import hashlib
import logging
import threading
from typing import TYPE_CHECKING

from utils import native_parts
from utils.encryption_support import EncryptionUnavailable, require_encryption

if TYPE_CHECKING:
    from cryptography.hazmat.primitives.asymmetric import rsa

logger = logging.getLogger(__name__)

_ENVELOPE_VERSION = "v1"
_ENVELOPE_PARTS = 4
_ENVELOPE_AAD = b"unsloth-studio-provider-key-v1"

_private_key: rsa.RSAPrivateKey | None = None
_public_key_pem: str | None = None
_public_key_fingerprint: str | None = None
_waits_for_encryption = False
_late_key_lock = threading.Lock()


def _compute_fingerprint(pem: str) -> str:
    return hashlib.sha256(pem.encode("utf-8")).hexdigest()[:16]


def _generate_private_key() -> rsa.RSAPrivateKey:
    require_encryption()
    from cryptography.hazmat.primitives.asymmetric import rsa
    return rsa.generate_private_key(
        public_exponent = 65537,
        key_size = 2048,
    )


def start_key_pair():
    """The returned step must be called: it joins the thread, re-raises and installs the key."""
    global _waits_for_encryption
    if native_parts.on_first_use:
        _waits_for_encryption = True
        return lambda: None
    result = {}

    def _generate():
        try:
            result["key"] = _generate_private_key()
        except BaseException as exc:  # noqa: BLE001 -- re-raised by the install step
            result["error"] = exc

    thread = threading.Thread(target = _generate, name = "rsa-keygen", daemon = True)
    thread.start()

    def install() -> None:
        global _waits_for_encryption
        thread.join()
        if isinstance(result.get("error"), EncryptionUnavailable):
            _waits_for_encryption = True
            return
        if "error" in result:
            raise result["error"]
        init_key_pair(result["key"])

    return install


def init_key_pair(private_key: rsa.RSAPrivateKey | None = None) -> None:
    global _private_key, _public_key_pem, _public_key_fingerprint, _waits_for_encryption
    require_encryption()
    from cryptography.hazmat.primitives import serialization

    if private_key is None:
        private_key = _generate_private_key()
    if _private_key is not None:
        logger.warning(
            "init_key_pair called again — replacing existing RSA keypair "
            "(previous fingerprint=%s). Any frontend that cached the old "
            "public key will start hitting decryption failures.",
            _public_key_fingerprint,
        )
    _private_key = private_key
    _public_key_pem = (
        _private_key.public_key()
        .public_bytes(
            serialization.Encoding.PEM,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        .decode("utf-8")
    )
    _public_key_fingerprint = _compute_fingerprint(_public_key_pem)
    _waits_for_encryption = False
    logger.info(
        "RSA key pair generated for API key encryption (fingerprint=%s)",
        _public_key_fingerprint,
    )


def _start_late() -> None:
    if _waits_for_encryption:
        with _late_key_lock:
            if _waits_for_encryption:
                init_key_pair()


def get_public_key_fingerprint() -> str | None:
    return _public_key_fingerprint


def get_public_key_pem() -> str:
    _start_late()
    if _public_key_pem is None:
        raise RuntimeError("Key pair not initialized. Call init_key_pair() first.")
    return _public_key_pem


def _unwrap_oaep(ciphertext: bytes, *, what: str) -> bytes:
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import padding
    try:
        return _private_key.decrypt(
            ciphertext,
            padding.OAEP(
                mgf = padding.MGF1(algorithm = hashes.SHA256()),
                algorithm = hashes.SHA256(),
                label = None,
            ),
        )
    except Exception as exc:
        # Log key state to tell a key mismatch from a padding error.
        logger.warning(
            "decrypt_api_key: RSA decrypt failed (%s, ciphertext_len=%d, expected=256, "
            "fingerprint=%s, exc=%s): %s",
            what,
            len(ciphertext),
            _public_key_fingerprint,
            type(exc).__name__,
            exc,
        )
        raise


def _b64decode_part(value: str, *, what: str, validate: bool) -> bytes:
    try:
        return base64.b64decode(value, validate = validate)
    except Exception as exc:
        logger.warning(
            "decrypt_api_key: base64 decode failed (%s, input_len=%d, fingerprint=%s): %s: %s",
            what,
            len(value),
            _public_key_fingerprint,
            type(exc).__name__,
            exc,
        )
        raise


def decrypt_api_key(encrypted_b64: str) -> str:
    """Accepts the v1. envelope or a bare legacy RSA-OAEP ciphertext; base64 never contains a dot."""
    _start_late()
    if _private_key is None:
        raise RuntimeError("Key pair not initialized. Call init_key_pair() first.")

    if "." in encrypted_b64:
        parts = encrypted_b64.split(".")
        if parts[0] != _ENVELOPE_VERSION or len(parts) != _ENVELOPE_PARTS:
            logger.warning(
                "decrypt_api_key: malformed envelope (version=%r, parts=%d, expected %r/%d, "
                "fingerprint=%s)",
                parts[0][:8],
                len(parts),
                _ENVELOPE_VERSION,
                _ENVELOPE_PARTS,
                _public_key_fingerprint,
            )
            raise ValueError("Unsupported encrypted API key envelope.")
        wrapped_key = _b64decode_part(parts[1], what = "wrapped_key", validate = True)
        nonce = _b64decode_part(parts[2], what = "nonce", validate = True)
        ciphertext = _b64decode_part(parts[3], what = "ciphertext", validate = True)
        aes_key = _unwrap_oaep(wrapped_key, what = "wrapped_key")
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        try:
            plaintext = AESGCM(aes_key).decrypt(nonce, ciphertext, _ENVELOPE_AAD)
        except Exception as exc:
            logger.warning(
                "decrypt_api_key: AES-GCM decrypt failed (nonce_len=%d, ciphertext_len=%d, "
                "fingerprint=%s, exc=%s): %s",
                len(nonce),
                len(ciphertext),
                _public_key_fingerprint,
                type(exc).__name__,
                exc,
            )
            raise
    else:
        # Lenient as this path was before the envelope: tightening it could reject a working key.
        legacy_ciphertext = _b64decode_part(encrypted_b64, what = "legacy", validate = False)
        plaintext = _unwrap_oaep(legacy_ciphertext, what = "legacy")

    return plaintext.decode("utf-8")
