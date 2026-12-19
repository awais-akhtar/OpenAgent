"""JWT verification against supplied JSON Web Keys."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import hmac
import json
import math
from typing import Any

from openagent.infrastructure.persistence.models import decode_base64url


b64url_decode = decode_base64url
MAX_JWKS_KEYS = 1024


def b64url_json(value: str) -> dict[str, Any]:
    return json.loads(b64url_decode(value).decode("utf-8"))


def validate_jwt_with_jwks(
    token: str,
    jwks: dict[str, Any],
    *,
    issuer: str,
    audience: str,
    allow_non_expiring: bool = False,
) -> dict[str, Any]:
    try:
        token.encode("ascii")
        header_raw, payload_raw, signature_raw = token.split(".")
        header = b64url_json(header_raw)
        claims = b64url_json(payload_raw)
        signature = b64url_decode(signature_raw)
        if not isinstance(header, dict) or not isinstance(claims, dict):
            raise ValueError("JWT header and claims must be JSON objects")
    except Exception as exc:
        return {"valid": False, "reason": f"malformed_token:{exc}"}
    if not isinstance(jwks, dict):
        return {"valid": False, "reason": "malformed_jwks"}
    signing_input = f"{header_raw}.{payload_raw}".encode("ascii")
    key = find_jwk(jwks, str(header.get("kid", "")), str(header.get("alg", "")))
    if key is None:
        return {"valid": False, "reason": "key_not_found", "header": header}
    alg = str(header.get("alg", ""))
    if alg == "HS256":
        try:
            secret = (
                b64url_decode(str(key.get("k", "")))
                if key.get("k")
                else str(key.get("secret", "")).encode("utf-8")
            )
        except (ValueError, TypeError):
            return {"valid": False, "reason": "key_not_usable_for_alg"}
        # A public (RSA/EC) key must never verify an HMAC, least of all an empty one.
        if not secret or str(key.get("kty", "oct")) != "oct":
            return {
                "valid": False,
                "reason": "key_not_usable_for_alg",
                "header": header,
            }
        expected = hmac.new(secret, signing_input, hashlib.sha256).digest()
        signature_ok = hmac.compare_digest(expected, signature)
    elif alg == "RS256":
        signature_ok = verify_rs256(signing_input, signature, key)
    else:
        return {"valid": False, "reason": f"unsupported_alg:{alg}", "header": header}
    if not signature_ok:
        return {"valid": False, "reason": "signature_invalid", "header": header}
    now = int(datetime.now(timezone.utc).timestamp())
    if claims.get("iss") != issuer:
        return {"valid": False, "reason": "issuer_mismatch", "claims": claims}
    aud = claims.get("aud")
    if isinstance(aud, list):
        aud_ok = audience in aud
    else:
        aud_ok = aud == audience
    if not aud_ok:
        return {"valid": False, "reason": "audience_mismatch", "claims": claims}
    if "exp" not in claims and not allow_non_expiring:
        # A signed token that never expires would stay valid forever.
        return {"valid": False, "reason": "missing_expiry", "claims": claims}
    expiration = claims.get("exp", now + 1)
    not_before = claims.get("nbf", 0)
    try:
        expiration_number = float(expiration)
        not_before_number = float(not_before)
    except (TypeError, ValueError, OverflowError):
        return {"valid": False, "reason": "invalid_time_claim", "claims": claims}
    if (
        isinstance(expiration, bool)
        or not isinstance(expiration, (int, float))
        or not math.isfinite(expiration_number)
        or isinstance(not_before, bool)
        or not isinstance(not_before, (int, float))
        or not math.isfinite(not_before_number)
    ):
        return {"valid": False, "reason": "invalid_time_claim", "claims": claims}
    if expiration_number <= now:
        return {"valid": False, "reason": "expired", "claims": claims}
    if not_before_number > now:
        return {"valid": False, "reason": "not_before", "claims": claims}
    return {
        "valid": True,
        "header": header,
        "claims": claims,
        "key_id": key.get("kid", ""),
    }


def find_jwk(jwks: dict[str, Any], kid: str, alg: str) -> dict[str, Any] | None:
    keys = jwks.get("keys", [])
    # JWKS documents are supplied by callers and may be parsed from a request.
    # Bound linear key selection so a valid but enormous set cannot monopolize
    # request workers. Real identity providers publish far fewer signing keys.
    if not isinstance(keys, list) or len(keys) > MAX_JWKS_KEYS:
        return None
    for key in keys:
        if not isinstance(key, dict):
            continue
        if kid and key.get("kid") != kid:
            continue
        if alg and key.get("alg", alg) != alg:
            continue
        if key.get("use", "sig") != "sig":
            continue
        operations = key.get("key_ops")
        if operations is not None and (
            not isinstance(operations, list) or "verify" not in operations
        ):
            continue
        return key
    return None


def verify_rs256(signing_input: bytes, signature: bytes, jwk: dict[str, Any]) -> bool:
    if jwk.get("kty", "RSA") != "RSA":
        return False
    try:
        n = int.from_bytes(b64url_decode(str(jwk["n"])), "big")
        e = int.from_bytes(b64url_decode(str(jwk["e"])), "big")
    except Exception:
        return False
    key_len = (n.bit_length() + 7) // 8
    # A zero modulus or exponent, or a signature that is not exactly one modulus
    # long, is an invalid key or signature (RFC 8017 section 8.2.2), never an error.
    if (
        not 2048 <= n.bit_length() <= 16384
        or n % 2 == 0
        or e < 3
        or e > 0xFFFFFFFF
        or e % 2 == 0
        or len(signature) != key_len
    ):
        return False
    signature_value = int.from_bytes(signature, "big")
    if signature_value >= n:
        return False
    digest = hashlib.sha256(signing_input).digest()
    digest_info = bytes.fromhex("3031300d060960864801650304020105000420") + digest
    decoded = pow(signature_value, e, n).to_bytes(key_len, "big")
    if not decoded.startswith(b"\x00\x01"):
        return False
    try:
        separator = decoded.index(b"\x00", 2)
    except ValueError:
        return False
    padding = decoded[2:separator]
    return (
        len(padding) >= 8
        and all(byte == 0xFF for byte in padding)
        and decoded[separator + 1 :] == digest_info
    )
