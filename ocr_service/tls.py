"""TLS/HTTPS support: local PKCS#12 keystore -> server SSLContext (issue #41).

The keystore stays PKCS#12 on disk. The SSLContext is derived in memory:
a restrictive temp PEM (0600, unencrypted) exists only for the
`load_cert_chain` call and is deleted immediately after. The keystore
password lives in the config as a SecretStr and never reaches disk or logs.

Misconfiguration fails fast at startup with `TlsError` - never a silent
plain-HTTP fallback.
"""
import logging
import os
import ssl
import tempfile
from pathlib import Path

logger = logging.getLogger(__name__)


class TlsError(RuntimeError):
    """TLS misconfiguration; message is safe to log."""


_TLS_MIN = {"TLSv1.2": ssl.TLSVersion.TLSv1_2,
            "TLSv1.3": ssl.TLSVersion.TLSv1_3}


def _keystore_password(cfg):
    pw = cfg.tls_keystore_password
    raw = pw.get_secret_value() if hasattr(pw, "get_secret_value") else str(pw)
    return raw.encode("utf-8") or None  # empty string == no password


def build_ssl_context(cfg) -> ssl.SSLContext:
    """Derive a server SSLContext from the configured PKCS#12 keystore."""
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.serialization import pkcs12

    path = Path(cfg.tls_keystore)
    if not path.is_file():
        raise TlsError(f"tls_enabled but keystore not found: {cfg.tls_keystore}")
    try:
        key, cert, cas = pkcs12.load_key_and_certificates(
            path.read_bytes(), _keystore_password(cfg))
    except Exception as exc:  # wrong password or corrupt keystore
        raise TlsError(
            f"cannot open PKCS#12 keystore {cfg.tls_keystore}: "
            f"wrong password or corrupt file ({exc.__class__.__name__})") from exc
    if key is None or cert is None:
        raise TlsError(
            f"keystore {cfg.tls_keystore} contains no private key / certificate")

    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    try:
        ctx.minimum_version = _TLS_MIN[cfg.tls_min_version]
    except KeyError:  # config validator normally prevents this
        raise TlsError(f"unsupported tls_min_version: {cfg.tls_min_version}")

    # uvicorn/load_cert_chain want PEM: cert chain first, then the key, in a
    # 0600 temp file that only outlives this function.
    cert_pem = cert.public_bytes(serialization.Encoding.PEM)
    chain = b"".join(c.public_bytes(serialization.Encoding.PEM)
                     for c in (cas or []))
    key_pem = key.private_bytes(serialization.Encoding.PEM,
                                serialization.PrivateFormat.PKCS8,
                                serialization.NoEncryption())
    fd, tmp = tempfile.mkstemp(prefix="ocrraspi-tls-", suffix=".pem")
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(cert_pem + chain + key_pem)
        ctx.load_cert_chain(tmp)
    finally:
        os.unlink(tmp)
    logger.info("TLS context ready (keystore %s, min %s)",
                cfg.tls_keystore, cfg.tls_min_version)
    return ctx
