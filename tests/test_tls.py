"""TLS / HTTPS tests (issue #41).

Runs everywhere: the keystore is a throwaway PKCS#12 generated in the test
(cryptography lib, no real secrets), uvicorn is mocked for the wiring tests.
"""
import datetime
import ssl
import types
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from ocr_service.config import Config


def _make_keystore(tmp_path, password=b"secret"):
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.hazmat.primitives.serialization import pkcs12
    from cryptography.x509.oid import NameOID
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "ocrraspi-test")])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (x509.CertificateBuilder()
            .subject_name(name).issuer_name(name)
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now)
            .not_valid_after(now + datetime.timedelta(days=1))
            .sign(key, hashes.SHA256()))
    # BestAvailableEncryption rejects empty passwords; a password-less
    # keystore (as created by openssl -passout pass:) is NoEncryption.
    if password:
        encryption = serialization.BestAvailableEncryption(password)
    else:
        encryption = serialization.NoEncryption()
    blob = pkcs12.serialize_key_and_certificates(
        name=b"ocrraspi", key=key, cert=cert, cas=None,
        encryption_algorithm=encryption)
    p = tmp_path / "test.p12"
    p.write_bytes(blob)
    return p


def _cfg(tmp_path, keystore, password="", **updates):
    cfg = Config()
    cfg.tls_enabled = True
    cfg.tls_keystore = str(keystore)
    cfg.tls_keystore_password = password
    for k, v in updates.items():
        setattr(cfg, k, v)
    return cfg


def test_tls_defaults_disabled():
    cfg = Config()
    assert cfg.tls_enabled is False
    assert cfg.tls_only is False
    assert cfg.tls_port == 8443
    assert cfg.tls_min_version == "TLSv1.2"
    assert cfg.tls_keystore == "certs/ocrraspi.p12"
    assert cfg.tls_keystore_password.get_secret_value() == ""


def test_tls_min_version_and_tls_only_validation():
    with pytest.raises(ValidationError):
        Config(tls_min_version="TLSv1.0")
    with pytest.raises(ValidationError):
        Config(tls_only=True)  # requires tls_enabled
    cfg = Config(tls_enabled=True, tls_only=True)  # valid combination
    assert cfg.tls_only is True


def test_password_env_override(monkeypatch):
    monkeypatch.setenv("OCRRASPI_TLS_KEYSTORE_PASSWORD", "env-secret")
    cfg = Config()
    assert cfg.tls_keystore_password.get_secret_value() == "env-secret"


def test_build_ssl_context_from_pkcs12(tmp_path):
    from ocr_service.tls import build_ssl_context
    ks = _make_keystore(tmp_path, b"secret")
    cfg = _cfg(tmp_path, ks, password="secret")
    ctx = build_ssl_context(cfg)
    assert isinstance(ctx, ssl.SSLContext)
    assert ctx.minimum_version == ssl.TLSVersion.TLSv1_2
    cfg13 = _cfg(tmp_path, ks, password="secret", tls_min_version="TLSv1.3")
    assert build_ssl_context(cfg13).minimum_version == ssl.TLSVersion.TLSv1_3


def test_build_ssl_context_empty_password_keystore(tmp_path):
    from ocr_service.tls import build_ssl_context
    ks = _make_keystore(tmp_path, b"")  # pkcs12 without password
    cfg = _cfg(tmp_path, ks, password="")
    assert isinstance(build_ssl_context(cfg), ssl.SSLContext)


def test_build_ssl_context_wrong_password_fails_fast(tmp_path):
    from ocr_service.tls import TlsError, build_ssl_context
    ks = _make_keystore(tmp_path, b"secret")
    cfg = _cfg(tmp_path, ks, password="wrong")
    with pytest.raises(TlsError) as exc:
        build_ssl_context(cfg)
    assert "keystore" in str(exc.value)


def test_build_ssl_context_missing_keystore_fails_fast(tmp_path):
    from ocr_service.tls import TlsError, build_ssl_context
    cfg = _cfg(tmp_path, tmp_path / "missing.p12")
    with pytest.raises(TlsError):
        build_ssl_context(cfg)


def test_serve_plain_http_when_disabled():
    from ocr_service import cli
    cfg = Config()
    with patch("uvicorn.run") as run:
        assert cli.serve(cfg, object()) == 0
    _, kwargs = run.call_args
    assert kwargs["port"] == cfg.port
    assert "ssl" not in kwargs


def test_serve_tls_only_uses_tls_port_and_ssl(tmp_path):
    from ocr_service import cli
    ks = _make_keystore(tmp_path, b"secret")
    cfg = _cfg(tmp_path, ks, password="secret", tls_only=True)
    with patch("uvicorn.run") as run:
        assert cli.serve(cfg, object()) == 0
    _, kwargs = run.call_args
    assert kwargs["port"] == cfg.tls_port
    assert isinstance(kwargs["ssl"], ssl.SSLContext)


def test_serve_dual_listener_starts_plain_thread(tmp_path):
    from ocr_service import cli
    ks = _make_keystore(tmp_path, b"secret")
    cfg = _cfg(tmp_path, ks, password="secret")  # tls_only = False
    started = []

    class FakeServer:
        def __init__(self, config):
            self.config = config

        def run(self):
            started.append(self.config.port)

    fake_uv = types.SimpleNamespace(
        run=lambda *a, **k: None,
        Config=lambda app, host, port, log_level: types.SimpleNamespace(
            port=port),
        Server=FakeServer,
    )
    with patch.dict("sys.modules", {"uvicorn": fake_uv}):
        assert cli.serve(cfg, object()) == 0
    assert cfg.port in started  # plain listener actually started


def test_main_fails_fast_on_tls_error(monkeypatch, tmp_path):
    from ocr_service import cli
    ks = _make_keystore(tmp_path, b"secret")
    cfg = _cfg(tmp_path, ks, password="wrong", tls_only=True)
    monkeypatch.setattr(cli, "load_runtime_config", lambda args: cfg)
    monkeypatch.setattr("uvicorn.run", lambda *a, **k: None)
    assert cli.main([]) == 1  # TlsError -> clear error, no HTTP fallback
