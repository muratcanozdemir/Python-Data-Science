import hashlib
import io
import ssl

import pytest

from pyds.core import data


def test_fetch_downloads_once_and_checks_the_checksum(tmp_path, monkeypatch):
    body = b"published bytes"
    calls = []

    def opener(url, context=None):
        calls.append((url, context))
        return io.BytesIO(body)

    monkeypatch.setattr(data.urllib.request, "urlopen", opener)
    md5 = hashlib.md5(body).hexdigest()
    path = data.fetch("https://example.org/file", tmp_path / "file", md5)
    assert path.read_bytes() == body and len(calls) == 1 and not (tmp_path / "file.part").exists()
    data.fetch("https://example.org/file", tmp_path / "file", md5)
    assert len(calls) == 1  # kept, not fetched again


def test_fetch_refuses_a_file_that_is_not_the_published_one(tmp_path, monkeypatch):
    monkeypatch.setattr(data.urllib.request, "urlopen", lambda url, context=None: io.BytesIO(b"something else"))
    with pytest.raises(ValueError, match="not the published file"):
        data.fetch("https://example.org/file", tmp_path / "file", hashlib.md5(b"published").hexdigest())


def test_the_tls_context_still_verifies_certificates():
    context = data.tls_context()
    assert context is None or (context.verify_mode == ssl.CERT_REQUIRED and context.check_hostname)
