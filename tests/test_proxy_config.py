import pytest
import proxy_config as pc

URL = "http://user:secret@proxy.example.com:8080"


def test_disabled_when_unset():
    assert pc.get_proxy_url({}) is None
    assert pc.curl_cffi_kwargs(None) == {}
    assert pc.httpx_kwargs(None) == {}
    assert pc.redacted_description(None) == {"enabled": False}


def test_enabled_kwargs():
    assert pc.get_proxy_url({pc.ENV_VAR: URL}) == URL
    assert pc.curl_cffi_kwargs(URL) == {"proxies": {"http": URL, "https": URL}}
    assert pc.httpx_kwargs(URL) == {"proxy": URL}


def test_redaction_hides_credentials():
    d = pc.redacted_description(URL)
    assert d == {"enabled": True, "scheme": "http", "host": "proxy.example.com", "port": 8080}
    assert "secret" not in str(d)


def test_invalid_scheme_rejected():
    with pytest.raises(ValueError):
        pc.get_proxy_url({pc.ENV_VAR: "ftp://x"})


def test_engine_session_uses_proxy_only_when_set(monkeypatch):
    import api
    monkeypatch.delenv(pc.ENV_VAR, raising=False)
    assert api.MovieBoxEngine().proxy_url is None
    monkeypatch.setenv(pc.ENV_VAR, URL)
    assert api.MovieBoxEngine().proxy_url == URL
