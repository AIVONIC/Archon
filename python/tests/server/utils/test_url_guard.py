"""The outbound URL guard: what may be fetched on behalf of a user."""

import socket
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from src.server.utils import url_guard
from src.server.utils.url_guard import (
    UnsafeUrlError,
    check_public_url,
    filter_public_urls,
    guarded_get,
    is_public_ip,
    redirected_to_unsafe,
)

PUBLIC = "93.184.216.34"


def resolves_to(*ips):
    def fake(host, port, type=0):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port)) for ip in ips]
    return patch("socket.getaddrinfo", side_effect=fake)


@pytest.mark.parametrize("ip", [
    "127.0.0.1", "10.1.2.3", "172.17.0.1", "172.19.0.1", "192.168.1.1", "169.254.169.254",
    "100.64.0.1", "100.84.124.32", "0.0.0.0", "::1", "fe80::1", "fc00::1", "::ffff:127.0.0.1",
    "::ffff:10.0.0.1", "224.0.0.1", "not-an-ip",
])
def test_non_public_addresses_are_refused(ip):
    assert is_public_ip(ip) is False


@pytest.mark.parametrize("ip", [PUBLIC, "8.8.8.8", "2606:4700:4700::1111", "::ffff:8.8.8.8"])
def test_public_addresses_are_allowed(ip):
    assert is_public_ip(ip) is True


def test_public_url_passes():
    with resolves_to(PUBLIC):
        check_public_url("https://example.com/docs")


@pytest.mark.parametrize("url", [
    "file:///etc/passwd", "ftp://example.com/", "javascript:alert(1)", "https://",
    "http://user:pw@example.com/", "http://example.com:8181/", "http://example.com:22/",
])
def test_bad_scheme_login_or_port_is_refused(url):
    with resolves_to(PUBLIC):
        with pytest.raises(UnsafeUrlError):
            check_public_url(url)


def test_name_that_resolves_to_a_private_address_is_refused():
    with resolves_to("10.0.0.5"):
        with pytest.raises(UnsafeUrlError):
            check_public_url("https://internal.example.com/")


def test_one_private_record_among_public_ones_refuses_the_name():
    with resolves_to(PUBLIC, "127.0.0.1"):
        with pytest.raises(UnsafeUrlError):
            check_public_url("https://mixed.example.com/")


def test_unresolvable_name_is_refused():
    with patch("socket.getaddrinfo", side_effect=socket.gaierror):
        with pytest.raises(UnsafeUrlError):
            check_public_url("https://nope.invalid/")


@pytest.mark.asyncio
async def test_filter_keeps_order_and_reports_refused():
    def fake(host, port, type=0):
        ip = "127.0.0.1" if host == "bad.test" else PUBLIC
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port))]
    with patch("socket.getaddrinfo", side_effect=fake):
        ok, refused = await filter_public_urls(["https://a.test/", "https://bad.test/", "https://b.test/"])
    assert ok == ["https://a.test/", "https://b.test/"]
    assert refused == ["https://bad.test/"]


def test_redirected_result_to_a_private_address_is_detected():
    with resolves_to("10.0.0.5"):
        assert redirected_to_unsafe(SimpleNamespace(redirected_url="https://intranet.example.com/")) is True
    with resolves_to(PUBLIC):
        assert redirected_to_unsafe(SimpleNamespace(redirected_url="https://example.com/x")) is False
    assert redirected_to_unsafe(SimpleNamespace(redirected_url=None)) is False
    assert redirected_to_unsafe(SimpleNamespace()) is False


def _resp(status, location=None):
    r = Mock()
    r.is_redirect = location is not None
    r.status_code = status
    r.headers = {"Location": location} if location else {}
    return r


def test_guarded_get_refuses_a_redirect_into_the_private_network():
    def fake(host, port, type=0):
        ip = "127.0.0.1" if host == "internal.test" else PUBLIC
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port))]
    hops = [_resp(302, "http://internal.test/admin")]
    with patch("socket.getaddrinfo", side_effect=fake), patch.object(url_guard.requests, "get", side_effect=hops) as g:
        with pytest.raises(UnsafeUrlError):
            guarded_get("https://public.test/start", timeout=5)
    assert g.call_count == 1  # the internal hop was never requested


def test_guarded_get_follows_a_public_redirect_and_never_lets_requests_redirect():
    hops = [_resp(301, "/final"), _resp(200)]
    with resolves_to(PUBLIC), patch.object(url_guard.requests, "get", side_effect=hops) as g:
        resp = guarded_get("https://public.test/start", timeout=5)
    assert resp.status_code == 200
    assert [c.args[0] for c in g.call_args_list] == ["https://public.test/start", "https://public.test/final"]
    assert all(c.kwargs["allow_redirects"] is False for c in g.call_args_list)


def test_guarded_get_stops_after_too_many_redirects():
    hops = [_resp(302, "/again") for _ in range(20)]
    with resolves_to(PUBLIC), patch.object(url_guard.requests, "get", side_effect=hops):
        with pytest.raises(UnsafeUrlError):
            guarded_get("https://public.test/loop")
