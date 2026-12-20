"""Outbound URL guard for everything that fetches an address a user supplied.

A crawl runs on this server, so a user-supplied address must not be able to reach the host
itself, the Docker network, the tailnet or a cloud metadata address. An address is allowed
only when the name resolves to public addresses on every record, on port 80 or 443, without
credentials in the URL. ``ipaddress.is_global`` is False for private, loopback, link-local,
CGNAT (the tailnet range) and reserved ranges; multicast is refused explicitly because
``is_global`` accepts it.

What this cannot see: the browser resolves the name again when it loads the page, so a name
that changes its answer between this check and the fetch (DNS rebinding) is not caught here,
and a browser follows redirects on its own. Callers therefore also check where the page
ended up (``redirected_to_unsafe``) and discard content that came from a non-public address.
"""

import asyncio
import ipaddress
import socket
from urllib.parse import urljoin, urlsplit

import requests

from ..config.logfire_config import get_logger

logger = get_logger(__name__)

ALLOWED_PORTS = (None, 80, 443)
MAX_REDIRECTS = 5


class UnsafeUrlError(ValueError):
    """The address may not be fetched. The message is safe to show to the user."""


def is_public_ip(ip_str: str) -> bool:
    """True only for a globally routable address (IPv4-mapped IPv6 is unwrapped first)."""
    try:
        ip = ipaddress.ip_address(ip_str.split("%")[0])
    except ValueError:
        return False
    mapped = getattr(ip, "ipv4_mapped", None)
    if mapped is not None:
        ip = mapped
    return ip.is_global and not ip.is_multicast


def check_public_url(url: str) -> None:
    """Raise UnsafeUrlError unless every address the URL resolves to is public."""
    try:
        parts = urlsplit(url)
        host = parts.hostname
        port = parts.port
    except ValueError as e:
        raise UnsafeUrlError(f"Not a valid web address: {url[:200]}") from e
    if parts.scheme not in ("http", "https") or not host:
        raise UnsafeUrlError("Only http:// and https:// addresses can be fetched.")
    if parts.username or parts.password:
        raise UnsafeUrlError("Addresses with a login in them cannot be fetched.")
    if port not in ALLOWED_PORTS:
        raise UnsafeUrlError(f"Port {port} cannot be fetched; only 80 and 443 are allowed.")
    default_port = 443 if parts.scheme == "https" else 80
    try:
        infos = socket.getaddrinfo(host, port or default_port, type=socket.SOCK_STREAM)
    except (socket.gaierror, UnicodeError) as e:
        raise UnsafeUrlError(f"The address {host} could not be found.") from e
    if not infos:
        raise UnsafeUrlError(f"The address {host} could not be found.")
    for info in infos:
        ip_str = info[4][0]
        if not is_public_ip(ip_str):
            logger.warning(f"Refused non-public target | host={host} resolved={ip_str}")
            raise UnsafeUrlError(f"{host} is not a public website, so it cannot be fetched.")


def is_public_url(url: str) -> bool:
    try:
        check_public_url(url)
        return True
    except UnsafeUrlError:
        return False


async def acheck_public_url(url: str) -> None:
    """check_public_url without blocking the event loop on DNS."""
    await asyncio.to_thread(check_public_url, url)


async def filter_public_urls(urls: list[str]) -> tuple[list[str], list[str]]:
    """Split urls into (public, refused), keeping order. Refusals are logged by the check."""
    results = await asyncio.gather(*(asyncio.to_thread(is_public_url, u) for u in urls))
    public = [u for u, ok in zip(urls, results, strict=True) if ok]
    refused = [u for u, ok in zip(urls, results, strict=True) if not ok]
    return public, refused


def redirected_to_unsafe(result) -> bool:
    """True when a crawler result ended on an address that is not public.

    The page was already loaded, so the caller discards the content; nothing from a
    non-public address is stored or returned.
    """
    final = getattr(result, "redirected_url", None)
    if not final or not isinstance(final, str):
        return False
    return not is_public_url(final)


def guarded_get(url: str, **kwargs) -> requests.Response:
    """requests.get that checks the address and every redirect hop before connecting."""
    kwargs.pop("allow_redirects", None)
    current = url
    for _ in range(MAX_REDIRECTS + 1):
        check_public_url(current)
        resp = requests.get(current, allow_redirects=False, **kwargs)
        if not resp.is_redirect:
            return resp
        location = resp.headers.get("Location")
        resp.close()
        if not location:
            raise UnsafeUrlError(f"Redirect without a location from {current[:200]}")
        current = urljoin(current, location)
    raise UnsafeUrlError(f"Too many redirects starting at {url[:200]}")
