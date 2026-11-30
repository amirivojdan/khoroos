"""Keep other websites from driving the local server.

The web interface has no login: it trusts whoever can reach it. On its own, that would let
any page open in the user's browser drive it too. Such a page can submit an ordinary form to
``http://127.0.0.1:8000/api/jobs``, which starts an analysis of any file and writes clips to
any directory, without being able to read the reply. Through DNS rebinding — a hostile name
that resolves to 127.0.0.1 — it could read replies as well, such as directory listings.

:class:`RequestGuard` refuses both:

* a request whose ``Host`` is not a name the server answers to. While the server listens on
  a loopback address that means ``localhost``, ``127.0.0.1`` and ``::1``, which a rebound
  hostile name is not. Listening on every interface (``0.0.0.0``) accepts any name, because
  the server cannot know its network names; ``Settings.allowed_hosts`` lists them instead.
* a request that changes something (``POST``, ``PUT``, ``PATCH``, ``DELETE``) sent from
  another site. Browsers mark such requests with ``Origin`` and ``Sec-Fetch-Site``; scripts
  and ``curl`` send neither and are let through, since they are not driven by a web page.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from urllib.parse import urlsplit

from khoroos.config import Settings

LOOPBACK_NAMES = frozenset({"localhost", "127.0.0.1", "::1"})
_EVERY_INTERFACE = frozenset({"0.0.0.0", "::", ""})
_UNSAFE_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})


def allowed_hosts(settings: Settings) -> frozenset[str] | None:
    """Host names the server answers to, or None for any name."""
    if "*" in settings.allowed_hosts:
        return None
    named = {name.strip().lower() for name in settings.allowed_hosts if name.strip()}
    bind = settings.host.strip().strip("[]").lower()
    if bind in _EVERY_INTERFACE and not named:
        return None
    return LOOPBACK_NAMES | named | ({bind} - _EVERY_INTERFACE)


def _hostname(netloc: str) -> str | None:
    try:
        name = urlsplit(f"//{netloc}").hostname
    except ValueError:
        return None
    return name.lower() if name else None


class RequestGuard:
    """ASGI middleware refusing requests from other sites; see the module docstring."""

    def __init__(self, app, hosts: Iterable[str] | None, trusted_origins: Iterable[str] = ()):
        self.app = app
        self.hosts = None if hosts is None else frozenset(hosts)
        #: Origin host names accepted whatever the ``Host`` header says, for a reverse proxy
        #: that does not pass the browser's ``Host`` on.
        self.trusted_origins = frozenset(name.lower() for name in trusted_origins)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = {
            key.decode("latin-1"): value.decode("latin-1") for key, value in scope["headers"]
        }
        host = headers.get("host", "").lower()
        if self.hosts is not None and _hostname(host) not in self.hosts:
            await _refuse(send, "This server does not answer to that host name.")
            return
        if scope["method"] in _UNSAFE_METHODS and not self._same_site(headers, host):
            await _refuse(send, "Requests from other websites are not accepted.")
            return
        await self.app(scope, receive, send)

    def _same_site(self, headers: dict[str, str], host: str) -> bool:
        if headers.get("sec-fetch-site") == "cross-site":
            return False
        origin = headers.get("origin")
        if origin is None:
            return True
        # Sandboxed frames and local files send "null"; neither is this server's page.
        if origin == "null":
            return False
        netloc = urlsplit(origin).netloc.lower()
        return netloc == host or _hostname(netloc) in self.trusted_origins


async def _refuse(send, message: str) -> None:
    body = json.dumps({"detail": message}).encode()
    await send(
        {
            "type": "http.response.start",
            "status": 403,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})
