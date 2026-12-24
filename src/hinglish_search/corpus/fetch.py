"""A polite HTTP client for collecting documents.

Rules it enforces, because these are public-service sites:

* One request at a time per host, with a delay between them.
* Every response is cached on disk, so rebuilding the corpus or fixing a parser
  never hits the site again.
* It identifies itself honestly instead of pretending to be a browser.
* ``robots_allows`` lets an adapter check robots.txt before it collects.
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.robotparser
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Self
from urllib.parse import urlsplit

import httpx

from hinglish_search.paths import CACHE_DIR

USER_AGENT = "HinglishSearchCorpus/0.1 (open research dataset; polite, cached, low volume)"
DEFAULT_DELAY_SECONDS = 2.0
MAX_ATTEMPTS = 4


class FetchError(RuntimeError):
    """A URL could not be fetched after retrying."""


@dataclass(frozen=True)
class Page:
    url: str
    status: int
    content: bytes
    content_type: str
    fetched_at: str
    from_cache: bool

    @property
    def text(self) -> str:
        return self.content.decode("utf-8", errors="replace")


class PoliteClient:
    def __init__(
        self,
        cache_dir: Path = CACHE_DIR / "http",
        delay_seconds: float = DEFAULT_DELAY_SECONDS,
        timeout_seconds: float = 45.0,
        transport: httpx.BaseTransport | None = None,
        sleep=time.sleep,
    ) -> None:
        self._cache_dir = Path(cache_dir)
        self._delay = delay_seconds
        self._sleep = sleep
        self._last_request: dict[str, float] = {}
        self._robots: dict[str, urllib.robotparser.RobotFileParser | None] = {}
        self._http = httpx.Client(
            headers={"User-Agent": USER_AGENT},
            timeout=timeout_seconds,
            follow_redirects=True,
            transport=transport,
        )

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self._http.close()

    def _paths(self, url: str) -> tuple[Path, Path]:
        key = hashlib.sha256(url.encode()).hexdigest()
        folder = self._cache_dir / key[:2]
        return folder / f"{key}.body", folder / f"{key}.json"

    def _wait_for_turn(self, host: str) -> None:
        last = self._last_request.get(host)
        if last is not None:
            remaining = self._delay - (time.monotonic() - last)
            if remaining > 0:
                self._sleep(remaining)
        self._last_request[host] = time.monotonic()

    def get(self, url: str, refresh: bool = False) -> Page:
        """Fetch a URL, using the disk cache unless ``refresh`` is set."""
        body_path, meta_path = self._paths(url)
        if not refresh and body_path.exists() and meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            return Page(
                url=url,
                status=meta["status"],
                content=body_path.read_bytes(),
                content_type=meta["content_type"],
                fetched_at=meta["fetched_at"],
                from_cache=True,
            )

        host = urlsplit(url).netloc
        failure: Exception | str = "no attempt made"
        for attempt in range(MAX_ATTEMPTS):
            self._wait_for_turn(host)
            try:
                response = self._http.get(url)
            except httpx.TransportError as error:
                failure = error
            else:
                if response.status_code < 500 and response.status_code != 429:
                    return self._store(url, response, body_path, meta_path)
                failure = f"HTTP {response.status_code}"
            self._sleep(self._delay * 2**attempt)
        raise FetchError(f"{url}: {failure}")

    def _store(self, url: str, response: httpx.Response, body_path: Path, meta_path: Path) -> Page:
        fetched_at = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        content_type = response.headers.get("content-type", "")
        # Only successful pages are cached. A 404 today may be a live page later.
        if response.status_code == 200:
            body_path.parent.mkdir(parents=True, exist_ok=True)
            body_path.write_bytes(response.content)
            meta = {
                "url": url,
                "final_url": str(response.url),
                "status": response.status_code,
                "content_type": content_type,
                "fetched_at": fetched_at,
            }
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return Page(
            url=url,
            status=response.status_code,
            content=response.content,
            content_type=content_type,
            fetched_at=fetched_at,
            from_cache=False,
        )

    def robots_allows(self, url: str) -> bool:
        """True unless robots.txt forbids this URL for us.

        A missing or unreadable robots.txt counts as allowed, which is the
        usual convention. Adapters for such sites record that in their notes.
        """
        parts = urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        if origin not in self._robots:
            parser: urllib.robotparser.RobotFileParser | None = None
            try:
                page = self.get(f"{origin}/robots.txt")
            except FetchError:
                page = None
            content_type = page.content_type if page else ""
            if page and page.status == 200 and "html" not in content_type.lower():
                parser = urllib.robotparser.RobotFileParser()
                parser.parse(page.text.splitlines())
            self._robots[origin] = parser
        parser = self._robots[origin]
        return True if parser is None else parser.can_fetch(USER_AGENT, url)
