import httpx
import pytest

from hinglish_search.corpus.fetch import USER_AGENT, FetchError, PoliteClient


def client_for(tmp_path, handler, sleeps=None):
    log = sleeps if sleeps is not None else []
    return PoliteClient(
        cache_dir=tmp_path / "cache",
        delay_seconds=2.0,
        transport=httpx.MockTransport(handler),
        sleep=log.append,
    )


def test_second_fetch_comes_from_the_cache(tmp_path):
    calls = []

    def handler(request):
        calls.append(str(request.url))
        return httpx.Response(200, text="नमस्ते", headers={"content-type": "text/html"})

    with client_for(tmp_path, handler) as client:
        first = client.get("https://site.gov.in/faq")
        second = client.get("https://site.gov.in/faq")
    assert len(calls) == 1
    assert (first.from_cache, second.from_cache) == (False, True)
    assert second.text == "नमस्ते"
    assert second.fetched_at == first.fetched_at


def test_refresh_bypasses_the_cache(tmp_path):
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(200, text="x")

    with client_for(tmp_path, handler) as client:
        client.get("https://site.gov.in/a")
        client.get("https://site.gov.in/a", refresh=True)
    assert len(calls) == 2


def test_it_identifies_itself_honestly(tmp_path):
    seen = {}

    def handler(request):
        seen["agent"] = request.headers["user-agent"]
        return httpx.Response(200, text="x")

    with client_for(tmp_path, handler) as client:
        client.get("https://site.gov.in/a")
    assert seen["agent"] == USER_AGENT
    assert "Mozilla" not in USER_AGENT


def test_requests_to_one_host_are_spaced_out(tmp_path):
    sleeps: list[float] = []

    def handler(request):
        return httpx.Response(200, text="x")

    with client_for(tmp_path, handler, sleeps) as client:
        client.get("https://site.gov.in/a")
        client.get("https://site.gov.in/b")
    assert len(sleeps) == 1
    assert 0 < sleeps[0] <= 2.0


def test_a_flaky_server_is_retried(tmp_path):
    responses = iter([httpx.Response(503), httpx.Response(429), httpx.Response(200, text="ok")])

    with client_for(tmp_path, lambda request: next(responses)) as client:
        page = client.get("https://site.gov.in/a")
    assert page.status == 200


def test_giving_up_raises_with_the_url(tmp_path):
    with (
        client_for(tmp_path, lambda request: httpx.Response(500)) as client,
        pytest.raises(FetchError, match="site.gov.in/a"),
    ):
        client.get("https://site.gov.in/a")


def test_a_404_is_returned_and_not_cached(tmp_path):
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(404)

    with client_for(tmp_path, handler) as client:
        assert client.get("https://site.gov.in/a").status == 404
        client.get("https://site.gov.in/a")
    assert len(calls) == 2


def robots_handler(body, status=200, content_type="text/plain"):
    def handler(request):
        if request.url.path == "/robots.txt":
            return httpx.Response(status, text=body, headers={"content-type": content_type})
        return httpx.Response(200, text="page")

    return handler


def test_robots_disallow_is_respected(tmp_path):
    handler = robots_handler("User-agent: *\nDisallow: /private/\n")
    with client_for(tmp_path, handler) as client:
        assert client.robots_allows("https://site.gov.in/public/faq")
        assert not client.robots_allows("https://site.gov.in/private/faq")


def test_a_site_wide_disallow_blocks_everything(tmp_path):
    with client_for(tmp_path, robots_handler("User-agent: *\nDisallow: /\n")) as client:
        assert not client.robots_allows("https://site.gov.in/faq")


def test_missing_robots_counts_as_allowed(tmp_path):
    with client_for(tmp_path, robots_handler("", status=404)) as client:
        assert client.robots_allows("https://site.gov.in/faq")


def test_html_placeholder_for_robots_counts_as_allowed(tmp_path):
    handler = robots_handler("<html>Disallow: /</html>", content_type="text/html")
    with client_for(tmp_path, handler) as client:
        assert client.robots_allows("https://site.gov.in/faq")
