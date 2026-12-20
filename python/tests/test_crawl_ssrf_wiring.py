"""The crawl entry points refuse non-public targets before anything is fetched."""

import socket
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import HTTPException

from src.server.api_routes import knowledge_api
from src.server.services.crawling.strategies.batch import BatchCrawlStrategy
from src.server.services.crawling.strategies.single_page import SinglePageCrawlStrategy

PUBLIC = "93.184.216.34"


def dns(mapping):
    def fake(host, port, type=0):
        ip = mapping.get(host, PUBLIC)
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port))]
    return patch("socket.getaddrinfo", side_effect=fake)


@pytest.mark.asyncio
async def test_crawl_endpoint_refuses_a_private_target_before_any_key_check():
    request = knowledge_api.KnowledgeItemRequest(url="http://internal.test/")
    with dns({"internal.test": "10.0.0.5"}), \
            patch.object(knowledge_api, "_validate_provider_api_key", new=AsyncMock()) as key_check:
        with pytest.raises(HTTPException) as e:
            await knowledge_api.crawl_knowledge_item(request)
    assert e.value.status_code == 422
    key_check.assert_not_called()


class FakeCrawler:
    def __init__(self):
        self.arun_calls = []
        self.many_calls = []

    async def arun(self, url, config=None):
        self.arun_calls.append(url)
        return SimpleNamespace(success=True, markdown="x" * 100, html="<html></html>", redirected_url=url, url=url,
                               links={})

    async def arun_many(self, urls, config=None, dispatcher=None):
        self.many_calls.append(list(urls))

        async def gen():
            for u in urls:
                yield SimpleNamespace(success=True, url=u, redirected_url=u, html="<title>t</title>",
                                      markdown=SimpleNamespace(fit_markdown="x" * 100))
        return gen()


@pytest.mark.asyncio
async def test_single_page_never_reaches_the_crawler_for_a_private_target():
    crawler = FakeCrawler()
    strategy = SinglePageCrawlStrategy(crawler, markdown_generator=None)
    with dns({"internal.test": "127.0.0.1"}):
        result = await strategy.crawl_single_page("http://internal.test/admin", lambda u: u, lambda u: False)
    assert result["success"] is False
    assert crawler.arun_calls == []


@pytest.mark.parametrize("final,expected", [("http://metadata.test/latest", False), ("https://public.test/moved", True)])
@pytest.mark.asyncio
async def test_single_page_keeps_a_public_redirect_and_discards_a_private_one(final, expected):
    crawler = FakeCrawler()

    async def arun(url, config=None):
        return SimpleNamespace(success=True, markdown="x" * 100, html="", url=url, links={},
                               redirected_url=final)
    crawler.arun = arun
    strategy = SinglePageCrawlStrategy(crawler, markdown_generator=None)
    with dns({"metadata.test": "169.254.169.254"}):
        result = await strategy.crawl_single_page("https://public.test/", lambda u: u, lambda u: False)
    assert result["success"] is expected


@pytest.mark.asyncio
async def test_batch_drops_private_urls_and_crawls_the_public_ones():
    crawler = FakeCrawler()
    strategy = BatchCrawlStrategy(crawler, markdown_generator=None)
    urls = ["https://a.test/1", "http://internal.test/x", "https://a.test/2"]
    with dns({"internal.test": "172.17.0.1"}), \
            patch("src.server.services.crawling.strategies.batch.credential_service") as cs:
        cs.get_credentials_by_category = AsyncMock(return_value={})
        results = await strategy.crawl_batch_with_progress(urls, lambda u: u, lambda u: False)
    sent = [u for call in crawler.many_calls for u in call]
    assert "http://internal.test/x" not in sent
    assert sorted(sent) == ["https://a.test/1", "https://a.test/2"]
    assert len(results) == 2
