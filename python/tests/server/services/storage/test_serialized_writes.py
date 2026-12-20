"""Writes to BM25-indexed tables run one at a time and survive a deadlock.

No database needed: a fake pool records how many statements run at once.
"""

import asyncio

import asyncpg
import pytest

from src.server.services.storage import PostgresBackend


class _Conn:
    def __init__(self, pool):
        self.pool = pool

    def transaction(self):
        pool = self.pool

        class _Tx:
            async def __aenter__(self_inner):
                return None

            async def __aexit__(self_inner, *exc):
                return False

        return _Tx()

    async def execute(self, sql, *args):
        self.pool.executed.append(sql)

    async def fetch(self, sql, *args):
        pool = self.pool
        pool.active += 1
        pool.peak = max(pool.peak, pool.active)
        try:
            await asyncio.sleep(0.01)
            if pool.fail_next:
                pool.fail_next -= 1
                raise asyncpg.exceptions.DeadlockDetectedError("deadlock detected")
            return [{"ok": 1}]
        finally:
            pool.active -= 1


class _Pool:
    def __init__(self, fail_next=0):
        self.active = 0
        self.peak = 0
        self.fail_next = fail_next
        self.executed = []

    def acquire(self):
        pool = self

        class _Acq:
            async def __aenter__(self_inner):
                return _Conn(pool)

            async def __aexit__(self_inner, *exc):
                return False

        return _Acq()


def _backend(pool):
    backend = PostgresBackend("postgresql://unused", min_size=1, max_size=2)
    backend._pool = pool
    return backend


@pytest.mark.asyncio
async def test_concurrent_writes_to_bm25_table_never_overlap():
    pool = _Pool()
    backend = _backend(pool)
    await asyncio.gather(
        *[backend.fetch_write("archon_crawled_pages", "INSERT ...", []) for _ in range(8)]
    )
    assert pool.peak == 1
    assert all("pg_advisory_xact_lock" in s for s in pool.executed) and len(pool.executed) == 8


@pytest.mark.asyncio
async def test_other_tables_are_not_serialized():
    pool = _Pool()
    backend = _backend(pool)
    await asyncio.gather(*[backend.fetch_write("archon_sources", "UPDATE ...", []) for _ in range(4)])
    assert pool.peak > 1
    assert pool.executed == []


@pytest.mark.asyncio
async def test_deadlock_is_retried_then_succeeds(monkeypatch):
    monkeypatch.setattr("asyncio.sleep", _no_sleep)
    pool = _Pool(fail_next=2)
    rows = await _backend(pool).fetch_write("archon_crawled_pages", "INSERT ...", [])
    assert rows == [{"ok": 1}]


@pytest.mark.asyncio
async def test_deadlock_that_keeps_happening_is_raised(monkeypatch):
    monkeypatch.setattr("asyncio.sleep", _no_sleep)
    pool = _Pool(fail_next=99)
    with pytest.raises(asyncpg.exceptions.DeadlockDetectedError):
        await _backend(pool).fetch_write("archon_crawled_pages", "INSERT ...", [])


async def _no_sleep(*_a, **_k):
    return None
