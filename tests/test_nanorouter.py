"""Tests for NanoRouter core components."""

import asyncio
import pytest
import time
from nanorouter import Scheduler, Request, Priority, KVCacheManager, LoadMetrics

@pytest.fixture
def kv():
    return KVCacheManager(total_blocks=16)

@pytest.fixture
def scheduler():
    return Scheduler(max_batch_size=3, kv_blocks_per_request=2, total_kv_blocks=16, token_latency=0.01)

# -- KV Cache ---------------------------------------------------------------

class TestKVCache:
    def test_allocate_and_free(self, kv):
        blocks = kv.allocate("r1", 4)
        assert len(blocks) == 4
        assert kv.used_blocks == 4
        freed = kv.free("r1")
        assert freed == 4
        assert kv.used_blocks == 0

    def test_oom(self, kv):
        kv.allocate("r1", 16)
        with pytest.raises(MemoryError):
            kv.allocate("r2", 1)

    def test_no_leak(self, kv):
        for i in range(100):
            kv.allocate(f"r{i}", 1)
            kv.free(f"r{i}")
        assert kv.used_blocks == 0
        assert len(kv.free_blocks) == 16

# -- Priority Scheduling ----------------------------------------------------

class TestPriority:
    @pytest.mark.asyncio
    async def test_high_priority_first(self, scheduler):
        await scheduler.start()
        try:
            low = Request(prompt="low", max_tokens=2, priority=Priority.LOW)
            high = Request(prompt="high", max_tokens=2, priority=Priority.HIGH)
            # Submit low first, then high
            await scheduler.submit(low)
            await scheduler.submit(high)
            rh = await asyncio.wait_for(high.future, timeout=5)
            rl = await asyncio.wait_for(low.future, timeout=5)
            # High should finish before or same time as low (it has higher priority)
            assert rh.finish_time <= rl.finish_time + 0.05  # small tolerance
        finally:
            await scheduler.stop()

# -- Continuous Batching -----------------------------------------------------

class TestContinuousBatching:
    @pytest.mark.asyncio
    async def test_mid_batch_join(self, scheduler):
        await scheduler.start()
        try:
            r1 = Request(prompt="first", max_tokens=4, priority=Priority.NORMAL)
            await scheduler.submit(r1)
            await asyncio.sleep(0.025)  # let 1-2 tokens generate
            # Add second request mid-batch
            r2 = Request(prompt="second", max_tokens=2, priority=Priority.NORMAL)
            await scheduler.submit(r2)
            res2 = await asyncio.wait_for(r2.future, timeout=5)
            res1 = await asyncio.wait_for(r1.future, timeout=5)
            # r2 should finish before r1 (fewer tokens, joined mid-batch)
            assert res2.state == "done"
            assert res1.state == "done"
            assert len(res2.generated_tokens) == 2
        finally:
            await scheduler.stop()

# -- Preemption --------------------------------------------------------------

class TestPreemption:
    @pytest.mark.asyncio
    async def test_preempt_low_for_critical(self):
        sched = Scheduler(max_batch_size=2, kv_blocks_per_request=2, total_kv_blocks=16, token_latency=0.02)
        await sched.start()
        try:
            # Fill batch with LOW
            lows = []
            for i in range(2):
                r = Request(prompt=f"low{i}", max_tokens=8, priority=Priority.LOW)
                await sched.submit(r)
                lows.append(r)
            await asyncio.sleep(0.06)  # let some tokens generate

            # Submit CRITICAL — should preempt one LOW
            crit = Request(prompt="crit", max_tokens=2, priority=Priority.CRITICAL)
            await sched.submit(crit)
            result = await asyncio.wait_for(crit.future, timeout=5)
            assert result.state == "done"
            assert len(result.generated_tokens) == 2

            # The preempted LOW should eventually complete too
            for r in lows:
                await asyncio.wait_for(r.future, timeout=10)
                assert r.state == "done"
        finally:
            await sched.stop()

# -- Load Metrics ------------------------------------------------------------

class TestMetrics:
    def test_snapshot(self):
        m = LoadMetrics()
        req = Request(prompt="test", max_tokens=4)
        req.created_at = time.time() - 0.5
        req.first_token_time = req.created_at + 0.1
        req.finish_time = time.time()
        req.generated_tokens = ["a", "b", "c", "d"]
        m.record_completion(req)
        snap = m.snapshot()
        assert snap["completed_requests"] == 1
        assert snap["total_tokens"] == 4
        assert "latency_p50" in snap
        assert "ttft_p50" in snap

# -- End-to-end (server) ----------------------------------------------------

class TestE2E:
    @pytest.mark.asyncio
    async def test_server_completions(self):
        from httpx import AsyncClient, ASGITransport
        import server as srv
        from server import app
        # Manually init scheduler for test
        srv.scheduler = Scheduler(max_batch_size=4, kv_blocks_per_request=2, total_kv_blocks=64, token_latency=0.01)
        await srv.scheduler.start()
        try:
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                resp = await client.post("/v1/completions", json={
                    "prompt": "Hello world",
                    "max_tokens": 4,
                    "priority": 2,
                })
                assert resp.status_code == 200
                data = resp.json()
                assert data["choices"][0]["text"]
                assert data["usage"]["completion_tokens"] == 4
        finally:
            await srv.scheduler.stop()
            srv.scheduler = None

    @pytest.mark.asyncio
    async def test_health(self):
        from httpx import AsyncClient, ASGITransport
        from server import app
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/health")
            assert resp.status_code == 200
