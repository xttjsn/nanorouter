"""
NanoRouter — Minimal LLM inference request router with continuous batching.
Implements: continuous batching, priority scheduling, preemption, KV-cache management, load metrics.
"""

import asyncio
import time
import uuid
import heapq
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Optional
from collections import defaultdict
import statistics

# ---------------------------------------------------------------------------
# Priority levels
# ---------------------------------------------------------------------------

class Priority(IntEnum):
    LOW = 3
    NORMAL = 2
    HIGH = 1
    CRITICAL = 0

# ---------------------------------------------------------------------------
# Request
# ---------------------------------------------------------------------------

@dataclass
class Request:
    prompt: str
    max_tokens: int = 64
    priority: Priority = Priority.NORMAL
    deadline: Optional[float] = None  # absolute timestamp
    request_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    created_at: float = field(default_factory=time.time)

    # Runtime state
    generated_tokens: list[str] = field(default_factory=list)
    tokens_target: int = 0  # resolved at schedule time
    kv_blocks: list[int] = field(default_factory=list)
    state: str = "queued"  # queued | running | preempted | done | error
    first_token_time: Optional[float] = None
    finish_time: Optional[float] = None
    future: Optional[asyncio.Future] = None
    preempted_tokens: list[str] = field(default_factory=list)  # saved on preemption

    def sort_key(self):
        deadline = self.deadline or float('inf')
        return (self.priority, deadline, self.created_at)

    def __lt__(self, other):
        return self.sort_key() < other.sort_key()

# ---------------------------------------------------------------------------
# KV Cache Manager — simple block allocator
# ---------------------------------------------------------------------------

class KVCacheManager:
    def __init__(self, total_blocks: int = 256):
        self.total_blocks = total_blocks
        self.free_blocks: set[int] = set(range(total_blocks))
        self.allocated: dict[str, list[int]] = {}  # request_id -> blocks

    @property
    def used_blocks(self) -> int:
        return self.total_blocks - len(self.free_blocks)

    def allocate(self, request_id: str, num_blocks: int) -> list[int]:
        if len(self.free_blocks) < num_blocks:
            raise MemoryError(f"Need {num_blocks} blocks, only {len(self.free_blocks)} free")
        blocks = []
        for _ in range(num_blocks):
            b = self.free_blocks.pop()
            blocks.append(b)
        self.allocated.setdefault(request_id, []).extend(blocks)
        return blocks

    def free(self, request_id: str) -> int:
        blocks = self.allocated.pop(request_id, [])
        self.free_blocks.update(blocks)
        return len(blocks)

    def blocks_for(self, request_id: str) -> int:
        return len(self.allocated.get(request_id, []))

# ---------------------------------------------------------------------------
# Load Metrics
# ---------------------------------------------------------------------------

class LoadMetrics:
    def __init__(self, window: int = 1000):
        self.window = window
        self._latencies: list[float] = []
        self._ttft: list[float] = []  # time to first token
        self._completed: int = 0
        self._tokens_generated: int = 0
        self._start_time: float = time.time()
        self._queue_depths: list[tuple[float, int]] = []

    def record_completion(self, req: Request):
        self._completed += 1
        n_tokens = len(req.generated_tokens)
        self._tokens_generated += n_tokens
        if req.finish_time and req.created_at:
            lat = req.finish_time - req.created_at
            self._latencies.append(lat)
            if len(self._latencies) > self.window:
                self._latencies = self._latencies[-self.window:]
        if req.first_token_time and req.created_at:
            ttft = req.first_token_time - req.created_at
            self._ttft.append(ttft)
            if len(self._ttft) > self.window:
                self._ttft = self._ttft[-self.window:]

    def record_queue_depth(self, depth: int):
        self._queue_depths.append((time.time(), depth))
        if len(self._queue_depths) > self.window:
            self._queue_depths = self._queue_depths[-self.window:]

    def snapshot(self) -> dict:
        elapsed = max(time.time() - self._start_time, 0.001)
        result = {
            "completed_requests": self._completed,
            "total_tokens": self._tokens_generated,
            "throughput_rps": round(self._completed / elapsed, 2),
            "throughput_tps": round(self._tokens_generated / elapsed, 2),
        }
        if self._latencies:
            result["latency_p50"] = round(statistics.median(self._latencies), 4)
            result["latency_p95"] = round(sorted(self._latencies)[int(len(self._latencies) * 0.95)], 4)
            result["latency_p99"] = round(sorted(self._latencies)[int(len(self._latencies) * 0.99)], 4)
        if self._ttft:
            result["ttft_p50"] = round(statistics.median(self._ttft), 4)
            result["ttft_p95"] = round(sorted(self._ttft)[int(len(self._ttft) * 0.95)], 4)
        if self._queue_depths:
            result["queue_depth_latest"] = self._queue_depths[-1][1]
        return result

# ---------------------------------------------------------------------------
# Simulated Backend — fake token generation
# ---------------------------------------------------------------------------

class SimulatedBackend:
    def __init__(self, token_latency: float = 0.02):
        self.token_latency = token_latency
        self._vocab = [f"tok_{i}" for i in range(100)]

    async def generate_token(self, request_id: str, step: int) -> str:
        await asyncio.sleep(self.token_latency)
        return self._vocab[step % len(self._vocab)]

# ---------------------------------------------------------------------------
# Scheduler + Continuous Batcher
# ---------------------------------------------------------------------------

class Scheduler:
    def __init__(
        self,
        max_batch_size: int = 8,
        kv_blocks_per_request: int = 4,
        total_kv_blocks: int = 256,
        token_latency: float = 0.02,
    ):
        self.max_batch_size = max_batch_size
        self.kv_blocks_per_request = kv_blocks_per_request
        self.kv_cache = KVCacheManager(total_kv_blocks)
        self.backend = SimulatedBackend(token_latency)
        self.metrics = LoadMetrics()

        self._waiting: list[Request] = []  # heap
        self._running: dict[str, Request] = {}
        self._preempted: list[Request] = []  # heap
        self._lock = asyncio.Lock()
        self._running_task: Optional[asyncio.Task] = None
        self._stop = False

    async def submit(self, req: Request) -> Request:
        loop = asyncio.get_event_loop()
        req.future = loop.create_future()
        req.tokens_target = req.max_tokens
        async with self._lock:
            heapq.heappush(self._waiting, req)
            self.metrics.record_queue_depth(len(self._waiting))
        return req

    async def start(self):
        self._stop = False
        self._running_task = asyncio.create_task(self._loop())

    async def stop(self):
        self._stop = True
        if self._running_task:
            self._running_task.cancel()
            try:
                await self._running_task
            except asyncio.CancelledError:
                pass

    # -- core loop -----------------------------------------------------------

    async def _loop(self):
        while not self._stop:
            async with self._lock:
                self._schedule()
            if not self._running:
                await asyncio.sleep(0.005)
                continue
            await self._step()

    def _schedule(self):
        """Fill batch from preempted + waiting queues, preempting if needed."""
        # First, try to resume preempted requests
        while self._preempted and len(self._running) < self.max_batch_size:
            req = heapq.heappop(self._preempted)
            try:
                req.kv_blocks = self.kv_cache.allocate(req.request_id, self.kv_blocks_per_request)
                req.state = "running"
                self._running[req.request_id] = req
            except MemoryError:
                heapq.heappush(self._preempted, req)
                break

        # Then admit new requests
        while self._waiting and len(self._running) < self.max_batch_size:
            req = heapq.heappop(self._waiting)
            try:
                req.kv_blocks = self.kv_cache.allocate(req.request_id, self.kv_blocks_per_request)
                req.state = "running"
                self._running[req.request_id] = req
            except MemoryError:
                heapq.heappush(self._waiting, req)
                break

        # Preemption: if high-priority request waiting and batch full
        while self._waiting and len(self._running) >= self.max_batch_size:
            top_waiting = self._waiting[0]
            worst = max(self._running.values(), key=lambda r: r.sort_key())
            if top_waiting.sort_key() < worst.sort_key():
                self._preempt(worst)
                # Admit the high-priority request
                req = heapq.heappop(self._waiting)
                try:
                    req.kv_blocks = self.kv_cache.allocate(req.request_id, self.kv_blocks_per_request)
                    req.state = "running"
                    self._running[req.request_id] = req
                except MemoryError:
                    heapq.heappush(self._waiting, req)
                    break
            else:
                break

    def _preempt(self, req: Request):
        req.preempted_tokens = list(req.generated_tokens)
        req.state = "preempted"
        self.kv_cache.free(req.request_id)
        req.kv_blocks = []
        del self._running[req.request_id]
        heapq.heappush(self._preempted, req)

    async def _step(self):
        """One iteration: generate one token for each request in the batch."""
        done_ids = []
        tasks = {}
        for rid, req in list(self._running.items()):
            step = len(req.generated_tokens)
            tasks[rid] = asyncio.create_task(self.backend.generate_token(rid, step))

        for rid, task in tasks.items():
            token = await task
            req = self._running.get(rid)
            if req is None:
                continue
            req.generated_tokens.append(token)
            if req.first_token_time is None:
                req.first_token_time = time.time()
            if len(req.generated_tokens) >= req.tokens_target:
                done_ids.append(rid)

        async with self._lock:
            for rid in done_ids:
                req = self._running.pop(rid, None)
                if req:
                    req.state = "done"
                    req.finish_time = time.time()
                    self.kv_cache.free(req.request_id)
                    self.metrics.record_completion(req)
                    if req.future and not req.future.done():
                        req.future.set_result(req)
            # After finishing some, try to admit more
            self._schedule()

    # -- helpers -------------------------------------------------------------

    def status(self) -> dict:
        return {
            "waiting": len(self._waiting),
            "running": len(self._running),
            "preempted": len(self._preempted),
            "kv_used": self.kv_cache.used_blocks,
            "kv_total": self.kv_cache.total_blocks,
            "metrics": self.metrics.snapshot(),
        }
