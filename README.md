# NanoRouter 🔀

Minimal LLM inference request router with continuous batching — under 1000 lines of Python.

## What is this?

Production LLM serving systems (vLLM, TensorRT-LLM, Triton) use sophisticated request routing. NanoRouter implements the core concepts minimally:

- **Continuous Batching** — new requests join a running batch without waiting for it to finish
- **Priority Scheduling** — SLA-aware, deadline-based ordering (CRITICAL > HIGH > NORMAL > LOW)
- **Preemption** — low-priority requests are paused/evicted when high-priority ones arrive and the batch is full
- **KV-Cache Management** — block-based allocator (allocate/free per request)
- **Load Metrics** — throughput, latency percentiles (p50/p95/p99), TTFT, queue depth
- **OpenAI-compatible API** — `/v1/completions` endpoint

## How Continuous Batching Works

Traditional batching waits for an entire batch to finish before starting the next. Continuous batching removes this constraint:

1. The scheduler runs a loop, generating one token per step for all requests in the batch
2. When a request completes, its slot opens immediately
3. Waiting requests are admitted into the batch at the next step — no wasted cycles

## How Preemption Works

When a CRITICAL request arrives but the batch is full:

1. The scheduler finds the lowest-priority running request
2. If the new request has higher priority, the running request is **preempted**: its generated tokens are saved, its KV cache blocks are freed
3. The high-priority request takes the slot
4. When a slot frees up later, the preempted request resumes (re-allocated KV blocks, continues generation)

## Quick Start

```bash
pip install -r requirements.txt

# Run server
python server.py

# Send a request
curl -X POST http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Hello", "max_tokens": 10, "priority": 2}'

# Check metrics
curl http://localhost:8000/v1/status

# Run demo
python demo.py

# Run tests
pytest tests/ -v
```

## Priority Levels

| Level | Value | Use Case |
|-------|-------|----------|
| CRITICAL | 0 | Real-time, latency-critical |
| HIGH | 1 | Paid/premium users |
| NORMAL | 2 | Default |
| LOW | 3 | Background/batch jobs |

## Architecture

```
nanorouter.py  — Scheduler, KVCacheManager, LoadMetrics, SimulatedBackend
server.py      — FastAPI wrapper with OpenAI-compatible endpoints
demo.py        — Interactive demo showing batching + preemption
```

## License

MIT
