"""
Demo: continuous batching, priority scheduling, and preemption in action.
"""

import asyncio
import time
from nanorouter import Scheduler, Request, Priority

async def main():
    sched = Scheduler(max_batch_size=3, kv_blocks_per_request=4, total_kv_blocks=32, token_latency=0.05)
    await sched.start()

    print("=" * 70)
    print("NanoRouter Demo — Continuous Batching + Preemption")
    print("=" * 70)
    print(f"Config: batch_size=3, kv_blocks=32, blocks_per_req=4, token_lat=50ms\n")

    # Phase 1: Submit 3 LOW priority requests to fill the batch
    print("▸ Phase 1: Submitting 3 LOW-priority requests (fill batch)")
    low_reqs = []
    for i in range(3):
        r = Request(prompt=f"low-{i}", max_tokens=6, priority=Priority.LOW)
        await sched.submit(r)
        low_reqs.append(r)
        print(f"  Submitted {r.request_id} priority=LOW max_tokens=6")

    await asyncio.sleep(0.12)  # let ~2 tokens generate
    print(f"\n  Status after 120ms: {sched.status()['running']} running, "
          f"{sched.status()['waiting']} waiting, {sched.status()['preempted']} preempted")

    # Phase 2: Submit a CRITICAL request — should preempt one LOW
    print("\n▸ Phase 2: Submitting 1 CRITICAL request (should preempt a LOW)")
    crit = Request(prompt="urgent", max_tokens=4, priority=Priority.CRITICAL)
    await sched.submit(crit)
    print(f"  Submitted {crit.request_id} priority=CRITICAL max_tokens=4")

    await asyncio.sleep(0.05)
    s = sched.status()
    print(f"\n  Status after preemption: {s['running']} running, "
          f"{s['waiting']} waiting, {s['preempted']} preempted")

    # Phase 3: Wait for CRITICAL to finish, observe preempted request resumes
    print("\n▸ Phase 3: Waiting for CRITICAL to finish...")
    result = await asyncio.wait_for(crit.future, timeout=5)
    print(f"  CRITICAL {result.request_id} done! tokens={len(result.generated_tokens)} "
          f"latency={result.finish_time - result.created_at:.3f}s")

    await asyncio.sleep(0.05)
    s = sched.status()
    print(f"  Status: {s['running']} running, {s['preempted']} preempted (preempted should resume)")

    # Phase 4: Continuous batching — add request mid-batch
    print("\n▸ Phase 4: Continuous batching — adding NORMAL request while batch runs")
    mid = Request(prompt="mid-batch", max_tokens=3, priority=Priority.NORMAL)
    await sched.submit(mid)
    print(f"  Submitted {mid.request_id} priority=NORMAL (joins running batch if slot free)")

    # Wait for all
    print("\n▸ Waiting for all requests to complete...")
    all_reqs = low_reqs + [mid]
    for r in all_reqs:
        try:
            await asyncio.wait_for(r.future, timeout=10)
        except asyncio.TimeoutError:
            print(f"  TIMEOUT: {r.request_id}")

    print("\n" + "=" * 70)
    print("Results:")
    print("=" * 70)
    for r in [crit] + low_reqs + [mid]:
        lat = (r.finish_time - r.created_at) if r.finish_time else -1
        ttft = (r.first_token_time - r.created_at) if r.first_token_time else -1
        print(f"  {r.request_id}  pri={r.priority.name:<8}  state={r.state:<10}  "
              f"tokens={len(r.generated_tokens)}  latency={lat:.3f}s  ttft={ttft:.3f}s")

    print(f"\nMetrics: {sched.metrics.snapshot()}")
    await sched.stop()

if __name__ == "__main__":
    asyncio.run(main())
