"""
NanoRouter HTTP API — OpenAI-compatible /v1/completions endpoint.
"""

import asyncio
import time
import uuid
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional
from nanorouter import Scheduler, Request, Priority

scheduler: Optional[Scheduler] = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global scheduler
    scheduler = Scheduler(max_batch_size=8, kv_blocks_per_request=4, total_kv_blocks=256, token_latency=0.02)
    await scheduler.start()
    yield
    await scheduler.stop()

app = FastAPI(title="NanoRouter", lifespan=lifespan)

class CompletionRequest(BaseModel):
    model: str = "nano"
    prompt: str
    max_tokens: int = 64
    priority: int = Field(default=2, ge=0, le=3, description="0=critical, 1=high, 2=normal, 3=low")
    deadline: Optional[float] = None

class CompletionChoice(BaseModel):
    text: str
    index: int = 0
    finish_reason: str = "length"

class CompletionResponse(BaseModel):
    id: str
    object: str = "text_completion"
    created: int
    model: str = "nano"
    choices: list[CompletionChoice]
    usage: dict

@app.post("/v1/completions")
async def completions(body: CompletionRequest):
    req = Request(
        prompt=body.prompt,
        max_tokens=body.max_tokens,
        priority=Priority(body.priority),
        deadline=body.deadline,
    )
    await scheduler.submit(req)
    try:
        result = await asyncio.wait_for(req.future, timeout=60.0)
    except asyncio.TimeoutError:
        raise HTTPException(504, "Request timed out")

    text = " ".join(result.generated_tokens)
    return CompletionResponse(
        id=f"cmpl-{result.request_id}",
        created=int(result.created_at),
        choices=[CompletionChoice(text=text)],
        usage={
            "prompt_tokens": len(body.prompt.split()),
            "completion_tokens": len(result.generated_tokens),
            "total_tokens": len(body.prompt.split()) + len(result.generated_tokens),
        },
    )

@app.get("/v1/status")
async def status():
    return scheduler.status()

@app.get("/health")
async def health():
    return {"status": "ok"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
