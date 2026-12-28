"""FastAPI server for the fine-tuned Llama 3.2 3B (NovaTech HR assistant).

Run from the repo root:
    python -m uvicorn app.server:app --port 8000
"""

import json
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from peft import PeftModel
from pydantic import BaseModel, Field
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TextIteratorStreamer,
)

ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"

BASE_MODEL = "meta-llama/Llama-3.2-3B-Instruct"
ADAPTER_PATH = str(ROOT / "outputs" / "final_adapter")
SYSTEM_PROMPT = (
    "You are NovaTech's HR assistant. Answer questions accurately "
    "based on NovaTech Solutions' HR policies."
)
MAX_PROMPT_TOKENS = 1024

state = {"status": "loading", "error": None, "model": None, "tokenizer": None}
gpu_lock = threading.Lock()  # one generation at a time on a 4 GB GPU


def load_model():
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU is required.")
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        tok = AutoTokenizer.from_pretrained(ADAPTER_PATH)
        base = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL,
            quantization_config=quant,
            device_map={"": 0},
            low_cpu_mem_usage=True,
            use_kernels=False,
            attn_implementation="sdpa",
        )
        model = PeftModel.from_pretrained(base, ADAPTER_PATH)
        model.eval()
        state.update(model=model, tokenizer=tok, status="ready")
    except Exception as exc:  # surfaced via /api/health
        state.update(status="error", error=str(exc))


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Load in a thread so the server (and UI) come up immediately.
    threading.Thread(target=load_model, daemon=True).start()
    yield


app = FastAPI(title="NovaTech HR Assistant API", lifespan=lifespan)


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


class ChatRequest(BaseModel):
    messages: list[Message] = Field(min_length=1)
    max_new_tokens: int = Field(default=200, ge=1, le=300)
    temperature: float = Field(default=0.0, ge=0.0, le=1.5)


def build_inputs(req: ChatRequest):
    tok = state["tokenizer"]
    msgs = [m.model_dump() for m in req.messages]
    if msgs[-1]["role"] != "user":
        raise HTTPException(422, "Last message must be from the user.")
    # Drop oldest turns until the prompt fits the token budget.
    while True:
        full = [{"role": "system", "content": SYSTEM_PROMPT}] + msgs
        inputs = tok.apply_chat_template(
            full,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )
        if inputs["input_ids"].shape[-1] <= MAX_PROMPT_TOKENS or len(msgs) <= 1:
            return inputs.to("cuda:0")
        msgs = msgs[1:]
        while len(msgs) > 1 and msgs[0]["role"] != "user":
            msgs = msgs[1:]


def gen_kwargs(req: ChatRequest, inputs, streamer=None):
    tok = state["tokenizer"]
    kw = dict(
        **inputs,
        max_new_tokens=req.max_new_tokens,
        pad_token_id=tok.pad_token_id or tok.eos_token_id,
        eos_token_id=tok.eos_token_id,
    )
    if req.temperature > 0:
        kw.update(do_sample=True, temperature=req.temperature, top_p=0.9)
    else:
        kw.update(do_sample=False)
    if streamer is not None:
        kw["streamer"] = streamer
    return kw


def require_ready():
    if state["status"] != "ready":
        raise HTTPException(503, f"Model is {state['status']}.")


@app.get("/api/health")
def health():
    return {
        "status": state["status"],
        "error": state["error"],
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "adapter": "outputs/final_adapter",
    }


@app.post("/api/chat")
def chat_stream(req: ChatRequest):
    """Server-Sent Events: one `data: {"token": ...}` per chunk, then `[DONE]`."""
    require_ready()
    inputs = build_inputs(req)

    def event_stream():
        with gpu_lock:
            streamer = TextIteratorStreamer(
                state["tokenizer"], skip_prompt=True, skip_special_tokens=True
            )

            def run():
                with torch.inference_mode():
                    state["model"].generate(**gen_kwargs(req, inputs, streamer))

            threading.Thread(target=run, daemon=True).start()
            for piece in streamer:
                if piece:
                    yield f"data: {json.dumps({'token': piece})}\n\n"
            yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/chat/sync")
def chat_sync(req: ChatRequest):
    require_ready()
    inputs = build_inputs(req)
    start = time.time()
    with gpu_lock, torch.inference_mode():
        out = state["model"].generate(**gen_kwargs(req, inputs))
    new = out[0][inputs["input_ids"].shape[-1]:]
    return {
        "reply": state["tokenizer"].decode(new, skip_special_tokens=True).strip(),
        "tokens": int(new.shape[-1]),
        "seconds": round(time.time() - start, 2),
    }


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
