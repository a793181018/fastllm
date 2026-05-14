#!/usr/bin/env python3
"""Simple HTTP inference server for FastLLM Qwen3-Coder-Next with 8-GPU TP."""
import sys, time, ctypes, json, os

# Ensure NCCL and system libstdc++ are available
_nccl_path = '/home/heipi/anaconda3/lib/python3.12/site-packages/nvidia/nccl/lib'
if os.path.isdir(_nccl_path):
    os.environ.setdefault('LD_LIBRARY_PATH', '')
    os.environ['LD_LIBRARY_PATH'] = _nccl_path + ':' + os.environ['LD_LIBRARY_PATH']
_sys_stdcpp = '/usr/lib/x86_64-linux-gnu/libstdc++.so.6'
if os.path.isfile(_sys_stdcpp):
    os.environ.setdefault('LD_PRELOAD', '')
    os.environ['LD_PRELOAD'] = _sys_stdcpp + (':' + os.environ['LD_PRELOAD'] if os.environ['LD_PRELOAD'] else '')

sys.path.insert(0, 'tools/fastllm_pytools')
from ftllm.llm import fastllm_lib as flib
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
import uvicorn

FLOAT16 = 7
MODEL_PATH = 'Model/Qwen3-Coder-Next-Opus-4.6-Reasoning-Distilled-gguf/'

app = FastAPI()
model_id = None

@app.post("/v1/chat/completions")
def chat_completions(body: dict):
    messages = body.get("messages", [])
    max_tokens = body.get("max_tokens", 64)

    # Build ChatML prompt
    prompt_parts = []
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        prompt_parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    prompt_parts.append("<|im_start|>assistant\n")
    prompt = "".join(prompt_parts)

    # Tokenize
    tokens_arr = (ctypes.c_int * 4096)()
    n = flib.token_encode_string(model_id, prompt.encode(), 4096, tokens_arr)
    if n <= 0:
        return JSONResponse({"error": "tokenization failed"}, status_code=500)
    tokens = [tokens_arr[i] for i in range(n)]

    # Launch inference
    t_start = time.time()
    handle = flib.launch_response_llm_model(
        model_id, n, (ctypes.c_int * n)(*tokens),
        max_tokens, 0, False, 0.8, 1, 1.0, 1.0, False,
        0, ctypes.cast(ctypes.POINTER(ctypes.c_int)(), ctypes.POINTER(ctypes.c_int))
    )

    # Collect tokens
    gen_tokens = []
    while True:
        r = flib.fetch_response_llm_model(model_id, handle)
        if r < 0:
            break
        gen_tokens.append(r)

    t_total = time.time() - t_start

    # Decode output token by token
    import ctypes as ct
    output = ""
    for tid in gen_tokens:
        buf = (ct.c_char * 4096)()
        rlen = flib.token_decode(model_id, tid, 4096, buf)
        if rlen == 0:  # 0 means success
            output += buf.value.decode('utf-8', errors='replace')
        elif rlen > 0:  # buffer too small, retry
            buf2 = (ct.c_char * rlen)()
            flib.token_decode(model_id, tid, rlen, buf2)
            output += buf2.value.decode('utf-8', errors='replace')

    prompt_tokens = n
    completion_tokens = len(gen_tokens)

    return JSONResponse({
        "id": f"fastllm-{int(time.time())}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": "fastllm-qwen3-coder",
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": output
            },
            "finish_reason": "stop"
        }],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens
        }
    })

@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": model_id is not None}

@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [{
            "id": "fastllm-qwen3-coder",
            "object": "model",
            "created": 0,
            "owned_by": "fastllm"
        }]
    }

if __name__ == "__main__":
    # Set device map - 8 GPUs pipeline parallel
    # NOTE: TP mode (multicuda key) has known bugs with Qwen3-Next attention on this HW.
    # Fixes applied: weight-too-small splitting check, cudaMemcpyPeer, replicated fallback.
    # Remaining issues: MultiCudaMergeAttention thread sync for packed QKV attention.
    devs = [f'cuda:{i}' for i in range(8)]
    lns = [len(d.encode()) for d in devs]
    all_devs = ''.join(devs).encode()
    flib.set_device_map(8, (ctypes.c_int * 8)(*lns), all_devs, (ctypes.c_int * 8)(*([1] * 8)))
    flib.set_moe_device_map(8, (ctypes.c_int * 8)(*lns), all_devs, (ctypes.c_int * 8)(*([1] * 8)))

    # Load model
    print(f"Loading model from {MODEL_PATH}...", flush=True)
    t0 = time.time()
    model_id = flib.create_llm_model_fromhf(
        MODEL_PATH.encode(), FLOAT16, -1, False, ''.encode(),
        False, 0, -1, ''.encode()
    )
    print(f"Model loaded in {time.time() - t0:.0f}s, id={model_id}", flush=True)

    # Start server
    print("Starting HTTP server on port 18080...", flush=True)
    uvicorn.run(app, host="0.0.0.0", port=18080, log_level="info")
