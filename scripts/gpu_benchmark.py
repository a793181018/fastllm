#!/usr/bin/env python3
"""
GPU-monitored inference benchmark for Qwen3-Coder-Next with P100X8 Tensor Parallelism.

Uses the raw C API (matching simple_server.py) for reliable model loading,
with GPU monitoring during prefill and decode phases.
"""

import ctypes
import os
import sys
import time
import json
import threading
import subprocess
import base64
from pathlib import Path
from io import BytesIO
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Paths ───────────────────────────────────────────────────────────────
REPO_ROOT = Path("/home/heipi/DiskNvme/GitProject/fastllm")
MODEL_DIR = str(REPO_ROOT / "Model" / "Qwen3-Coder-Next-Opus-4.6-Reasoning-Distilled-gguf")
INFO_DIR = REPO_ROOT / "Info"
INFO_DIR.mkdir(parents=True, exist_ok=True)

# Ensure NCCL and system libstdc++ are available (mirrors simple_server.py)
_nccl_paths = [
    "/home/heipi/anaconda3/lib/python3.12/site-packages/nvidia/nccl/lib",
    "/home/heipi/anaconda3/lib/python3.11/site-packages/nvidia/nccl/lib",
]
for _p in _nccl_paths:
    if os.path.isdir(_p):
        os.environ.setdefault("LD_LIBRARY_PATH", "")
        os.environ["LD_LIBRARY_PATH"] = _p + ":" + os.environ["LD_LIBRARY_PATH"]

_sys_stdcpp = "/usr/lib/x86_64-linux-gnu/libstdc++.so.6"
if os.path.isfile(_sys_stdcpp):
    os.environ.setdefault("LD_PRELOAD", "")
    if _sys_stdcpp not in os.environ.get("LD_PRELOAD", ""):
        os.environ["LD_PRELOAD"] = _sys_stdcpp + (":" + os.environ["LD_PRELOAD"] if os.environ["LD_PRELOAD"] else "")

from ftllm.llm import fastllm_lib as flib

# ── Constants ───────────────────────────────────────────────────────────
FLOAT16 = 7
TOKEN_LENGTHS = [4096, 8192, 16384, 32768]
MAX_OUTPUT_TOKENS = 256
GPU_COUNT = 8
GPU_POLL_INTERVAL = 0.1  # seconds

# ── GPU Monitoring ──────────────────────────────────────────────────────

class GPUMonitor:
    """Background GPU utilization monitor using nvidia-smi."""

    def __init__(self, gpu_count=GPU_COUNT, interval=GPU_POLL_INTERVAL):
        self.gpu_count = gpu_count
        self.interval = interval
        self._stop = threading.Event()
        self._thread = None
        self.data = []  # list of (timestamp, [gpu0_util, ..., gpu7_util])

    def _poll(self):
        while not self._stop.is_set():
            t = time.time()
            try:
                result = subprocess.run(
                    ["nvidia-smi", "--query-gpu=utilization.gpu",
                     "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=5,
                )
                utils = [int(line.strip()) for line in result.stdout.strip().split("\n") if line.strip()]
                if len(utils) == self.gpu_count:
                    self.data.append((t, utils))
            except Exception:
                pass
            self._stop.wait(self.interval)

    def start(self):
        self._stop.clear()
        self.data.clear()
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        return list(self.data)

    def get_data_copy(self):
        """Return a copy of the current data and clear it."""
        data = list(self.data)
        self.data.clear()
        return data


# ── Prompt Construction ─────────────────────────────────────────────────

def build_prompt_of_length(model_id, target_tokens):
    """Build a prompt with approximately `target_tokens` tokens using the raw tokenizer."""
    unit = (
        "人工智能是计算机科学的一个重要分支，它研究如何使计算机能够像人类一样思考、学习和解决问题。"
        "深度学习作为人工智能的核心技术之一，通过多层神经网络来模拟人脑的学习过程。"
        "大语言模型的发展为自然语言处理带来了革命性的突破，使得机器能够更好地理解和生成人类语言。"
    )

    # Encode the repeating unit
    unit_encoded = token_encode(model_id, unit)
    unit_len = len(unit_encoded)

    # Build approximately target_tokens worth of content
    repeat_count = (target_tokens // unit_len) + 2
    parts = []
    for i in range(repeat_count):
        parts.append(f"[ctx{i:06d}]{unit}")
    full_text = "".join(parts)

    tokens = token_encode(model_id, full_text)
    if len(tokens) > target_tokens:
        tokens = tokens[:target_tokens]
    elif len(tokens) < target_tokens:
        # Pad with more repetitions
        while len(tokens) < target_tokens:
            remaining = target_tokens - len(tokens)
            more = token_encode(model_id, unit)
            tokens.extend(more[:remaining])

    # Append the question suffix
    question_tokens = token_encode(model_id, "\n\n请基于以上上下文，总结人工智能的主要特点。")
    tokens.extend(question_tokens)

    return tokens[:target_tokens]


def token_encode(model_id, text):
    """Encode text to token IDs using the fastllm C API."""
    buf_size = max(len(text) * 2, 4096)
    while True:
        buf = (ctypes.c_int * buf_size)()
        n = flib.token_encode_string(model_id, text.encode(), buf_size, buf)
        if n < 0:
            raise RuntimeError(f"token_encode_string failed for text length {len(text)}")
        if n <= buf_size:
            return [buf[i] for i in range(n)]
        buf_size = n + 1024  # retry with larger buffer


def token_decode(model_id, token_id):
    """Decode a single token ID to string."""
    buf = (ctypes.c_char * 4096)()
    rlen = flib.token_decode(model_id, token_id, 4096, buf)
    if rlen == 0:
        return buf.value.decode("utf-8", errors="replace")
    elif rlen > 0:
        buf2 = (ctypes.c_char * rlen)()
        flib.token_decode(model_id, token_id, rlen, buf2)
        return buf2.value.decode("utf-8", errors="replace")
    return ""


# ── Chart Generation ────────────────────────────────────────────────────

def generate_html_chart(prefill_data, decode_data, token_length, report, output_path):
    """Generate an HTML page with GPU utilization curves for prefill and decode phases."""

    fig, axes = plt.subplots(2, 1, figsize=(16, 10), sharex=False)
    fig.suptitle(
        f"P100×8 GPU Utilization — Qwen3-Coder-Next GGUF — {token_length} Token Context",
        fontsize=14, fontweight="bold",
    )

    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
              "#9467bd", "#8c564b", "#e377c2", "#7f7f7f"]

    # ── Prefill chart ──
    ax = axes[0]
    if prefill_data and len(prefill_data) > 1:
        t0 = prefill_data[0][0]
        times = [d[0] - t0 for d in prefill_data]
        gpu_utils = {i: [] for i in range(GPU_COUNT)}
        for _, utils in prefill_data:
            for i in range(GPU_COUNT):
                gpu_utils[i].append(utils[i])
        for i in range(GPU_COUNT):
            ax.plot(times, gpu_utils[i], color=colors[i], linewidth=1.0,
                    alpha=0.85, label=f"GPU {i}")
        avg = [sum(gpu_utils[i][j] for i in range(GPU_COUNT)) / GPU_COUNT for j in range(len(times))]
        ax.plot(times, avg, color="black", linewidth=2.5, linestyle="--",
                label="GPU Avg", zorder=10)
        prefill_dur = prefill_data[-1][0] - prefill_data[0][0]
        ax.set_title(f"Prefill Phase ({len(prefill_data)} samples, {prefill_dur:.1f}s)")
        ax.set_ylabel("GPU Utilization (%)")
        ax.set_ylim(0, 105)
        ax.legend(loc="upper right", fontsize=8, ncol=4)
        ax.grid(True, alpha=0.3)
    else:
        ax.set_title("Prefill Phase (insufficient data points)")
        ax.set_ylabel("GPU Utilization (%)")

    # ── Decode chart ──
    ax = axes[1]
    if decode_data and len(decode_data) > 1:
        t0 = decode_data[0][0]
        times = [d[0] - t0 for d in decode_data]
        gpu_utils = {i: [] for i in range(GPU_COUNT)}
        for _, utils in decode_data:
            for i in range(GPU_COUNT):
                gpu_utils[i].append(utils[i])
        for i in range(GPU_COUNT):
            ax.plot(times, gpu_utils[i], color=colors[i], linewidth=1.0,
                    alpha=0.85, label=f"GPU {i}")
        avg = [sum(gpu_utils[i][j] for i in range(GPU_COUNT)) / GPU_COUNT for j in range(len(times))]
        ax.plot(times, avg, color="black", linewidth=2.5, linestyle="--",
                label="GPU Avg", zorder=10)
        decode_dur = decode_data[-1][0] - decode_data[0][0]
        ax.set_title(f"Decode Phase ({len(decode_data)} samples, {decode_dur:.1f}s)")
        ax.set_xlabel("Time (seconds)")
        ax.set_ylabel("GPU Utilization (%)")
        ax.set_ylim(0, 105)
        ax.legend(loc="upper right", fontsize=8, ncol=4)
        ax.grid(True, alpha=0.3)
    else:
        ax.set_title("Decode Phase (insufficient data points)")
        ax.set_xlabel("Time (seconds)")
        ax.set_ylabel("GPU Utilization (%)")

    # ── Summary text ──
    summary_lines = [
        f"Context: {token_length} tokens | Prompt: {report.get('prompt_tokens', 'N/A')} | Completion: {report.get('completion_tokens', 'N/A')}",
        f"Prefill: {report.get('prefill_speed_tok_s', 0):.1f} tok/s | Decode: {report.get('decode_speed_tok_s', 0):.1f} tok/s | TTFT: {report.get('ttft_s', 0):.2f}s",
        f"GPU Prefill — Avg: {report.get('gpu_avg_prefill', 0):.1f}% Peak: {report.get('gpu_peak_prefill', 0):.1f}%",
        f"GPU Decode  — Avg: {report.get('gpu_avg_decode', 0):.1f}% Peak: {report.get('gpu_peak_decode', 0):.1f}%",
    ]
    fig.text(0.02, 0.01, "\n".join(summary_lines), fontfamily="monospace",
             fontsize=9, verticalalignment="bottom",
             bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))

    plt.tight_layout(rect=[0, 0.12, 1, 0.96])

    # Save as base64 PNG in HTML
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    buf.seek(0)
    img_b64 = base64.b64encode(buf.read()).decode("utf-8")
    plt.close(fig)

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>GPU Utilization — {token_length} Token Context</title>
<style>
  body {{ font-family: 'Segoe UI', Arial, sans-serif; margin: 0; padding: 20px;
         background: #1a1a2e; color: #e0e0e0; }}
  h1 {{ text-align: center; color: #e94560; }}
  .chart-container {{ max-width: 1400px; margin: 0 auto; }}
  .chart-container img {{ width: 100%; height: auto; border-radius: 8px; box-shadow: 0 4px 20px rgba(0,0,0,0.5); }}
  .stats {{ max-width: 1400px; margin: 20px auto; display: grid;
            grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 16px; }}
  .stat-card {{ background: #16213e; border-radius: 8px; padding: 16px;
                border-left: 4px solid #e94560; }}
  .stat-card h3 {{ margin: 0 0 8px 0; color: #e94560; font-size: 14px; text-transform: uppercase; }}
  .stat-card .value {{ font-size: 28px; font-weight: bold; }}
  .stat-card .unit {{ font-size: 14px; color: #aaa; }}
  table {{ width: 100%; max-width: 1400px; margin: 20px auto; border-collapse: collapse; }}
  th, td {{ padding: 10px 14px; text-align: left; border-bottom: 1px solid #333; }}
  th {{ background: #16213e; color: #e94560; }}
  tr:hover {{ background: rgba(233,69,96,0.1); }}
  .timestamp {{ text-align: center; color: #888; margin-top: 20px; font-size: 12px; }}
</style>
</head>
<body>
<h1>P100×8 GPU Utilization — Qwen3-Coder-Next GGUF — {token_length} Token Context</h1>
<div class="chart-container"><img src="data:image/png;base64,{img_b64}" alt="GPU Utilization Chart"></div>

<h2 style="max-width:1400px;margin:20px auto;">Performance Metrics</h2>
<div class="stats">
  <div class="stat-card"><h3>Prefill Speed</h3><div class="value">{report.get('prefill_speed_tok_s', 0):.1f} <span class="unit">tok/s</span></div></div>
  <div class="stat-card"><h3>Decode Speed</h3><div class="value">{report.get('decode_speed_tok_s', 0):.1f} <span class="unit">tok/s</span></div></div>
  <div class="stat-card"><h3>Time to First Token</h3><div class="value">{report.get('ttft_s', 0):.2f} <span class="unit">s</span></div></div>
  <div class="stat-card"><h3>GPU Avg Util (Prefill)</h3><div class="value">{report.get('gpu_avg_prefill', 0):.1f} <span class="unit">%</span></div></div>
  <div class="stat-card"><h3>GPU Peak Util (Prefill)</h3><div class="value">{report.get('gpu_peak_prefill', 0):.1f} <span class="unit">%</span></div></div>
  <div class="stat-card"><h3>GPU Avg Util (Decode)</h3><div class="value">{report.get('gpu_avg_decode', 0):.1f} <span class="unit">%</span></div></div>
  <div class="stat-card"><h3>GPU Peak Util (Decode)</h3><div class="value">{report.get('gpu_peak_decode', 0):.1f} <span class="unit">%</span></div></div>
  <div class="stat-card"><h3>Prompt Tokens</h3><div class="value">{report.get('prompt_tokens', 'N/A')} <span class="unit">tokens</span></div></div>
  <div class="stat-card"><h3>Completion Tokens</h3><div class="value">{report.get('completion_tokens', 'N/A')} <span class="unit">tokens</span></div></div>
</div>

<h2 style="max-width:1400px;margin:20px auto;">Per-GPU Utilization</h2>
<table>
  <tr><th>GPU</th><th>Avg Prefill (%)</th><th>Peak Prefill (%)</th><th>Avg Decode (%)</th><th>Peak Decode (%)</th></tr>
"""
    for i in range(GPU_COUNT):
        html += (
            f"  <tr><td>GPU {i}</td>"
            f"<td>{report.get(f'gpu{i}_avg_prefill', 0):.1f}</td>"
            f"<td>{report.get(f'gpu{i}_peak_prefill', 0):.1f}</td>"
            f"<td>{report.get(f'gpu{i}_avg_decode', 0):.1f}</td>"
            f"<td>{report.get(f'gpu{i}_peak_decode', 0):.1f}</td></tr>\n"
        )
    html += "</table>\n"
    html += f"<div class='timestamp'>Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</div>\n"
    html += "</body>\n</html>"

    output_path.write_text(html, encoding="utf-8")
    print(f"  Chart saved to: {output_path}")


# ── GPU Stats Helper ────────────────────────────────────────────────────

def compute_gpu_stats(gpu_list):
    """Compute average, peak, and per-GPU stats from GPU monitoring data."""
    if not gpu_list:
        return {"avg": 0, "peak": 0, "per_gpu_avg": [0]*GPU_COUNT, "per_gpu_peak": [0]*GPU_COUNT}
    all_utils = [u for _, utils in gpu_list for u in utils]
    avg = sum(all_utils) / len(all_utils) if all_utils else 0
    peak = max(all_utils) if all_utils else 0
    per_gpu_avg = []
    per_gpu_peak = []
    for i in range(GPU_COUNT):
        gu = [utils[i] for _, utils in gpu_list]
        per_gpu_avg.append(sum(gu) / len(gu) if gu else 0)
        per_gpu_peak.append(max(gu) if gu else 0)
    return {"avg": avg, "peak": peak, "per_gpu_avg": per_gpu_avg, "per_gpu_peak": per_gpu_peak}


# ── Single Test ─────────────────────────────────────────────────────────

def run_single_test(model_id, token_length, monitor: GPUMonitor):
    """Run one inference test with two separate GPU monitoring sessions for prefill and decode."""
    print(f"\n{'='*60}")
    print(f"Test: {token_length} token context")
    print(f"{'='*60}")

    # Build prompt
    print(f"  Building prompt of ~{token_length} tokens...")
    prompt_tokens = build_prompt_of_length(model_id, token_length)
    actual_prompt_len = len(prompt_tokens)
    print(f"  Actual prompt length: {actual_prompt_len} tokens")

    # ── Phase 1: Prefill ──
    # Start GPU monitoring BEFORE launching inference, so prefill GPU usage is captured
    monitor.start()
    time.sleep(0.3)  # let monitor collect a couple of baseline samples

    print(f"  Launching inference (max_output={MAX_OUTPUT_TOKENS})...")
    t_launch = time.perf_counter()
    handle = flib.launch_response_llm_model(
        model_id,
        len(prompt_tokens),
        (ctypes.c_int * len(prompt_tokens))(*prompt_tokens),
        MAX_OUTPUT_TOKENS,
        0,          # min_length
        False,      # do_sample
        0.8,        # top_p
        1,          # top_k
        1.0,        # temperature
        1.0,        # repeat_penalty
        False,      # flag
        0,          # stop_token_len
        ctypes.cast(ctypes.POINTER(ctypes.c_int)(), ctypes.POINTER(ctypes.c_int)),  # stop_token_list
    )

    # The first fetch_response_llm_model call blocks until prefill completes +
    # the first token is generated. The GPU monitor runs during this time.
    first_token = flib.fetch_response_llm_model(model_id, handle)
    t_first_token = time.perf_counter()

    # Stop prefill monitoring NOW and capture the data
    prefill_gpu = monitor.get_data_copy()

    # ── Phase 2: Decode ──
    # Now start monitoring the decode phase separately
    gen_tokens = []
    if first_token > -1:
        gen_tokens.append(first_token)

    while True:
        token = flib.fetch_response_llm_model(model_id, handle)
        if token <= -1:
            t_last_token = time.perf_counter()
            break
        gen_tokens.append(token)

    t_end = time.perf_counter()

    # Stop decode monitoring
    monitor.stop()
    decode_gpu = monitor.get_data_copy()

    # Calculate metrics
    ttft = t_first_token - t_launch
    decode_time = t_last_token - t_first_token
    total_time = t_end - t_launch

    prefill_speed = actual_prompt_len / ttft if ttft > 0 else 0
    decode_speed = len(gen_tokens) / decode_time if decode_time > 0 else 0

    # Compute GPU stats from each independent session
    prefill_stats = compute_gpu_stats(prefill_gpu)
    decode_stats = compute_gpu_stats(decode_gpu)

    report = {
        "token_length_target": token_length,
        "prompt_tokens": actual_prompt_len,
        "completion_tokens": len(gen_tokens),
        "ttft_s": round(ttft, 3),
        "decode_time_s": round(decode_time, 3),
        "total_time_s": round(total_time, 3),
        "prefill_speed_tok_s": round(prefill_speed, 1),
        "decode_speed_tok_s": round(decode_speed, 1),
        "gpu_avg_prefill": round(prefill_stats["avg"], 1),
        "gpu_peak_prefill": round(prefill_stats["peak"], 1),
        "gpu_avg_decode": round(decode_stats["avg"], 1),
        "gpu_peak_decode": round(decode_stats["peak"], 1),
        "prefill_samples": len(prefill_gpu),
        "decode_samples": len(decode_gpu),
    }
    for i in range(GPU_COUNT):
        report[f"gpu{i}_avg_prefill"] = round(prefill_stats["per_gpu_avg"][i], 1)
        report[f"gpu{i}_peak_prefill"] = round(prefill_stats["per_gpu_peak"][i], 1)
        report[f"gpu{i}_avg_decode"] = round(decode_stats["per_gpu_avg"][i], 1)
        report[f"gpu{i}_peak_decode"] = round(decode_stats["per_gpu_peak"][i], 1)

    # Print summary
    print(f"  Prompt: {actual_prompt_len} tokens, Completion: {len(gen_tokens)} tokens")
    print(f"  TTFT (prefill): {ttft:.3f}s → {prefill_speed:.1f} tok/s")
    print(f"  Decode: {decode_time:.3f}s → {decode_speed:.1f} tok/s")
    print(f"  GPU Prefill — Avg: {prefill_stats['avg']:.1f}%, Peak: {prefill_stats['peak']:.1f}%")
    print(f"  GPU Decode  — Avg: {decode_stats['avg']:.1f}%, Peak: {decode_stats['peak']:.1f}%")

    # Decode and print a preview of the output
    output_preview = ""
    for tid in gen_tokens[:20]:
        output_preview += token_decode(model_id, tid)
    print(f"  Output preview: {output_preview}...")

    return report, prefill_gpu, decode_gpu


# ── Main ────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("GPU-Monitored Inference Benchmark (Raw C API)")
    print(f"Model: {MODEL_DIR}")
    print(f"GPUs: {GPU_COUNT}x Tesla P100-PCIE-16GB")
    print(f"Token lengths: {TOKEN_LENGTHS}")
    print(f"Max output tokens: {MAX_OUTPUT_TOKENS}")
    print("=" * 60)

    # ── Setup device map (8-GPU TP, same as simple_server.py) ──
    devs = [f"cuda:{i}" for i in range(GPU_COUNT)]
    lns = [len(d.encode()) for d in devs]
    all_devs = "".join(devs).encode()
    print(f"Setting device map: {devs}")
    flib.set_device_map(GPU_COUNT, (ctypes.c_int * GPU_COUNT)(*lns), all_devs,
                        (ctypes.c_int * GPU_COUNT)(*([1] * GPU_COUNT)))
    flib.set_moe_device_map(GPU_COUNT, (ctypes.c_int * GPU_COUNT)(*lns), all_devs,
                            (ctypes.c_int * GPU_COUNT)(*([1] * GPU_COUNT)))

    # ── Load model (exact same call as simple_server.py) ──
    print(f"\nLoading model from {MODEL_DIR}...")
    print("(This may take ~12 minutes for the Qwen3-Coder-Next model)")
    t0 = time.time()
    model_id = flib.create_llm_model_fromhf(
        MODEL_DIR.encode(),
        FLOAT16,
        -1,          # int4g_groupcnt: -1 means not used
        False,       # skip_tokenizer
        "".encode(), # lora path
        False,       # use_moe_dtype
        0,           # moe_dtype
        -1,          # moe_int4g_groupcnt
        "".encode(), # dtype_config
    )
    print(f"Model loaded in {(time.time() - t0) / 60:.1f} minutes, id={model_id}")

    # ── Warmup ──
    print("\nRunning warmup inference...")
    warmup_text = "你好，请用中文回答。人工智能是什么？"
    warmup_tokens = token_encode(model_id, warmup_text)
    n = len(warmup_tokens)
    handle = flib.launch_response_llm_model(
        model_id, n, (ctypes.c_int * n)(*warmup_tokens),
        32, 0, False, 0.8, 1, 1.0, 1.0, False,
        0, ctypes.cast(ctypes.POINTER(ctypes.c_int)(), ctypes.POINTER(ctypes.c_int)),
    )
    warmup_output = []
    while True:
        token = flib.fetch_response_llm_model(model_id, handle)
        if token <= -1:
            break
        warmup_output.append(token)
    warmup_text_out = "".join(token_decode(model_id, t) for t in warmup_output)
    print(f"Warmup complete. Output: {warmup_text_out}")

    # ── Run tests ──
    monitor = GPUMonitor()
    all_reports = []

    for tl in TOKEN_LENGTHS:
        print(f"\n{'#'*60}")
        print(f"# Token Length: {tl}")
        print(f"{'#'*60}")

        report, prefill_gpu, decode_gpu = run_single_test(model_id, tl, monitor)
        all_reports.append(report)

        # Generate HTML chart
        html_path = INFO_DIR / f"Qwen3-Coder-Next-GGUF模型推理测试GPU利用率曲线图_{tl}.html"
        generate_html_chart(prefill_gpu, decode_gpu, tl, report, html_path)

    # ── Generate MD report ──
    md_path = INFO_DIR / "初始P100X8张量并行Qwen3-Coder-Next-GGUF模型推理测试数据.md"
    lines = [
        "# 初始P100X8张量并行 Qwen3-Coder-Next-GGUF 模型推理测试数据",
        "",
        f"> 测试时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  ",
        f"> 硬件: 8× NVIDIA Tesla P100-PCIE-16GB  ",
        f"> 模型: Qwen3-Coder-Next (Q5-K-M GGUF)  ",
        f"> 推理框架: fastllm (张量并行)  ",
        f"> 测试输出 token 数: {MAX_OUTPUT_TOKENS}  ",
        "",
        "## 汇总",
        "",
        "| 上下文长度 (tokens) | Prefill 速度 (tok/s) | Decode 速度 (tok/s) | TTFT (s) | GPU 平均使用率 (prefill) | GPU 峰值使用率 (prefill) | GPU 平均使用率 (decode) | GPU 峰值使用率 (decode) |",
        "|---------------------|----------------------|---------------------|----------|--------------------------|--------------------------|-------------------------|-------------------------|",
    ]
    for r in all_reports:
        lines.append(
            f"| {r['token_length_target']} "
            f"| {r['prefill_speed_tok_s']:.1f} "
            f"| {r['decode_speed_tok_s']:.1f} "
            f"| {r['ttft_s']:.2f} "
            f"| {r['gpu_avg_prefill']:.1f}% "
            f"| {r['gpu_peak_prefill']:.1f}% "
            f"| {r['gpu_avg_decode']:.1f}% "
            f"| {r['gpu_peak_decode']:.1f}% |"
        )

    lines += ["", "## 详细数据", ""]

    for r in all_reports:
        tl = r["token_length_target"]
        lines += [
            f"### {tl} Token 上下文",
            "",
            f"- **Prompt Tokens**: {r['prompt_tokens']}",
            f"- **Completion Tokens**: {r['completion_tokens']}",
            f"- **TTFT (Prefill 耗时)**: {r['ttft_s']:.3f}s",
            f"- **Decode 耗时**: {r['decode_time_s']:.3f}s",
            f"- **总耗时**: {r['total_time_s']:.3f}s",
            f"- **Prefill 速度**: {r['prefill_speed_tok_s']:.1f} tok/s",
            f"- **Decode 速度**: {r['decode_speed_tok_s']:.1f} tok/s",
            "",
            "#### GPU 使用率 (Prefill 阶段)",
            "",
            "| GPU | 平均使用率 | 峰值使用率 |",
            "|-----|-----------|-----------|",
        ]
        for i in range(GPU_COUNT):
            lines.append(f"| GPU {i} | {r[f'gpu{i}_avg_prefill']:.1f}% | {r[f'gpu{i}_peak_prefill']:.1f}% |")
        lines.append(f"| **全部平均** | **{r['gpu_avg_prefill']:.1f}%** | **{r['gpu_peak_prefill']:.1f}%** |")
        lines += [
            "",
            "#### GPU 使用率 (Decode 阶段)",
            "",
            "| GPU | 平均使用率 | 峰值使用率 |",
            "|-----|-----------|-----------|",
        ]
        for i in range(GPU_COUNT):
            lines.append(f"| GPU {i} | {r[f'gpu{i}_avg_decode']:.1f}% | {r[f'gpu{i}_peak_decode']:.1f}% |")
        lines.append(f"| **全部平均** | **{r['gpu_avg_decode']:.1f}%** | **{r['gpu_peak_decode']:.1f}%** |")
        lines += [
            "",
            f"图表: [GPU利用率曲线图_{tl}.html](Qwen3-Coder-Next-GGUF模型推理测试GPU利用率曲线图_{tl}.html)",
            "",
        ]

    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nReport saved to: {md_path}")

    # Print final summary
    print("\n" + "=" * 60)
    print("FINAL SUMMARY")
    print("=" * 60)
    header = f"{'Tokens':<10} {'Prefill(tok/s)':<18} {'Decode(tok/s)':<18} {'GPU Avg(Pre)':<15} {'GPU Peak(Pre)':<15}"
    print(header)
    print("-" * len(header))
    for r in all_reports:
        print(
            f"{r['token_length_target']:<10} "
            f"{r['prefill_speed_tok_s']:<18.1f} "
            f"{r['decode_speed_tok_s']:<18.1f} "
            f"{r['gpu_avg_prefill']:<15.1f} "
            f"{r['gpu_peak_prefill']:<15.1f}"
        )
    print("=" * 60)
    print("All tests complete.")


if __name__ == "__main__":
    main()
