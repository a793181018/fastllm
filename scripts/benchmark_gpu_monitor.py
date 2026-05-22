#!/usr/bin/env python3
"""
Qwen3-Coder-Next GGUF 模型推理GPU利用率测试脚本
- 8x P100 张量并行
- 测试 4096, 8192, 16384, 32768 token 长度
- 分别监控 prefill 和 decode 阶段的 GPU 利用率
- 生成 HTML 曲线图
"""
import sys
import os
import time
import json
import threading
import signal
from datetime import datetime

# Add ftllm to path
sys.path.insert(0, "/home/heipi/anaconda3/envs/ftllm/lib/python3.11/site-packages")

import pynvml

# ============================================================
# GPU Monitor (background thread with high-frequency polling)
# ============================================================
class GPUMonitor:
    def __init__(self, gpu_indices=None, poll_interval_ms=50):
        pynvml.nvmlInit()
        self.gpu_indices = gpu_indices or list(range(8))
        self.num_gpus = len(self.gpu_indices)
        self.poll_interval = poll_interval_ms / 1000.0
        self.samples = []  # list of (timestamp, phase, [util_gpu0, util_gpu1, ...])
        self._running = False
        self._thread = None
        self._current_phase = "idle"
        self._lock = threading.Lock()

    def set_phase(self, phase: str):
        with self._lock:
            self._current_phase = phase

    def _poll_gpu_utilization(self):
        utils = []
        for idx in self.gpu_indices:
            try:
                handle = pynvml.nvmlDeviceGetHandleByIndex(idx)
                util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                utils.append(util.gpu)
            except Exception:
                utils.append(0.0)
        return utils

    def _run(self):
        t0 = time.time()
        while self._running:
            t = time.time() - t0
            with self._lock:
                phase = self._current_phase
            utils = self._poll_gpu_utilization()
            self.samples.append((t, phase, utils))
            time.sleep(self.poll_interval)

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)
        pynvml.nvmlShutdown()

    def get_phase_samples(self, phase: str):
        return [(t, u) for t, p, u in self.samples if p == phase]


# ============================================================
# Prompt generation (exact token count)
# ============================================================
def generate_prompt_with_tokens(tokenizer, target_tokens: int, prefix: str = "") -> str:
    """Generate a prompt with approximately target_tokens tokens."""
    # Use a diverse paragraph that tokenizes well for Qwen models
    sample_text = (
        "人工智能技术正在快速发展，深度学习模型在各个领域取得了显著的成果。"
        "从自然语言处理到计算机视觉，从语音识别到自动驾驶，AI的应用范围不断扩大。"
        "大语言模型的出现更是推动了整个行业的发展，使得机器能够更好地理解和生成自然语言。"
        "研究人员不断探索新的架构和训练方法，以提高模型的性能和效率。"
        "在硬件方面，GPU和专用AI芯片的进步为大规模模型的训练和推理提供了强大的算力支持。"
        "同时，模型量化和压缩技术的发展使得大模型能够在资源受限的设备上运行。"
        "未来，人工智能将继续深入各行各业，推动社会进步和经济发展。"
        "我们需要关注AI安全和伦理问题，确保技术发展造福人类。"
        "国际合作在AI领域变得越来越重要，各国研究人员共同努力解决全球性挑战。"
        "The development of artificial intelligence is accelerating rapidly. "
        "Deep learning models have achieved remarkable results in various fields. "
        "From natural language processing to computer vision, from speech recognition to autonomous driving, "
        "the scope of AI applications continues to expand. Large language models have further driven "
        "the industry's development, enabling machines to better understand and generate natural language. "
        "Researchers are constantly exploring new architectures and training methods to improve model performance. "
        "On the hardware side, advances in GPUs and specialized AI chips provide powerful computing support. "
        "Quantum computing represents another frontier that may revolutionize how we process information. "
        "Machine learning algorithms are becoming more sophisticated and efficient over time. "
        "Data privacy and security remain critical concerns in the AI ecosystem. "
        "Edge computing brings AI capabilities directly to devices at the network periphery. "
    )
    # Repeat until we have enough tokens
    result = prefix
    while True:
        tokens = tokenizer.encode(result)
        if len(tokens) >= target_tokens:
            break
        result += sample_text
    # Trim to exact token count
    tokens = tokenizer.encode(result)
    result = tokenizer.decode(tokens[:target_tokens])
    return result


# ============================================================
# HTML Chart Generator
# ============================================================
def generate_html_chart(token_length: int, samples_prefill: list, samples_decode: list,
                        num_gpus: int, output_path: str):
    """
    Generate an HTML file with separate prefill and decode GPU utilization charts.
    samples_prefill / samples_decode: list of (time_seconds, [util_gpu0, ..., util_gpu7])
    """
    # Prepare data for JSON embedding
    prefill_times = [s[0] for s in samples_prefill]
    prefill_utils_list = [[s[1][i] for s in samples_prefill] for i in range(num_gpus)]
    decode_times = [s[0] for s in samples_decode]
    decode_utils_list = [[s[1][i] for s in samples_decode] for i in range(num_gpus)]

    # Compute stats
    avg_util_per_gpu = []
    max_util_per_gpu = []
    for i in range(num_gpus):
        all_utils = [s[1][i] for s in samples_prefill + samples_decode]
        avg_util_per_gpu.append(round(sum(all_utils) / len(all_utils), 1) if all_utils else 0)
        max_util_per_gpu.append(round(max(all_utils), 1) if all_utils else 0)

    # Pre-build JS series arrays
    def build_series(times_list, utils_list):
        lines = []
        for i in range(num_gpus):
            name = "GPU%d" % i
            data = json.dumps(utils_list[i])
            color_idx = i
            lines.append("  {name: '%s', type: 'line', data: %s, "
                         "smooth: true, symbol: 'none', "
                         "lineStyle: {color: colors[%d], width: 1.5}, "
                         "areaStyle: {color: colors[%d], opacity: 0.1}}" % (
                             name, data, color_idx, color_idx))
        return ",\n".join(lines)

    prefill_series_js = build_series(prefill_times, prefill_utils_list)
    decode_series_js = build_series(decode_times, decode_utils_list)

    prefill_times_json = json.dumps(prefill_times)
    decode_times_json = json.dumps(decode_times)
    legend_names = ", ".join("'GPU%d'" % i for i in range(num_gpus))

    # Stats cards
    stats_cards = []
    for i in range(num_gpus):
        stats_cards.append(
            "'<div class=\"stat-card\"><div class=\"label\">GPU%d 平均</div>"
            "<div class=\"value\">%.1f%%</div>"
            "<div class=\"sub\">峰值 %.1f%%</div></div>'" % (
                i, avg_util_per_gpu[i], max_util_per_gpu[i]))
    stats_html_js = ",\n".join(stats_cards)

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    html = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>GPU利用率曲线图 - %(token_length)d Tokens</title>
<script src="https://cdn.jsdelivr.net/npm/echarts@5.5.0/dist/echarts.min.js"></script>
<style>
  body { font-family: 'Segoe UI', 'Microsoft YaHei', sans-serif; margin: 0; padding: 20px; background: #1a1a2e; color: #e0e0e0; }
  h1 { text-align: center; color: #00d4ff; margin-bottom: 5px; }
  .subtitle { text-align: center; color: #888; margin-bottom: 30px; font-size: 14px; }
  .chart-container { display: flex; flex-wrap: wrap; gap: 20px; justify-content: center; }
  .chart-box { background: #16213e; border-radius: 12px; padding: 15px; box-shadow: 0 4px 20px rgba(0,0,0,0.3); }
  .chart-box h2 { color: #00d4ff; text-align: center; margin: 0 0 10px 0; font-size: 18px; }
  .chart { width: 700px; height: 450px; }
  .stats { display: flex; flex-wrap: wrap; gap: 15px; justify-content: center; margin-top: 20px; }
  .stat-card { background: #16213e; border-radius: 8px; padding: 12px 20px; text-align: center; min-width: 100px; }
  .stat-card .label { color: #888; font-size: 11px; }
  .stat-card .value { color: #00d4ff; font-size: 20px; font-weight: bold; }
  .stat-card .sub { color: #e94560; font-size: 12px; }
  @media (max-width: 1500px) { .chart-box { width: 100%%; } .chart { width: 100%%; } }
</style>
</head>
<body>
<h1>Qwen3-Coder-Next Q5-K-M &middot; 8x P100 张量并行</h1>
<div class="subtitle">推理测试 — %(token_length)d Tokens | 生成时间: %(now_str)s</div>

<div class="stats" id="stats"></div>

<div class="chart-container">
  <div class="chart-box">
    <h2>Prefill 阶段 GPU 利用率</h2>
    <div class="chart" id="chart-prefill"></div>
  </div>
  <div class="chart-box">
    <h2>Decode 阶段 GPU 利用率</h2>
    <div class="chart" id="chart-decode"></div>
  </div>
</div>

<script>
const colors = ['#00d4ff','#e94560','#0f3460','#16c79a','#f5a623','#8b5cf6','#ec4899','#f97316'];

// -- Prefill chart --
const prefillTimes = %(prefill_times)s;
const prefillSeries = [
%(prefill_series)s
];

const prefillChart = echarts.init(document.getElementById('chart-prefill'));
prefillChart.setOption({
  tooltip: {trigger: 'axis'},
  legend: {data: [%(legend_names)s], textStyle: {color: '#ccc', fontSize: 11}, top: 5},
  grid: {left: 55, right: 20, top: 40, bottom: 45},
  xAxis: {type: 'category', data: prefillTimes.map(function(v,i) { return (i %% Math.ceil(prefillTimes.length/20) === 0 ? v.toFixed(2) : ''); }), axisLabel: {color: '#aaa', fontSize: 10, rotate: 30}, name: 'Time (s)', nameTextStyle: {color: '#aaa'}},
  yAxis: {type: 'value', min: 0, max: 100, axisLabel: {color: '#aaa', formatter: '{value}%%'}, name: 'Utilization (%%)', nameTextStyle: {color: '#aaa'}},
  series: prefillSeries
});

// -- Decode chart --
const decodeTimes = %(decode_times)s;
const decodeSeries = [
%(decode_series)s
];

const decodeChart = echarts.init(document.getElementById('chart-decode'));
decodeChart.setOption({
  tooltip: {trigger: 'axis'},
  legend: {data: [%(legend_names)s], textStyle: {color: '#ccc', fontSize: 11}, top: 5},
  grid: {left: 55, right: 20, top: 40, bottom: 45},
  xAxis: {type: 'category', data: decodeTimes.map(function(v,i) { return (i %% Math.ceil(decodeTimes.length/20) === 0 ? v.toFixed(2) : ''); }), axisLabel: {color: '#aaa', fontSize: 10, rotate: 30}, name: 'Time (s)', nameTextStyle: {color: '#aaa'}},
  yAxis: {type: 'value', min: 0, max: 100, axisLabel: {color: '#aaa', formatter: '{value}%%'}, name: 'Utilization (%%)', nameTextStyle: {color: '#aaa'}},
  series: decodeSeries
});

window.addEventListener('resize', function() { prefillChart.resize(); decodeChart.resize(); });

// Stats cards
const statsHTML = [
%(stats_html)s
].join('');
document.getElementById('stats').innerHTML = statsHTML;
</script>
</body>
</html>""" % {
        "token_length": token_length,
        "now_str": now_str,
        "prefill_times": prefill_times_json,
        "prefill_series": prefill_series_js,
        "decode_times": decode_times_json,
        "decode_series": decode_series_js,
        "legend_names": legend_names,
        "stats_html": stats_html_js,
    }

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html)
    print("  [Chart] Saved to %s" % output_path)


# ============================================================
# Main Benchmark
# ============================================================
def run_benchmark():
    import ftllm
    from ftllm import llm

    MODEL_PATH = "/home/heipi/DiskNvme/GitProject/fastllm/Model/Qwen3-Coder-Next-Opus-4.6-Reasoning-Distilled-gguf"
    INFO_DIR = "/home/heipi/DiskNvme/GitProject/fastllm/Info"
    NUM_GPUS = 8
    GENERATE_TOKENS = 256
    TOKEN_LENGTHS = [4096, 8192, 16384, 32768]

    # Setup device map for 8-GPU tensor parallelism
    device_map = {f"cuda:{i}": 1 for i in range(NUM_GPUS)}
    print(f"[Setup] Device map: {device_map}")

    llm.set_device_map(device_map)
    llm.set_cpu_threads(4)

    # Load model
    print(f"[Loading] Model from {MODEL_PATH}")
    t0 = time.time()
    model = llm.model(
        MODEL_PATH,
        dtype="float16",
        tokenizer_type="auto",
    )
    print(f"[Loading] Done in {time.time() - t0:.1f}s")

    # Warmup
    print("[Warmup] Running warmup inference...")
    warmup_prompt = "Hello, this is a warmup test. " * 50
    for _ in model.stream_response(warmup_prompt, max_length=32, do_sample=False):
        pass
    print("[Warmup] Complete")

    # Configure GPU monitor
    monitor = GPUMonitor(gpu_indices=list(range(NUM_GPUS)), poll_interval_ms=50)

    # Results storage
    results = []
    mkdir_success = os.system(f"mkdir -p '{INFO_DIR}'")

    for token_len in TOKEN_LENGTHS:
        print(f"\n{'='*70}")
        print(f"[Benchmark] Testing {token_len} tokens")
        print(f"{'='*70}")

        # Generate prompt
        print(f"  Generating prompt with ~{token_len} tokens...")
        prompt = generate_prompt_with_tokens(model, token_len, prefix="请详细分析和总结以下内容：\n\n")

        # Encode to verify
        input_ids = model.encode(prompt)
        actual_tokens = len(input_ids)
        print(f"  Actual prompt tokens: {actual_tokens}")

        # Run inference with GPU monitoring
        monitor.samples.clear()
        monitor.set_phase("prefill")
        monitor.start()

        # Track timing
        prefill_start = time.time()
        first_token_time = None
        all_tokens_times = []

        response_text = ""

        try:
            for chunk in model.stream_response(
                prompt,
                max_length=GENERATE_TOKENS,
                do_sample=False,
            ):
                now = time.time()
                if first_token_time is None:
                    first_token_time = now
                    prefill_end = now
                    monitor.set_phase("decode")
                all_tokens_times.append(now)
                response_text += chunk

            decode_end = time.time()
        finally:
            monitor.stop()

        # Count actual completion tokens using the tokenizer
        completion_tokens = len(model.encode(response_text)) if response_text else 0

        prefill_duration = first_token_time - prefill_start if first_token_time else 0
        decode_duration = decode_end - first_token_time if first_token_time else 0
        total_duration = decode_end - prefill_start

        # Extract prefill and decode samples
        prefill_samples = [(t, u) for t, p, u in monitor.samples if p == "prefill"]
        decode_samples = [(t, u) for t, p, u in monitor.samples if p == "decode"]

        # Compute stats
        prefill_speed = actual_tokens / prefill_duration if prefill_duration > 0 else 0
        decode_speed = completion_tokens / decode_duration if decode_duration > 0 else 0

        # GPU utilization stats (from all samples)
        all_utils_by_gpu = [[] for _ in range(NUM_GPUS)]
        for _, _, utils in monitor.samples:
            for i in range(NUM_GPUS):
                all_utils_by_gpu[i].append(utils[i])

        avg_utils = []
        max_utils = []
        for i in range(NUM_GPUS):
            gpu_samples = all_utils_by_gpu[i]
            avg_utils.append(round(sum(gpu_samples) / len(gpu_samples), 1) if gpu_samples else 0)
            max_utils.append(round(max(gpu_samples), 1) if gpu_samples else 0)

        # Print results
        print(f"\n  --- Results for {token_len} tokens ---")
        print(f"  Prompt tokens:     {actual_tokens}")
        print(f"  Completion tokens: {completion_tokens}")
        print(f"  Prefill time:      {prefill_duration:.3f}s")
        print(f"  Decode time:       {decode_duration:.3f}s")
        print(f"  Total time:        {total_duration:.3f}s")
        print(f"  Prefill speed:     {prefill_speed:.1f} tok/s")
        print(f"  Decode speed:      {decode_speed:.1f} tok/s")
        print(f"  GPU avg util:      {', '.join(f'{v}%' for v in avg_utils)}")
        print(f"  GPU max util:      {', '.join(f'{v}%' for v in max_utils)}")
        print(f"  GPU samples:       {len(monitor.samples)} total ({len(prefill_samples)} prefill, {len(decode_samples)} decode)")

        # Store result
        results.append({
            "token_len": token_len,
            "prompt_tokens": actual_tokens,
            "completion_tokens": completion_tokens,
            "prefill_time": prefill_duration,
            "decode_time": decode_duration,
            "total_time": total_duration,
            "prefill_speed": prefill_speed,
            "decode_speed": decode_speed,
            "avg_utils": avg_utils,
            "max_utils": max_utils,
        })

        # Generate HTML chart
        html_path = os.path.join(INFO_DIR, f"Qwen3-Coder-Next-GGUF模型推理测试GPU利用率曲线图_{token_len}.html")
        generate_html_chart(token_len, prefill_samples, decode_samples, NUM_GPUS, html_path)

        # Small pause between tests
        print(f"  Cooling down for 5 seconds...")
        time.sleep(5)

    # ============================================================
    # Save Markdown Results
    # ============================================================
    md_path = os.path.join(INFO_DIR, "初始P100X8张量并行Qwen3-Coder-Next-GGUF模型推理测试数据.md")
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    md_content = f"""# P100x8 张量并行 Qwen3-Coder-Next-GGUF 模型推理测试数据

**测试时间**: {now_str}
**模型**: Qwen3-Coder-Next-Opus-4.6-Reasoning-Distilled (Q5-K-M 量化)
**部署方式**: 张量并行 (Tensor Parallelism) 8x P100-16G
**GPU连接方式**: PCIe 3.0 x16

---

## 推理性能基准测试

"""
    for r in results:
        md_content += f"""### Benchmark {r['token_len']} tokens

| 指标 | 数值 |
|------|------|
| Prompt tokens | {r['prompt_tokens']} |
| Completion tokens | {r['completion_tokens']} |
| Prefill time | {r['prefill_time']:.3f}s |
| Decode time | {r['decode_time']:.3f}s |
| Total time | {r['total_time']:.3f}s |
| Prefill speed | {r['prefill_speed']:.1f} tok/s |
| Decode speed | {r['decode_speed']:.1f} tok/s |
| GPU 平均使用率 | {', '.join(f'{v}%' for v in r['avg_utils'])} |
| GPU 峰值使用率 | {', '.join(f'{v}%' for v in r['max_utils'])} |

**GPU 使用率详情**:
| GPU | 平均使用率 | 峰值使用率 |
|-----|-----------|-----------|
"""
        for i in range(NUM_GPUS):
            md_content += f"| GPU{i} | {r['avg_utils'][i]}% | {r['max_utils'][i]}% |\n"

        md_content += f"\n**曲线图**: [GPU利用率曲线图 - {r['token_len']} tokens](Qwen3-Coder-Next-GGUF模型推理测试GPU利用率曲线图_{r['token_len']}.html)\n\n"
        md_content += "---\n\n"

    md_content += """## 说明

- **Prefill speed**: 输入 token 处理速度 (tok/s)
- **Decode speed**: 输出 token 生成速度 (tok/s)
- **GPU avg utilization**: 推理期间（含 prefill + decode）的 GPU 平均利用率
- **GPU max utilization**: 推理期间的 GPU 峰值利用率
- **测试 prompt**: 使用中英混合文本构造，接近实际推理场景
- **生成 token 数**: 256
- **GPU 监控频率**: 50ms 采样间隔
- **Prefill/Decode 分界**: 以首个 token 生成时刻为 prefill 结束 / decode 开始
"""

    with open(md_path, 'w', encoding='utf-8') as f:
        f.write(md_content)
    print(f"\n[Results] Saved to {md_path}")

    return results


if __name__ == "__main__":
    run_benchmark()
