"""
Prefill Phase Profiling Script
加载模型 -> 启用 profiling -> 运行 8192 token 推理 -> 展示各阶段耗时
"""
import ctypes
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = str(REPO_ROOT / "Model" / "Qwen3-Coder-Next-Opus-4.6-Reasoning-Distilled-gguf")
GPU_COUNT = 8
FLOAT16 = 1

# ── Load the ctypes library ──
sys.path.insert(0, str(REPO_ROOT))
from ftllm.llm import fastllm_lib as flib

# ── Register new profiling C API functions ──
flib.set_prefill_profiling_llm_model.argtypes = [ctypes.c_int, ctypes.c_bool]
flib.set_prefill_profiling_llm_model.restype = None

flib.get_prefill_profiler_results_llm_model.argtypes = [ctypes.c_int]
flib.get_prefill_profiler_results_llm_model.restype = ctypes.c_char_p

flib.enable_detailed_profiler.argtypes = [ctypes.c_bool]
flib.enable_detailed_profiler.restype = None

flib.is_detailed_profiler_enabled.argtypes = []
flib.is_detailed_profiler_enabled.restype = ctypes.c_bool

flib.get_detailed_profiler_results.argtypes = []
flib.get_detailed_profiler_results.restype = ctypes.c_char_p

flib.set_current_layer.argtypes = [ctypes.c_int]
flib.set_current_layer.restype = None

flib.set_current_chunk.argtypes = [ctypes.c_int]
flib.set_current_chunk.restype = None


def token_encode(model_id, text):
    text_bytes = text.encode()
    buf_size = len(text_bytes) * 6 + 1024
    buf = (ctypes.c_int * buf_size)()
    n = flib.token_encode_string(model_id, text_bytes, buf_size, buf)
    return [buf[i] for i in range(n)]


def build_prompt(model_id, target_tokens):
    unit = "FastLLM prefill profiling benchmark context block for measuring the performance of each prefill phase component. "
    parts = []
    idx = 0
    while True:
        parts.append(f"[ctx-{idx:06d}] {unit}")
        idx += 1
        text = "".join(parts)
        tokens = token_encode(model_id, text)
        if len(tokens) >= target_tokens:
            break
    question = "\n\n请阅读以上上下文，并只回复'测试完成'。"
    full_text = "".join(parts) + question
    tokens = token_encode(model_id, full_text)
    actual = len(tokens)
    # Trim to exact token count
    if actual > target_tokens:
        excess = actual - target_tokens
        full_text_chars = len(full_text)
        # Remove chars proportionally from the end of context
        trim_chars = int(excess / actual * full_text_chars) + 100
        full_text = full_text[:full_text_chars - trim_chars - len(question)] + question
        tokens = token_encode(model_id, full_text)
        actual = len(tokens)
    return full_text, actual


def print_executor_results(results):
    """打印 Executor 层统一 profiler 结果（跨模型通用）"""
    ops = {}         # op.*
    io = {}          # io.*
    prep = {}        # prep.*
    dispatch = {}    # dispatch.*
    layers = {}      # layer.*
    layer_io = {}    # layer_io.*
    layer_prep = {}  # layer_prep.*
    layercnts = {}   # layercnt.*
    devs = {}        # dev.*
    dev_layers = {}  # dev_layer.*
    chunks = {}      # chunk.*
    chunk_layers = {}# chunk_ln.*

    for k, v in results.items():
        if k.startswith("layer_io."):
            layer_io[k[9:]] = v
        elif k.startswith("layer_prep."):
            layer_prep[k[11:]] = v
        elif k.startswith("layer_cnt."):
            layercnts[k[10:]] = int(v)
        elif k.startswith("dev_layer."):
            dev_layers[k[10:]] = v
        elif k.startswith("chunk_ln."):
            chunk_layers[k[9:]] = v
        elif k.startswith("layer."):
            layers[k[6:]] = v
        elif k.startswith("io."):
            io[k[3:]] = v
        elif k.startswith("prep."):
            prep[k[5:]] = v
        elif k.startswith("dispatch."):
            dispatch[k[9:]] = v
        elif k.startswith("dev."):
            devs[k[4:]] = v
        elif k.startswith("chunk."):
            chunks[k[6:]] = v
        elif k.startswith("op."):
            ops[k[3:]] = v

    if not ops:
        print("\n(No Executor-level profiling data)")
        return

    total_kernel = sum(ops.values())
    total_io = sum(io.values())
    total_prep = sum(prep.values())
    total_dispatch = sum(dispatch.values())
    total_all = total_kernel + total_io + total_prep + total_dispatch
    print(f"\n{'='*70}")
    print(f"  Executor-Level Detailed Profiler (GPU-synced, Universal)")
    print(f"  Total kernel time: {total_kernel:.4f}s")
    print(f"  Total IO (ToDevice): {total_io:.4f}s")
    print(f"  Total Prep (Reshape): {total_prep:.4f}s")
    print(f"  Total Dispatch overhead: {total_dispatch:.4f}s")
    print(f"  Grand total: {total_all:.4f}s")
    print(f"{'='*70}")

    # Phase composition pie chart (text-based)
    print(f"\n  Phase Composition:")
    for label, val in [("Kernel", total_kernel), ("IO/ToDevice", total_io),
                        ("Prep/Reshape", total_prep), ("Dispatch", total_dispatch)]:
        pct = val / total_all * 100 if total_all > 0 else 0
        bar = "#" * int(pct / 2)
        print(f"    {label:<20s} {val:>8.4f}s ({pct:5.1f}%)  {bar}")

    # Per-op-type kernel breakdown
    print(f"\n{'Op Type':<28s} {'Kernel(s)':>10s} {'Pct':>7s} | {'IO(s)':>8s} {'Prep(s)':>8s} {'Disp(s)':>8s}")
    print("-" * 80)
    sorted_ops = sorted(ops.items(), key=lambda x: -x[1])
    for name, t in sorted_ops:
        pct = t / total_kernel * 100 if total_kernel > 0 else 0
        print(f"  {name:<26s} {t:>10.4f} {pct:>6.1f}% | "
              f"{io.get(name, 0):>8.4f} {prep.get(name, 0):>8.4f} {dispatch.get(name, 0):>8.4f}")

    # Per-layer kernel aggregation
    if layers:
        print(f"\n{'─'*70}")
        print(f"  Per-Layer Kernel Breakdown (aggregated across ops)")
        layer_totals = {}
        for k, v in layers.items():
            parts = k.split(".", 1)
            if len(parts) == 2:
                layer_totals[parts[0]] = layer_totals.get(parts[0], 0) + v

        if layer_totals:
            avg = sum(layer_totals.values()) / len(layer_totals)
            max_layer = max(layer_totals, key=layer_totals.get)
            min_layer = min(layer_totals, key=layer_totals.get)
            print(f"  Layers with data: {len(layer_totals)}")
            print(f"  Avg per layer: {avg:.4f}s")
            print(f"  Slowest: {max_layer} = {layer_totals[max_layer]:.4f}s")
            print(f"  Fastest: {min_layer} = {layer_totals[min_layer]:.4f}s")

            print(f"\n  Top 10 Slowest Layers (kernel time):")
            for layer, t in sorted(layer_totals.items(), key=lambda x: -x[1])[:10]:
                io_t = sum(v for k, v in layer_io.items() if k.startswith(layer + "."))
                prep_t = sum(v for k, v in layer_prep.items() if k.startswith(layer + "."))
                print(f"    {layer}: kernel={t:.4f}s, io={io_t:.4f}s, prep={prep_t:.4f}s")

        # Per-layer per-op kernel breakdown
        print(f"\n  Per-Op Per-Layer Stats (Top Bottlenecks):")
        op_layer_map = {}
        for k, v in layers.items():
            parts = k.split(".", 1)
            if len(parts) == 2:
                op_layer_map.setdefault(parts[1], {})[parts[0]] = v

        for op in sorted(op_layer_map.keys(), key=lambda o: ops.get(o, 0), reverse=True)[:8]:
            ol = op_layer_map[op]
            if ol:
                avg_val = sum(ol.values()) / len(ol)
                max_l = max(ol, key=ol.get)
                cnt_key = max_l + "." + op
                call_cnt = layercnts.get(cnt_key, "?")
                print(f"  [{op}] avg={avg_val:.4f}s, slowest={max_l}({ol[max_l]:.4f}s, {call_cnt}calls), "
                      f"top5: {', '.join(f'{l}={ol[l]:.2f}s' for l in sorted(ol, key=ol.get, reverse=True)[:5])}")

    # Per-device breakdown
    if devs:
        print(f"\n{'─'*70}")
        print(f"  Per-Device Kernel Time:")
        dev_totals = {}
        for k, v in devs.items():
            dev = k.split(".")[0] if "." in k else k
            dev_totals[dev] = dev_totals.get(dev, 0) + v
        for dev, t in sorted(dev_totals.items(), key=lambda x: -x[1]):
            print(f"    {dev}: {t:.4f}s")

        if dev_layers:
            print(f"\n  Per-Device Per-Layer Highlights:")
            dl_agg = {}
            for k, v in dev_layers.items():
                dev = k.split(".L")[0] if ".L" in k else k.split(".")[0]
                dl_agg[dev] = dl_agg.get(dev, 0) + v
            for dev, t in sorted(dl_agg.items(), key=lambda x: -x[1]):
                print(f"    {dev}: {t:.4f}s")

    # Per-chunk breakdown
    if chunks:
        print(f"\n{'─'*70}")
        print(f"  Per-Chunk Breakdown:")
        chunk_totals = {}
        for k, v in chunks.items():
            ck = k.split(".")[0] if "." in k else k
            chunk_totals[ck] = chunk_totals.get(ck, 0) + v
        for ck, t in sorted(chunk_totals.items()):
            layer_detail = {k.split(".", 1)[1]: v for k, v in chunk_layers.items() if k.startswith(ck + ".")}
            top_layers = sorted(layer_detail.items(), key=lambda x: -x[1])[:3]
            detail_str = ", ".join(f"{l}={v:.3f}s" for l, v in top_layers)
            print(f"    {ck}: {t:.4f}s  (top layers: {detail_str})")


def print_results_table(results):
    """打印按阶段汇总的耗时表格"""
    # 提取各类 key
    phases = {}       # phase.*
    layers = {}       # layer.*
    chunks = {}       # chunk.*
    subphases = {}    # subphase.*
    layersubs = {}    # layersub.*

    for k, v in results.items():
        if k.startswith("subphase."):
            subphases[k[9:]] = v
        elif k.startswith("layersub."):
            layersubs[k[9:]] = v
        elif k.startswith("phase."):
            phases[k[6:]] = v
        elif k.startswith("layer."):
            layers[k[6:]] = v
        elif k.startswith("chunk."):
            chunks[k[6:]] = v

    total_time = sum(phases.values())
    if total_time <= 0:
        print("WARNING: All phase times are zero. Profiling may not be enabled or no prefill occurred.")
        return

    print(f"\n{'='*70}")
    print(f"  Prefill Phase Profiling Results")
    print(f"  Total measured time: {total_time:.4f}s")
    print(f"{'='*70}")

    # Phase summary table
    print(f"\n{'Phase':<30s} {'Time(s)':>10s} {'Pct':>8s}  Bar")
    print("-" * 70)
    sorted_phases = sorted(phases.items(), key=lambda x: -x[1])
    for name, t in sorted_phases:
        pct = t / total_time * 100
        bar = "#" * int(pct / 2)
        print(f"  {name:<28s} {t:>10.4f} {pct:>7.1f}%  {bar}")

    # Sub-phase breakdown (finer-grained details inside each phase)
    if subphases:
        print(f"\n{'─'*70}")
        print(f"  Sub-Phase Breakdown (Finer-Grained)")
        sub_total = sum(subphases.values())
        print(f"\n{'Sub-Phase':<30s} {'Time(s)':>10s} {'Pct':>8s}  Bar")
        print("-" * 70)
        sorted_sub = sorted(subphases.items(), key=lambda x: -x[1])
        for name, t in sorted_sub:
            pct = t / total_time * 100
            bar = "#" * int(pct / 2)
            print(f"  {name:<28s} {t:>10.4f} {pct:>7.1f}%  {bar}")

        # Group sub-phases by parent phase for easy reading
        phase_sub_map = {}
        for name, t in sorted_sub:
            parent = name.split("_")[0] if "_" in name else "other"
            # Map sub-phase to its parent phase
            if name.startswith("rope_"):
                parent = "attn_rope"
            elif name.startswith("kv_"):
                parent = "attn_kv_cache"
            elif name.startswith("qkvz_") or name.startswith("cat_") or name.startswith("conv1d") or name.startswith("conv_post"):
                parent = "linear_conv"
            elif name.startswith("act_") or name.startswith("chunk_") or name.startswith("post_"):
                parent = "linear_compute"
            elif name.startswith("select_") or name.startswith("merge_"):
                parent = "moe_expert_compute"
            elif name.startswith("sdpa_"):
                parent = "attn_compute"
            phase_sub_map.setdefault(parent, []).append((name, t))

        if phase_sub_map:
            print(f"\n  Sub-Phase by Parent Phase:")
            for parent in sorted(phase_sub_map.keys(),
                                key=lambda p: phases.get(p, 0), reverse=True):
                subs = phase_sub_map[parent]
                sub_sum = sum(t for _, t in subs)
                parent_pct = phases.get(parent, 0) / total_time * 100
                print(f"\n  [{parent}] (total: {sub_sum:.4f}s, {parent_pct:.1f}% of overall):")
                for name, t in subs:
                    pct_of_parent = (t / sub_sum * 100) if sub_sum > 0 else 0
                    print(f"      {name:<26s} {t:>8.4f}s  ({pct_of_parent:5.1f}% of this phase)")

    # Layer breakdown: per-phase per-layer summary
    if layers:
        print(f"\n{'─'*70}")
        print(f"  Per-Layer Phase Stats ({len(set(k.split('.')[0] for k in layers))} layers)")
        layer_totals = {}
        for k, v in layers.items():
            layer = k.split(".")[0]
            layer_totals[layer] = layer_totals.get(layer, 0) + v

        if layer_totals:
            avg = sum(layer_totals.values()) / len(layer_totals)
            max_layer = max(layer_totals, key=layer_totals.get)
            min_layer = min(layer_totals, key=layer_totals.get)
            print(f"  Avg per layer: {avg:.4f}s")
            print(f"  Slowest layer: {max_layer} = {layer_totals[max_layer]:.4f}s")
            print(f"  Fastest layer: {min_layer} = {layer_totals[min_layer]:.4f}s")

            print(f"\n  Top 10 Slowest Layers:")
            sorted_layers = sorted(layer_totals.items(), key=lambda x: -x[1])
            for layer, t in sorted_layers[:10]:
                print(f"    {layer}: {t:.4f}s")

    # Per-layer sub-phase stats for key bottlenecks
    if layersubs:
        print(f"\n{'─'*70}")
        print(f"  Per-Layer Sub-Phase Stats (Top Bottlenecks)")

        # For each key sub-phase, show top layers
        key_subs = ["merge_moe", "chunk_loop", "conv1d", "kv_cat", "select_expert"]
        for sub_key in key_subs:
            sub_layers = {}
            for k, v in layersubs.items():
                if k.endswith("." + sub_key):
                    layer = k.split(".")[0]
                    sub_layers[layer] = v
            if sub_layers:
                avg = sum(sub_layers.values()) / len(sub_layers)
                max_l = max(sub_layers, key=sub_layers.get)
                print(f"  [{sub_key}] avg={avg:.4f}s, slowest={max_l}({sub_layers[max_l]:.4f}s), "
                      f"top5: {', '.join(f'{l}={sub_layers[l]:.2f}s' for l in sorted(sub_layers, key=sub_layers.get, reverse=True)[:5])}")

    # Per-chunk breakdown
    if chunks:
        print(f"\n{'─'*70}")
        print(f"  Per-Chunk Breakdown ({len(set(k.split('.')[0] for k in chunks))} chunks)")
        chunk_totals = {}
        for k, v in chunks.items():
            chunk = k.split(".")[0]
            chunk_totals[chunk] = chunk_totals.get(chunk, 0) + v
        for chunk in sorted(chunk_totals.keys()):
            t = chunk_totals[chunk]
            print(f"    {chunk}: {t:.4f}s")

    # SDPA vs Linear Attention vs MoE breakdown
    print(f"\n{'─'*70}")
    print(f"  Component Breakdown:")
    attention_time = sum(v for k, v in phases.items() if k.startswith("attn_") or k.startswith("linear_"))
    moe_time = sum(v for k, v in phases.items() if k.startswith("moe_"))
    other_time = total_time - attention_time - moe_time
    embedding_time = phases.get("embedding", 0)
    final_time = phases.get("final_norm", 0) + phases.get("lm_head", 0)
    print(f"    Attention (SDPA+Linear): {attention_time:.4f}s ({attention_time/total_time*100:.1f}%)")
    print(f"    MoE MLP:                  {moe_time:.4f}s ({moe_time/total_time*100:.1f}%)")
    print(f"    Embedding:               {embedding_time:.4f}s ({embedding_time/total_time*100:.1f}%)")
    print(f"    Final Norm+LM Head:      {final_time:.4f}s ({final_time/total_time*100:.1f}%)")
    print(f"    Other:                   {other_time:.4f}s ({other_time/total_time*100:.1f}%)")


def main():
    print("=" * 60)
    print("FastLLM Prefill Phase Profiling")
    print(f"Model: {MODEL_DIR}")
    print(f"GPUs: {GPU_COUNT}x Tesla P100-PCIE-16GB")
    print(f"Target tokens: 8192")
    print("=" * 60)

    # ── Setup device map ──
    devs = [f"cuda:{i}" for i in range(GPU_COUNT)]
    lns = [len(d.encode()) for d in devs]
    all_devs = "".join(devs).encode()
    print(f"Device map: {devs}")
    flib.set_device_map(GPU_COUNT, (ctypes.c_int * GPU_COUNT)(*lns), all_devs,
                        (ctypes.c_int * GPU_COUNT)(*([1] * GPU_COUNT)))
    flib.set_moe_device_map(GPU_COUNT, (ctypes.c_int * GPU_COUNT)(*lns), all_devs,
                            (ctypes.c_int * GPU_COUNT)(*([1] * GPU_COUNT)))

    # ── Load model ──
    print(f"\nLoading model from {MODEL_DIR}...")
    t0 = time.time()
    model_id = flib.create_llm_model_fromhf(
        MODEL_DIR.encode(),
        FLOAT16,
        -1,
        False,
        "".encode(),
        False,
        0,
        -1,
        "".encode(),
    )
    print(f"Model loaded in {(time.time() - t0) / 60:.1f} minutes, id={model_id}")

    # ── Warmup ──
    print("\nRunning warmup...")
    warmup_text = "你好，请用中文回答。人工智能是什么？"
    warmup_tokens = token_encode(model_id, warmup_text)
    n = len(warmup_tokens)
    handle = flib.launch_response_llm_model(
        model_id, n, (ctypes.c_int * n)(*warmup_tokens),
        32, 0, False, 0.8, 1, 1.0, 1.0, False,
        0, ctypes.cast(ctypes.POINTER(ctypes.c_int)(), ctypes.POINTER(ctypes.c_int)),
    )
    while True:
        token = flib.fetch_response_llm_model(model_id, handle)
        if token <= -1:
            break
    print("Warmup complete.")

    # ── Enable profiling ──
    print("\nEnabling prefill profiling (model-level + executor-level)...")
    flib.set_prefill_profiling_llm_model(model_id, True)
    flib.enable_detailed_profiler(True)

    # ── Build 8192 token prompt ──
    print("Building 8192-token prompt...")
    prompt_text, actual_tokens = build_prompt(model_id, 8192)
    prompt_tokens_list = token_encode(model_id, prompt_text)
    print(f"Prompt ready: {len(prompt_tokens_list)} tokens, {len(prompt_text)} chars")

    # ── Run inference ──
    print("\nRunning 8192-token prefill inference...")
    n = len(prompt_tokens_list)
    t_start = time.time()
    handle = flib.launch_response_llm_model(
        model_id, n, (ctypes.c_int * n)(*prompt_tokens_list),
        32,        # max_length
        0,         # min_length
        False,     # do_sample
        0.8,       # top_p
        1,         # top_k
        1.0,       # temperature
        1.0,       # repeat_penalty
        False,     # output_logits
        0,
        ctypes.cast(ctypes.POINTER(ctypes.c_int)(), ctypes.POINTER(ctypes.c_int)),
    )

    first_token_time = None
    token_count = 0
    while True:
        token = flib.fetch_response_llm_model(model_id, handle)
        if token <= -1:
            break
        if first_token_time is None:
            first_token_time = time.time()
        token_count += 1

    end_time = time.time()
    ttft = first_token_time - t_start if first_token_time else end_time - t_start
    decode_time = end_time - first_token_time if first_token_time else 0
    print(f"\nInference complete.")
    print(f"  TTFT (prefill): {ttft:.3f}s")
    print(f"  Decode time: {decode_time:.3f}s")
    print(f"  Tokens generated: {token_count}")
    print(f"  Prefill speed: {n / ttft:.1f} tok/s" if ttft > 0 else "")

    # ── Get profiling results ──
    print("\nFetching profiling results...")

    # Executor-level (universal) results
    exec_results_raw = flib.get_detailed_profiler_results()
    if exec_results_raw:
        exec_results_str = exec_results_raw.decode() if isinstance(exec_results_raw, bytes) else exec_results_raw
        exec_results = json.loads(exec_results_str)
        print_executor_results(exec_results)
    else:
        print("WARNING: No Executor-level profiling results!")

    # Model-level (Qwen3Next-specific) results
    result_json = flib.get_prefill_profiler_results_llm_model(model_id)
    if result_json:
        result_str = result_json.decode() if isinstance(result_json, bytes) else result_json
        results = json.loads(result_str)
        print_results_table(results)
    else:
        print("WARNING: No model-level profiling results!")

    # ── Disable profiling ──
    flib.set_prefill_profiling_llm_model(model_id, False)
    flib.enable_detailed_profiler(False)


if __name__ == "__main__":
    main()
