# linear_compute 优化方案

## 背景

**模型**: Qwen3-Coder-Next-Opus-4.6-Reasoning-Distilled (GGUF Q5_K 量化)  
**硬件**: 8x Tesla P100-PCIE-16GB  
**当前状态**: prefill 8192 token, linear_compute 占 10.25s (22.7%)，其中 chunk_loop 7.68s (79.2%)

### 根因

chunk_loop 在 `qwen3_next.cpp:701-763` 是一个 **CPU 驱动的 for 循环**，chunk_size=64，每层 128 次迭代。每次迭代触发 ~15 个独立 CUDA kernel 调用（Split/MatMul/Cat/Exp/MulTo 等），总计 **48 层 × 128 次 × 15 kernel ≈ 92,000 次 kernel 发射**。每个 kernel 之间 GPU 流水线被反复排空-填充，加上逐次 Cat 拼接导致的 O(n²) 内存拷贝，成为核心瓶颈。

```
chunk_pad        0.14s  (1.5%)    填充到 chunk_size 对齐
chunk_prep       0.67s  (6.9%)    CumSum + decayMask + intra-attn 准备 (大 MatMul，可接受)
chunk_loop       7.68s  (79.2%)   ← CPU-side 逐 chunk 循环，海量 kernel 发射
post_norm        1.16s  (12.0%)   RMSNorm + SiLU + out_proj
act_prep         0.05s  (0.5%)    Sigmoid + Softplus
```

Profiler 中 chunk_loop 相关的 op 级数据：

| Op Type | Kernel(s) | IO(s) | 说明 |
|---------|-----------|-------|------|
| Mul | 0.760 | 0.021 | Element-wise 乘法 |
| Cat | 0.645 | 0.015 | 逐 chunk 拼接输出（O(n²) 拷贝） |
| Split | 0.615 | 0.120 | 切分 chunk 切片 |
| PermuteSelf | 0.488 | 0.011 | K 转置 |
| MatMul | 0.280 | 0. 038 | 小 MatMul 次数多 |
| MatMulTransB | 0.048 | 0.009 | Intra-chunk attention |
| MulTo | 0.121 | 0.027 | In-place 乘法 |
| AddTo | 0.113 | 0.030 | In-place 加法 |
| Exp | 0.061 | 0.007 | Exp 激活 |

关键发现：bf16 路径已有 fused shared-memory kernel（`FastllmChunkGatedDeltaRulePrefillHKernel` + `OKernel`, `fastllm-cuda.cu:6517-6742`），但 FP32/FP16 路径走的是 per-chunk batched GEMM 回退路径（`fastllm-cuda.cu:6788-6866`），且模型层代码（`qwen3_next.cpp:700-763`）用 CPU-side 循环做自己 dispatch，完全没有利用 fused kernel。

---

## 总体方案

将 chunk_loop 从 "CPU 侧逐 chunk 独立 kernel 调用" 改为 "单次 fused CUDA kernel 调用完成所有 chunk 处理"。

**核心思路**: 代码库已有 bf16 的 fused kernel 实现（H-Kernel + O-Kernel），需要：
1. 将其扩展为 FP16/FP32 通用 fused kernel
2. 融合 H-Kernel 和 O-Kernel 为单一 kernel，消除中间全局内存 buffer
3. 在模型代码中接入该 fused kernel，替换 CPU-side chunk loop
4. 优化 post_norm 阶段

预期: linear_compute 从 10.25s 降至 2-3s。

---

## 阶段 1：在 fastllm-cuda.cu 中实现通用 Fused ChunkGatedDeltaRulePrefill Kernel

### 步骤 1.1：理解现有 bf16 fused kernel 结构

关键文件：`src/devices/cuda/fastllm-cuda.cu`

**H-Kernel** (L6517-6655, `FastllmChunkGatedDeltaRulePrefillHKernel<T, BV, BK>`):
- 模板参数：`T` (bf16), `BV` (vdim tile, 16/32), `BK` (kdim tile, 32/64)
- Grid: `(vdim/BV, batch*heads)` — 每个 block 处理一个 (batch, head, vdim_tile)
- 每个 block 内部: **按顺序遍历所有 chunk**，使用 shared memory 驻留 state
- Shared memory 布局:
  - `stateTile`: [kdim, BV] — 当前 recurrent state
  - `vNewTile`: [chunk_size, BV] — v_new 结果
  - `tempTile`: [chunk_size, BK] — 临时 workspace
  - `gScale`: [chunk_size] — chunk decay scale
- 每个 chunk 的处理:
  1. 保存当前 state 到 h_states 全局 buffer（供 O-Kernel 用）
  2. 加载 v_chunk → vNewTile
  3. 外层循环 kdim/BK 次：加载 k_cumdecay tile，计算 v_new -= k_cumdecay @ state
  4. 计算 gScale = exp(g_last - g[t])，写 v_new 到全局 buffer
  5. state *= exp(g_last)
  6. 外层循环 kdim/BK 次：加载 k * gScale tile，更新 state += k_scaled^T @ v_new
- 循环结束后写 state 回 last_recurrent_state

**O-Kernel** (L6658-6742, `FastllmChunkGatedDeltaRulePrefillOKernel<T, BV>`):
- Grid: `(vdim/BV, chunks, batch*heads)` — 每个 block 处理一个 (batch, head, chunk, vdim_tile)
- 输入：q, g, attn (intra-chunk attention), h_states, v_new_store
- 使用 warp-level `__shfl_sync` 广播 q 和 attn 值到 lane
- 计算 `out[t] = exp(g[t]) * sum(q[t] @ state) + sum(attn[t,:] @ v_new)` 对于输出维度的指定 tile

**Batched GEMM 回退路径** (L6788-6866, `ChunkGatedDeltaRulePrefill` 函数):
- CP​​U 侧 for 循环遍历 chunks
- 每个 chunk: cuBLAS batched matmul ×4 + 自定义 kernel ×3 + cudaMemcpy2DAsync ×1
- 问题：仍是 CPU-side 循环，每个 chunk 8+ 个独立 kernel

**关键入口函数** (L6744, `FastllmChunkGatedDeltaRulePrefill`):
- 判断 `useBatchedGemm = (dataType == FLOAT32 || dataType == FLOAT16)`
- FP32/FP16 → Batched GEMM 循环路径（慢）
- BF16 → H-Kernel + O-Kernel（快，但仍分两次 launch）
- 分配 `hData`, `vNewData` 等中间全局 buffer

### 步骤 1.2：实现 FP16 泛型的 Fused H+O 单 Kernel

**目标**: 将 H-Kernel 和 O-Kernel 合并为一个 kernel，支持 FP16/half 类型，消除中间全局内存 buffer。

在 `fastllm-cuda.cu` 中，约 L6658 之后，新增：

```cpp
// 融合的 ChunkGatedDeltaRulePrefill 单 kernel（H + O 融合版）
// 功能: 遍历所有 chunk，每个 chunk 计算 v_new，更新 state，同时直接产生最终输出
template <typename T, int BV, int BK>
__global__ void FastllmChunkGatedDeltaRulePrefillFusedKernel(
    const T *q,        // [batch, heads, chunks, chunk_size, kdim]
    const T *k,        // [batch, heads, chunks, chunk_size, kdim]
    const T *v,        // [batch, heads, chunks, chunk_size, vdim]
    const T *g,        // [batch, heads, chunks, chunk_size]
    const T *attn,     // [batch, heads, chunks, chunk_size, chunk_size]
    const T *k_cumdecay, // [batch, heads, chunks, chunk_size, kdim]
    T *last_recurrent_state, // [batch, heads, kdim, vdim]
    T *core_attn_out,  // [batch, heads, chunks, chunk_size, vdim]
    int batch, int heads, int chunks, int chunk_size, int kdim, int vdim)
{
    int vTile = blockIdx.x;
    int bh = blockIdx.y;
    int b = bh / heads, h = bh % heads;
    int vStart = vTile * BV;
    if (b >= batch || h >= heads || vStart >= vdim) return;

    int tid = threadIdx.x;
    extern __shared__ float shared_mem[];

    // Shared memory 布局:
    // stateTile:     [kdim, BV]                        — 当前 recurrent state
    // vNewTile:      [chunk_size, BV]                  — v_new (减去 inter-chunk 贡献)
    // tempTile:      [(chunk_size, BK)] 或 [(BK, BV)] — workspace
    // qScaledReg:    [chunk_size]                      — 可选，或用寄存器
    float *stateTile = shared_mem;                        // [kdim * BV]
    float *vNewTile  = stateTile + kdim * BV;            // [chunk_size * BV]
    float *tempTile  = vNewTile  + chunk_size * BV;      // [max(chunk_size*BK, BK*BV)]
    float *gScale    = tempTile + chunk_size * BK;       // [chunk_size]

    // 步长计算
    const size_t chunkStrideQ   = (size_t)chunk_size * kdim;
    const size_t chunkStrideKV  = (size_t)chunk_size * vdim;
    const size_t chunkStrideG   = (size_t)chunk_size;
    const size_t chunkStrideAttn = (size_t)chunk_size * chunk_size;
    const size_t headBaseQ   = ((size_t)b * heads + h) * chunks * chunkStrideQ;
    const size_t headBaseK   = ((size_t)b * heads + h) * chunks * chunkStrideQ;
    const size_t headBaseV   = ((size_t)b * heads + h) * chunks * chunkStrideKV;
    const size_t headBaseG   = ((size_t)b * heads + h) * chunks * chunkStrideG;
    const size_t headBaseAttn = ((size_t)b * heads + h) * chunks * chunkStrideAttn;
    const size_t stateBase   = ((size_t)b * heads + h) * kdim * vdim;

    // 1. 加载 initial state 到 shared memory
    for (int idx = tid; idx < kdim * BV; idx += blockDim.x) {
        int kd = idx / BV, vo = idx % BV;
        int vcol = vStart + vo;
        stateTile[idx] = (vcol < vdim)
            ? FastllmCudaValueToFloat(last_recurrent_state[stateBase + (size_t)kd * vdim + vcol])
            : 0.0f;
    }
    __syncthreads();

    // 2. 遍历所有 chunk
    for (int ci = 0; ci < chunks; ci++) {
        // chunk 数据指针
        const T *qChunk    = q    + (size_t)ci * chunkStrideQ   + headBaseQ;
        const T *kChunk    = k    + (size_t)ci * chunkStrideQ   + headBaseK;
        const T *vChunk    = v    + (size_t)ci * chunkStrideKV  + headBaseV;
        const T *gChunk    = g    + (size_t)ci * chunkStrideG   + headBaseG;
        const T *attnChunk = attn + (size_t)ci * chunkStrideAttn + headBaseAttn;
        const T *kCumChunk = k_cumdecay + (size_t)ci * chunkStrideQ + headBaseK;
        T *outChunk        = core_attn_out + (((size_t)b * heads + h) * chunks + ci)
                             * (size_t)chunk_size * vdim + vStart;

        // --- 2a. 计算 v_new ---
        // 加载 v_chunk → vNewTile
        for (int idx = tid; idx < chunk_size * BV; idx += blockDim.x) {
            int t = idx / BV, vo = idx % BV;
            int vcol = vStart + vo;
            vNewTile[idx] = (vcol < vdim)
                ? FastllmCudaValueToFloat(vChunk[t * vdim + vcol]) : 0.0f;
        }
        __syncthreads();

        // v_new -= k_cumdecay @ state   (逐 kdim tile 累加)
        for (int ks = 0; ks < kdim; ks += BK) {
            int curBK = min(BK, kdim - ks);
            // 加载 k_cumdecay tile → tempTile
            for (int idx = tid; idx < chunk_size * curBK; idx += blockDim.x) {
                int t = idx / curBK, kk = idx % curBK;
                tempTile[t * BK + kk] =
                    FastllmCudaValueToFloat(kCumChunk[t * kdim + ks + kk]);
            }
            __syncthreads();

            for (int idx = tid; idx < chunk_size * BV; idx += blockDim.x) {
                int t = idx / BV, vo = idx % BV;
                float sum = 0.0f;
                #pragma unroll
                for (int kk = 0; kk < curBK; kk++) {
                    sum += tempTile[t * BK + kk] * stateTile[(ks + kk) * BV + vo];
                }
                vNewTile[idx] -= sum;
            }
            __syncthreads();
        }

        // --- 2b. 计算此 chunk 的输出 ---
        // out[t, vTile] = exp(g[t]) * sum_kd(q[t, kd] * state[kd, vTile])
        //               + sum_j(attn[t, j] * vNew[j, vTile])
        //
        // 为了效率和减少 shared memory 压力，q@state 部分用寄存器，
        // attn@v_new 部分用 shared memory:
        //
        // 实际上，对于 chunk_size=64, vdim≤128，每个 token 需要:
        //   inter_chunk_out[t] = exp(g[t]) * q[t] @ state    ← warp 协作
        //   intra_chunk_out[t] = attn[t] @ v_new             ← 已有的

        // 第一步: 计算 gScale[t] = exp(g[t])
        for (int idx = tid; idx < chunk_size; idx += blockDim.x) {
            gScale[idx] = expf(FastllmCudaValueToFloat(gChunk[idx]));
        }
        __syncthreads();

        // 第二步: 为每个 token 计算 final output
        // 使用 warp-level 协作：每个 warp 处理一个 token
        int lane = tid & 31;
        int warp = tid >> 5;
        int warpCount = (blockDim.x + 31) >> 5;

        for (int t = warp; t < chunk_size; t += warpCount) {
            int vcol = vStart + lane;
            if (vcol < vdim) {
                // inter-chunk: q[t] @ state * exp(g[t])
                float interSum = 0.0f;
                for (int kd = 0; kd < kdim; kd++) {
                    float qVal = __shfl_sync(0xffffffff,
                        FastllmCudaValueToFloat(qChunk[t * kdim + kd]), 0);
                    interSum += qVal * stateTile[kd * BV + lane];
                }
                interSum *= gScale[t];

                // intra-chunk: attn[t] @ v_new
                float intraSum = 0.0f;
                for (int j = 0; j < chunk_size; j++) {
                    float aVal = __shfl_sync(0xffffffff,
                        FastllmCudaValueToFloat(attnChunk[t * chunk_size + j]), 0);
                    intraSum += aVal * vNewTile[j * BV + lane];
                }

                outChunk[t * vdim + lane] =
                    FastllmCudaFloatToValue<T>(interSum + intraSum);
            }
        }

        // 在继续下一个 chunk 前同步
        __syncthreads();

        // --- 2c. 更新 state ---
        float gLast = FastllmCudaValueToFloat(gChunk[chunk_size - 1]);
        float gLastExp = expf(gLast);

        // 重新计算 gScale = exp(g_last - g[t]) 用于 state 更新
        for (int idx = tid; idx < chunk_size; idx += blockDim.x) {
            gScale[idx] = expf(gLast - FastllmCudaValueToFloat(gChunk[idx]));
        }
        __syncthreads();

        // state *= exp(g_last)
        for (int idx = tid; idx < kdim * BV; idx += blockDim.x) {
            stateTile[idx] *= gLastExp;
        }
        __syncthreads();

        // state += (k * gScale)^T @ v_new
        for (int ks = 0; ks < kdim; ks += BK) {
            int curBK = min(BK, kdim - ks);
            // 加载 k_scaled = k * gScale → tempTile
            for (int idx = tid; idx < chunk_size * curBK; idx += blockDim.x) {
                int t = idx / curBK, kk = idx % curBK;
                tempTile[t * BK + kk] =
                    FastllmCudaValueToFloat(kChunk[t * kdim + ks + kk]) * gScale[t];
            }
            __syncthreads();

            // tempTile is [chunk_size, BK], need matmul: [BK, chunk_size] @ [chunk_size, BV]
            // i.e., for each (kk, vo), sum over t of tempTile[t, kk] * vNewTile[t, vo]
            for (int idx = tid; idx < curBK * BV; idx += blockDim.x) {
                int kk = idx / BV, vo = idx % BV;
                float update = 0.0f;
                #pragma unroll
                for (int t = 0; t < chunk_size; t++) {
                    update += tempTile[t * BK + kk] * vNewTile[t * BV + vo];
                }
                stateTile[(ks + kk) * BV + vo] += update;
            }
            __syncthreads();
        }
    }

    // 3. 写回 final state
    for (int idx = tid; idx < kdim * BV; idx += blockDim.x) {
        int kd = idx / BV, vo = idx % BV;
        int vcol = vStart + vo;
        if (vcol < vdim) {
            last_recurrent_state[stateBase + (size_t)kd * vdim + vcol] =
                FastllmCudaFloatToValue<T>(stateTile[idx]);
        }
    }
}
```

### 步骤 1.3：修改 FastllmChunkGatedDeltaRulePrefill 入口函数

修改 `fastllm-cuda.cu:6744` 的 `FastllmChunkGatedDeltaRulePrefill` 函数。

```cpp
void FastllmChunkGatedDeltaRulePrefill(fastllm::Data &q, fastllm::Data &k, fastllm::Data &v,
    fastllm::Data &g, fastllm::Data &attn, fastllm::Data &k_cumdecay,
    fastllm::Data &last_recurrent_state, fastllm::Data &core_attn_out) {

    int batch = q.dims[0];
    int heads = q.dims[1];
    int chunks = q.dims[2];
    int chunk_size = q.dims[3];
    int kdim = q.dims[4];
    int vdim = v.dims[4];

    core_attn_out.dataType = v.dataType;
    core_attn_out.dataDevice = v.dataDevice;
    core_attn_out.dataDeviceIds = v.dataDeviceIds;
    core_attn_out.Resize({batch, heads, chunks, chunk_size, vdim});
    core_attn_out.Allocate();

    // 判断是否使用 fused kernel 路径
    bool useFusedKernel = (q.dataType == DataType::FLOAT16 ||
                           q.dataType == DataType::BFLOAT16) &&
                          CudaEnvFlagEnabled("FASTLLM_CUDA_CHUNK_DELTA_RULE_FUSED");

    if (!useFusedKernel) {
        // 原有 FP32 batched GEMM 路径不变
        // ... (保留 L6766-6914 的原始代码)
        return;
    }

    // === 新 Fused Kernel 路径 ===
    void *qData = FastllmCudaPrepareInput(q);
    void *kData = FastllmCudaPrepareInput(k);
    void *vData = FastllmCudaPrepareInput(v);
    void *gData = FastllmCudaPrepareInput(g);
    void *attnData = FastllmCudaPrepareInput(attn);
    void *kCumData = FastllmCudaPrepareInput(k_cumdecay);
    void *stateData = FastllmCudaPrepareInput(last_recurrent_state);
    void *outData = FastllmCudaPrepareOutput(core_attn_out);

    const int BV = 32;
    const int BK = 64;
    dim3 grid((vdim + BV - 1) / BV, batch * heads);
    int threadsPerBlock = 256;
    size_t sharedMemSize = (size_t)(kdim * BV + chunk_size * BV +
                                     chunk_size * BK + chunk_size) * sizeof(float);

    if (q.dataType == DataType::FLOAT16) {
        FastllmChunkGatedDeltaRulePrefillFusedKernel<half, BV, BK>
            <<<grid, threadsPerBlock, sharedMemSize>>>(
            (half*)qData, (half*)kData, (half*)vData, (half*)gData,
            (half*)attnData, (half*)kCumData, (half*)stateData, (half*)outData,
            batch, heads, chunks, chunk_size, kdim, vdim);
    } else {
        FastllmChunkGatedDeltaRulePrefillFusedKernel<__nv_bfloat16, BV, BK>
            <<<grid, threadsPerBlock, sharedMemSize>>>(
            (__nv_bfloat16*)qData, (__nv_bfloat16*)kData, (__nv_bfloat16*)vData,
            (__nv_bfloat16*)gData, (__nv_bfloat16*)attnData, (__nv_bfloat16*)kCumData,
            (__nv_bfloat16*)stateData, (__nv_bfloat16*)outData,
            batch, heads, chunks, chunk_size, kdim, vdim);
    }

    FastllmCudaFinishInput(q, qData);
    FastllmCudaFinishInput(k, kData);
    FastllmCudaFinishInput(v, vData);
    FastllmCudaFinishInput(g, gData);
    FastllmCudaFinishInput(attn, attnData);
    FastllmCudaFinishInput(k_cumdecay, kCumData);
    FastllmCudaFinishInput(last_recurrent_state, stateData);
    FastllmCudaFinishOutput(core_attn_out, outData);
}
```

### 步骤 1.4：参数自动调优

在 kernel 启动前根据 vdim、kdim、chunk_size 自动选择 BV 和 BK：

```cpp
static inline void GetFusedKernelParams(int vdim, int kdim, int chunk_size,
    int *bv, int *bk, int *threads)
{
    // P100 max shared memory per block: 48KB
    const int MAX_SMEM = 48 * 1024;

    // 优先大 BV，提高 occupancy
    if (vdim <= 64) {
        *bv = 16;
    } else if (vdim <= 256) {
        *bv = 32;
    } else {
        *bv = 64;
    }

    // 根据 chunk_size 选 BK
    *bk = (chunk_size <= 64) ? 64 : 32;

    // 验证 shared memory 不超标
    size_t smem = (size_t)(kdim * (*bv) + chunk_size * (*bv) +
                            chunk_size * (*bk) + chunk_size) * sizeof(float);
    if (smem > MAX_SMEM) {
        *bv = 16;  // fallback 到更小的 BV
        smem = (size_t)(kdim * (*bv) + chunk_size * (*bv) +
                         chunk_size * (*bk) + chunk_size) * sizeof(float);
        if (smem > MAX_SMEM) {
            *bk = 32;  // 进一步减小 BK
        }
    }

    *threads = (chunk_size >= 64) ? 256 : 128;
}
```

---

## 阶段 2：接入模型代码（qwen3_next.cpp）

### 步骤 2.1：新增 ChunkGatedDeltaRulePrefill 操作符

需要一个新的 op 类型 `ChunkGatedDeltaRulePrefill`，在 `include/fastllm.h` 中声明：

```cpp
// 在 fastllm.h 中添加声明 (~L974 附近)
void ChunkGatedDeltaRulePrefill(Data &q, Data &k, Data &v, Data &g,
    Data &attn, Data &k_cumdecay, Data &last_recurrent_state,
    Data &core_attn_out);
```

在 `src/fastllm.cpp` 中添加 dispatch：

```cpp
void ChunkGatedDeltaRulePrefill(Data &q, Data &k, Data &v, Data &g,
    Data &attn, Data &k_cumdecay, Data &last_recurrent_state,
    Data &core_attn_out) {
    DataDevice targetDevice = q.dataDevice;
    if (targetDevice == DataDevice::CUDA) {
        CudaChunkGatedDeltaRulePrefillOp::Run(q, k, v, g, attn,
            k_cumdecay, last_recurrent_state, core_attn_out);
    } else if (targetDevice == DataDevice::CPU) {
        // CPU 实现（如有需要）
    }
}
```

### 步骤 2.2：在 cudadevice.cpp 中注册 op

在 `src/devices/cuda/cudadevice.cpp` 中注册新 op：

```cpp
class CudaChunkGatedDeltaRulePrefillOp : public Operator {
public:
    void Run(Data &q, Data &k, Data &v, Data &g,
             Data &attn, Data &k_cumdecay,
             Data &last_recurrent_state, Data &core_attn_out) {
        FastllmChunkGatedDeltaRulePrefill(q, k, v, g, attn,
            k_cumdecay, last_recurrent_state, core_attn_out);
    }
    int BatchAdapt(int batch) { return 0; }
};
```

### 步骤 2.3：替换 qwen3_next.cpp 中的 chunk_loop

修改 `qwen3_next.cpp:700-769`，将 70 行 CPU 端循环替换为 ~20 行 fused kernel 调用。

**替换前** (L700-769):
```cpp
if (prefillProfiler.enabled) { prefillProfiler.BeginSubPhase(); }
for (int i = 0; i < tot_heads / chunk_size; i++) {
    // ... ~70 行的 Split/MatMul/Cat 操作
}
core_attn_out.Reshape({core_attn_out.dims[0], core_attn_out.dims[1], -1, core_attn_out.dims.back()});
Split(core_attn_out, 2, 0, seq, core_attn_out_temp);
PermuteSelf(core_attn_out_temp, {0, 2, 1, 3});
Mul(core_attn_out_temp, 1.0f, core_attn_out);
if (prefillProfiler.enabled) { prefillProfiler.EndSubPhase("chunk_loop", i); }
```

**替换后**:
```cpp
if (prefillProfiler.enabled) { prefillProfiler.BeginSubPhase(); }
{
    // 调用 fused CUDA kernel 完成所有 chunk 处理
    ChunkGatedDeltaRulePrefill(qq, kk, vv, gg, decayMask,
        k_cumdecay, last_recurrent_state, core_attn_out);

    // core_attn_out shape: [batch, heads, chunks, chunk_size, vdim]
    // 转换为 [batch, seq, heads, vdim]
    core_attn_out.Reshape({core_attn_out.dims[0], core_attn_out.dims[1],
                           -1, core_attn_out.dims.back()});
    Split(core_attn_out, 2, 0, seq, core_attn_out_temp);
    PermuteSelf(core_attn_out_temp, {0, 2, 1, 3});
    Mul(core_attn_out_temp, 1.0f, core_attn_out);
}
if (prefillProfiler.enabled) { prefillProfiler.EndSubPhase("chunk_loop", i); }
```

**关键变化**:
- 消除 128 次 CPU 迭代 + 每迭代 ~15 kernel 发射 → 1 次 kernel 发射
- 消除 Cat 逐次拼接（fused kernel 直接写入输出位置）
- 消除 5 个 Split 的逐次调用
- 4 个中间 Data 对象不再需要（q_i, k_i, v_i, decay_mask_i, k_cumdecay_i 由 kernel 内部管理）

---

## 阶段 3：优化 post_norm 阶段

post_norm 当前耗时 1.16s (12.0%)，流程如下：

```cpp
// qwen3_next.cpp:782-795
core_attn_out.Reshape({-1, hidden});     // Reshape
z.Reshape({-1, z.dims.back()});           // Reshape
RMSNorm(core_attn_out, norm_weight);      // Kernel 1: RMSNorm
Silu(z, z);                                // Kernel 2: SiLU
MulTo(core_attn_out, z);                  // Kernel 3: gate
core_attn_out.Reshape({zShape...});       // Reshape
Linear(core_attn_out, out_proj);          // Kernel 4: MatMul (Linear)
```

### 步骤 3.1：融合 RMSNorm + SiLU + OutProj

在 `fastllm-cuda.cu` 中实现：

```cpp
template <typename T, int BLOCK_SIZE>
__global__ void FusedRMSNormSiluGateOutProjKernel(
    const T *input,      // [N, hidden]
    const T *z,           // [N, inter]
    const T *norm_weight, // [hidden]
    const T *proj_weight, // [inter, hidden]
    const T *proj_bias,   // [hidden]
    T *output,            // [N, hidden]
    int N, int hidden, int inter, float eps)
{
    // 每个 block 处理一行
    int row = blockIdx.x;
    if (row >= N) return;

    extern __shared__ float shared[];
    float *rowInput = shared;    // [hidden]
    float *rowZ     = shared;    // [inter]

    // 1. 加载 input row 和 z row 到 shared memory
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        rowInput[i] = FastllmCudaValueToFloat(input[row * hidden + i]);
    }
    for (int i = threadIdx.x; i < inter; i += blockDim.x) {
        rowZ[i] = FastllmCudaValueToFloat(z[row * inter + i]);
    }
    __syncthreads();

    // 2. RMSNorm: r = input / sqrt(mean(input^2) + eps)
    float rms = eps;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        rms += rowInput[i] * rowInput[i];
    }
    // warp reduce
    for (int offset = 16; offset > 0; offset >>= 1) {
        rms += __shfl_xor_sync(0xffffffff, rms, offset);
    }
    if (threadIdx.x == 0) {
        rms = rsqrtf(rms / hidden);
    }
    rms = __shfl_sync(0xffffffff, rms, 0);

    // 3. Apply norm * weight + SiLU(z) gate
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        float normW = FastllmCudaValueToFloat(norm_weight[i]);
        rowInput[i] = rowInput[i] * rms * normW;
    }
    __syncthreads();

    // 4. Gate: input *= silu(z)
    // SiLU: x * sigmoid(x)
    for (int i = threadIdx.x; i < inter; i += blockDim.x) {
        float zVal = rowZ[i];
        float siluZ = zVal / (1.0f + expf(-zVal));
        rowZ[i] = siluZ;
    }
    __syncthreads();

    // 5. Apply gating: rowInput *= z (broadcast)
    // 这步依赖 inter 和 hidden 的关系。通常 inter == hidden，直接点乘：
    if (inter == hidden) {
        for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
            rowInput[i] *= rowZ[i];
        }
        __syncthreads();
    }

    // 6. Output projection: output = gated @ proj_weight + proj_bias
    for (int j = threadIdx.x; j < hidden; j += blockDim.x) {
        float sum = (proj_bias != nullptr)
            ? FastllmCudaValueToFloat(proj_bias[j]) : 0.0f;
        for (int i = 0; i < inter; i++) {
            sum += rowInput[i] * FastllmCudaValueToFloat(proj_weight[i * hidden + j]);
        }
        output[row * hidden + j] = FastllmCudaFloatToValue<T>(sum);
    }
}
```

### 步骤 3.2：在模型代码中接入

修改 `qwen3_next.cpp:786-793`：

```cpp
// 原代码（4 个 kernel）:
RMSNorm(core_attn_out, norm_weight, rms_norm_eps, core_attn_out);
Silu(z, z);
MulTo(core_attn_out, z);
core_attn_out.Reshape({zShape[0], zShape[1], -1});
Linear(core_attn_out, out_proj_weight, out_proj_bias, attenInput);

// 替换为（1 个 fused kernel）:
core_attn_out.Reshape({-1, core_attn_out.dims.back()});
z.Reshape({-1, z.dims.back()});
core_attn_out.Reshape({zShape[0], zShape[1], -1});
// Fused kernel 内部完成: RMSNorm + SiLU + Gate + OutProj
FusedRMSNormSiluGateOutProj(core_attn_out, z, norm_weight,
    out_proj_weight, out_proj_bias, attenInput);
```

---

## 阶段 4：chunk_size 调优

### 步骤 4.1：增大 chunk_size

当前 `chunk_size=64` 硬编码在 `qwen3_next.cpp:640`。将其改为通过环境变量控制：

```cpp
// qwen3_next.cpp:640
int chunk_size = CudaEnvInt("FASTLLM_CHUNK_DELTA_RULE_CHUNK_SIZE", 64);
```

对于 8192 token prefill:
- chunk_size=64 → 128 iterations/层, ~15 kernel/iter → ~1920 kernel/层
- chunk_size=128 → 64 iterations/层, kernel launch 减半
- chunk_size=256 → 32 iterations/层, kernel launch 降至 1/4

**注意**: 增大 chunk_size 会增加 intermediate tensor 尺寸（如 intra-attn [chunk_size, chunk_size] 从 64×64 → 256×256），需确保不超 P100 16GB 显存。

### 步骤 4.2：chunk_prep 阶段的 chunk 合并优化

chunk_prep 的 `MatMulTransB(k_beta, kk)` 生成 attn [batch, heads, chunks, chunk_size, chunk_size]，当 chunk_size 增大时，这个 MatMul 变成：
- [batch*heads*chunks, chunk_size, kdim] × [batch*heads*chunks, kdim, chunk_size]

这实际是多个小 GEMV 的 batch，可以用 cuBLAS batched gemm 高效处理。chunk_prep 的 MatMul 本来就很大（batch*heads*chunks 次 GEMV），不会成为瓶颈。

---

## 阶段 5：声明与头文件更新

### 步骤 5.1：在 fastllm-cuda.cuh 中声明

在 `include/devices/cuda/fastllm-cuda.cuh` 中添加：

```cpp
// ChunkGatedDeltaRulePrefill fused kernel
void FastllmChunkGatedDeltaRulePrefill(
    fastllm::Data &q, fastllm::Data &k, fastllm::Data &v,
    fastllm::Data &g, fastllm::Data &attn, fastllm::Data &k_cumdecay,
    fastllm::Data &last_recurrent_state, fastllm::Data &core_attn_out);

// Fused RMSNorm + SiLU + Gate + OutProj
void FusedRMSNormSiluGateOutProj(
    fastllm::Data &input, fastllm::Data &z,
    fastllm::Data &norm_weight, fastllm::Data &proj_weight,
    fastllm::Data &proj_bias, fastllm::Data &output);
```

### 步骤 5.2：同时修改 qwen3_5.cpp

`src/models/qwen3_5.cpp` 也有相同的 chunk_loop 实现（L2077 和 L3359 附近），需同步替换。

---

## 阶段 6：测试与验证

### 步骤 6.1：正确性验证

1. **单元测试**: 在 `scripts/profile_prefill.py` 中添加 correctness check 模式：
   - 使用固定随机种子
   - 小规模输入（128 token）
   - 对比 fused kernel 输出与原始 CPU-side loop 输出
   - 容忍 1e-3 相对误差（浮点累加顺序不同）

2. **端到端测试**: 使用真实模型，512 token prompt，对比：
   - logits 输出一致性
   - 生成 token 序列一致性

### 步骤 6.2：性能验证

1. 在 8x P100 上运行 8192 token prefill profiling
2. 对比优化前后的各子阶段耗时
3. 监控 GPU 利用率（`nvidia-smi dmon -s u`）和 kernel 发射次数
4. 使用 `ncu --set full` 分析 kernel 的 occupacy 和 memory bandwidth

### 步骤 6.3：回归保护

```bash
# 环境变量控制
export FASTLLM_CUDA_CHUNK_DELTA_RULE_FUSED=1   # 开启 fused kernel (默认)
export FASTLLM_CUDA_CHUNK_DELTA_RULE_FUSED=0   # 回退原始 CPU-side loop

export FASTLLM_CHUNK_DELTA_RULE_CHUNK_SIZE=64  # chunk_size (默认 64)
export FASTLLM_CHUNK_DELTA_RULE_CHUNK_SIZE=128 # 增大 chunk_size
```

---

## 实施优先级与工作拆分

### 迭代 1：FP16 Fused Kernel（预计 2 天）

| 步骤 | 内容 | 文件 | 工作量 |
|------|------|------|--------|
| 1.1 | 理解现有 bf16 H-Kernel + O-Kernel | fastllm-cuda.cu | 0.25天 |
| 1.2 | 实现 FP16 Fused H+O kernel | fastllm-cuda.cu | 1天 |
| 1.3 | 修改入口函数 + 参数自动调优 | fastllm-cuda.cu | 0.5天 |
| 1.4 | 编译验证 + kernel debug | — | 0.25天 |

> **预期效果**: chunk_loop 从 7.68s 降至 1-2s (~4-7x 加速)

### 迭代 2：模型代码接入（预计 0.5 天）

| 步骤 | 内容 | 文件 | 工作量 |
|------|------|------|--------|
| 2.1 | 新操作符声明 + dispatch | fastllm.h, fastllm.cpp | 0.1天 |
| 2.2 | CUDA op 注册 | cudadevice.cpp | 0.1天 |
| 2.3 | 替换 chunk_loop | qwen3_next.cpp | 0.2天 |
| 2.4 | 同步修改 qwen3_5.cpp | qwen3_5.cpp | 0.1天 |

> **预期效果**: kernel launch 从 ~92k 降至 ~48（每层一次），消除 Cat 拼接

### 迭代 3：post_norm 融合（预计 0.5 天）

| 步骤 | 内容 | 文件 | 工作量 |
|------|------|------|--------|
| 3.1 | FusedRMSNormSiluGateOutProj kernel | fastllm-cuda.cu | 0.3天 |
| 3.2 | 模型代码接入 | qwen3_next.cpp | 0.2天 |

> **预期效果**: post_norm 从 1.16s 降至 0.3-0.5s

### 迭代 4：chunk_size 调优 + 性能分析（预计 0.5 天）

| 步骤 | 内容 | 文件 | 工作量 |
|------|------|------|--------|
| 4.1 | chunk_size 环境变量控制 | qwen3_next.cpp | 0.1天 |
| 4.2 | 不同 chunk_size 性能对比 | 测试脚本 | 0.2天 |
| 4.3 | ncu profiling 分析 occupancy | — | 0.2天 |

> **预期效果**: 额外 1.3-1.5x 加速

---

## 预期效果汇总

| 优化项 | 当前耗时 | 优化后 | 节省 |
|--------|---------|--------|------|
| 迭代 1: FP16 Fused Kernel (chunk_loop) | 7.68s | 1.5s | 6.18s |
| 迭代 2: 消除 CPU loop + Cat | (含在迭代1) | — | — |
| 迭代 3: post_norm 融合 | 1.16s | 0.4s | 0.76s |
| 迭代 4: chunk_size 调优 | — | 额外 1.3x | ~0.5s |
| **linear_compute 总计** | **10.25s** | **~2.0s** | **~8.2s** |

Prefill 总时间预估：45.2s → ~37s，速度从 230 tok/s 提升至 ~280 tok/s。

---

## 风险与缓解

| 风险 | 等级 | 缓解措施 |
|------|------|----------|
| Fused kernel shared memory 超 P100 48KB 限制 | 中 | 参数自动调优（步骤 1.4），BV=16 时 sMem < 48KB；若仍超则回退到分离 H+O kernel |
| FP16 warp shuffle 精度损失 | 低 | P100 支持 `__shfl_sync` 对 half 类型；关键累加在 float 中完成 |
| bf16 路径需要保持可用 | 低 | 通过模板支持两种类型；环境变量控制切换 |
| qwen3_5.cpp 差异导致 kernel 不兼容 | 低 | 两个模型的 linear attention 结构相同，仅 hidden dim 可能不同；kernel 通过参数支持任意维度 |
| 增大 chunk_size 显存不足 | 低 | 仅在 8192 token prefill 时验证；可逐次调大测试 |
| 与 8 GPU TP 交互问题 | 低 | fused kernel 不涉及跨 GPU 通信；TP 切分在外部完成 |

---

## 附录：关键文件和行号速查

| 文件 | 行号 | 内容 |
|------|------|------|
| `src/models/qwen3_next.cpp` | 587-588 | 单 token vs 多 token 分支 |
| `src/models/qwen3_next.cpp` | 620-796 | 多 token chunked prefill 全流程 |
| `src/models/qwen3_next.cpp` | 640 | `int chunk_size = 64;` |
| `src/models/qwen3_next.cpp` | 647-655 | chunk_pad 子阶段 |
| `src/models/qwen3_next.cpp` | 657-698 | chunk_prep 子阶段 |
| `src/models/qwen3_next.cpp` | 700-769 | **chunk_loop 子阶段（需替换）** |
| `src/models/qwen3_next.cpp` | 772-796 | post_norm 子阶段 |
| `src/devices/cuda/fastllm-cuda.cu` | 6411-6450 | BuildQScaledChunkKernel |
| `src/devices/cuda/fastllm-cuda.cu` | 6476-6514 | ChunkGatedDeltaRuleBatchedMatMul (cuBLAS) |
| `src/devices/cuda/fastllm-cuda.cu` | 6517-6655 | **H-Kernel (bf16 fused, 参考模板)** |
| `src/devices/cuda/fastllm-cuda.cu` | 6658-6742 | **O-Kernel (bf16 fused, 参考模板)** |
| `src/devices/cuda/fastllm-cuda.cu` | 6744-6917 | FastllmChunkGatedDeltaRulePrefill (入口) |
| `src/devices/cuda/fastllm-cuda.cu` | 6766-6767 | `useBatchedGemm` 判断 |
| `src/devices/cuda/fastllm-cuda.cu` | 6788-6866 | Batched GEMM 回退路径 (FP32/FP16 当前路径) |
| `src/devices/cuda/fastllm-cuda.cu` | 6868-6914 | bf16 fused 路径 |
| `include/fastllm.h` | ~974 | RecurrentGatedDeltaRule 声明 |
| `include/devices/cuda/fastllm-cuda.cuh` | ~490 | CUDA 函数声明区 |
