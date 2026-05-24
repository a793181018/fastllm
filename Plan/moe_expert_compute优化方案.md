# moe_expert_compute 优化方案

## 背景

**模型**: Qwen3-Coder-Next-Opus-4.6-Reasoning-Distilled (GGUF Q5_K 量化)  
**硬件**: 8x Tesla P100-PCIE-16GB  
**当前状态**: prefill 8192 token, moe_expert_compute 占 13.08s (28.9%)，其中 merge_moe 12.84s (98.2%)

### 根因

模型 MoE 专家权重使用 `DATA_GGUF_FORMAT` (Q5_K 等 5-bit 量化格式) 存储，但现有的 grouped MergeMOE 优化路径 (`TryCudaMergeMOELargeBatchFp8Grouped`) 仅支持 `FP8_E4M3` 和 `NVFP4`。GGUF 权重走通用 per-expert 回退路径 (`cudadevice.cpp` L3150-3254)：

```
每个 expert 启动 5 个独立 kernel:
  PickInput → Linear(gateup) → SwiGLU → Linear(down) → PickOutput

总 kernel launch: 48层 × ~500 experts × 5 kernel ≈ 120,000 次
每次处理平均 ~16 tokens，GPU 利用率仅 ~7%
```

---

## 总体方案

仿照已有 FP8 grouped kernel (`TryCudaMergeMOELargeBatchFp8Grouped`)，实现 GGUF grouped kernel。将 per-expert 小 kernel 合并为 3 个 grouped kernel：

1. **Grouped SwiGLU kernel** — 所有 expert 的 gate+up 计算 + SwiGLU 融合
2. **Grouped Down+Scatter kernel** — 所有 expert 的 down 计算 + 加权散列
3. **Reduce kernel** — 跨 expert 归约 (已有实现可复用)

预期：kernel launch 从 ~120,000 降至 ~150，moe_expert_compute 从 13s 降至 3-5s。

---

## 阶段 1：理解现有代码（已完成）

关键文件和作用：

| 文件 | 关键段 | 作用 |
|------|--------|------|
| `src/devices/cuda/cudadevice.cpp` L2779-2848 | `TryCudaMergeMOEBatch1GGUF` | batch=1 GGUF 路径 |
| `src/devices/cuda/cudadevice.cpp` L2947-3039 | `TryCudaMergeMOELargeBatchFp8Grouped` | FP8 grouped 入口 + 路由元数据构建 |
| `src/devices/cuda/cudadevice.cpp` L3041-3260 | `DoCudaMergeMOE` | MergeMOE 总调度函数 |
| `src/devices/cuda/cudadevice.cpp` L3150-3254 | 通用回退路径 | per-expert 循环 (当前 GGUF 走这) |
| `src/devices/cuda/moe/fastllm-moe-fp8.cu` L1754-1842 | SwiGLU grouped kernel | 模板参考 |
| `src/devices/cuda/moe/fastllm-moe-fp8.cu` L1844-1941 | Down+Scatter grouped kernel | 模板参考 |
| `src/devices/cuda/moe/fastllm-moe-fp8.cu` L3143-3156 | `FastllmMoeFp8ExpertTable` | expert table 结构体 |
| `src/devices/cuda/moe/fastllm-moe-fp8.cu` L3160-3247 | `FastllmGetMoeFp8ExpertTable` | 构建 expert table |
| `src/devices/cuda/moe/fastllm-moe-fp8.cu` L3766-3853 | `FastllmCudaTypedMergeMOEFP8E4M3GroupedIndexed` | 主机端启动函数 |
| `src/devices/cuda/fastllm-ggml-cuda.cu` L2493-2502 | `FastllmMoeGGUFMatMulQ8` | GGUF Q8 matmul 单次调用 |
| `src/devices/cuda/fastllm-ggml-cuda.cu` L2514-2605 | `FastllmCudaTypedMergeMOEGGUFBatch1` | batch=1 GGUF 完整路径 |
| `include/devices/cuda/fastllm-cuda.cuh` L420-474 | 声明区 | 函数声明 |
| `src/devices/multicuda/multicudadevice.cpp` L4108-4259 | `MultiCudaMergeMOE::Run` | 多 GPU TP split 逻辑 |

### 路由元数据结构

来自 `cudadevice.cpp` L2981-3018，与权重格式无关：

```
routeRows[totalTasks]       — 紧凑排列的被路由 token 的原始 batch row
routeScales[totalTasks]     — 对应的路由权重 (score)
routePositions[batch*topk]  — 每个 (batch, topk) slot 在紧凑数组中的位置
expertStarts[experts]       — 每个 expert 在紧凑数组中的起始偏移
expertCounts[experts]       — 每个 expert 被分配到的 token 数
totalTasks                  — 所有 expert 被分配到的 token 总数
maxExpertTasks              — 单 expert 的最大 token 数
```

### Grid 结构

Grouped kernel 使用 3D grid `(inter_dim_block, expert, chunk)`:
- **x**: 输出维度 (intermediate dim 按 block 分块)
- **y**: expert 索引
- **z**: 每个 expert 的 token chunk (每 chunk 处理 PART=8 或 PART=16 个 token)

---

## 阶段 2：新建 moe GGUF kernel 文件

**新建文件**: `src/devices/cuda/moe/fastllm-moe-gguf.cu`

### 步骤 2.1：定义 Expert Table

仿照 `FastllmMoeFp8ExpertTable` (fastllm-moe-fp8.cu L3143-3156)：

```cpp
struct FastllmMoeGGUFExpertTable {
    bool inited = false;
    int experts = 0;
    int hidden = 0;
    int inter = 0;
    uint8_t **gateWeights = nullptr;    // expert → gateup cudaData 指针
    int *gateTypes = nullptr;           // expert → ggmlType (反量化器选择)
    uint8_t **downWeights = nullptr;    // expert → down cudaData 指针
    int *downTypes = nullptr;           // expert → ggmlType
};
```

与 FP8 版本的关键差异：
- 不需要单独的 scales 指针数组 — GGUF 的 scale/min 内联在权重数据 block 结构中
- 需要 `ggmlType` 字段以便 kernel 在运行时 dispatch 正确的反量化器（Q5_K、Q8_0 等）

### 步骤 2.2：实现 Expert Table 构建函数

```cpp
static bool FastllmGetMoeGGUFExpertTable(
    fastllm::Data **weights, int weightsBatch, int hidden, int inter,
    FastllmMoeGGUFExpertTable *&table)
{
    if (weights == nullptr || weightsBatch < 4 || (weightsBatch & 1)) return false;
    int experts = weightsBatch / 2 - 1;
    if (experts <= 0) return false;

    int deviceId = FastllmCudaGetDevice();
    auto key = std::make_pair(deviceId, (const void*)weights[2]);
    static std::map<std::pair<int, const void*>, FastllmMoeGGUFExpertTable> tables;
    FastllmMoeGGUFExpertTable &cached = tables[key];

    if (cached.inited) {
        if (cached.experts != experts || cached.hidden != hidden || cached.inter != inter)
            return false;
        table = &cached;
        return true;
    }

    std::vector<uint8_t*> hGateWeights(experts, nullptr);
    std::vector<int> hGateTypes(experts, 0);
    std::vector<uint8_t*> hDownWeights(experts, nullptr);
    std::vector<int> hDownTypes(experts, 0);

    for (int e = 0; e < experts; e++) {
        int idx = (e + 1) * 2;
        fastllm::Data *gateup = weights[idx];
        fastllm::Data *down = weights[idx + 1];
        if (gateup == nullptr || down == nullptr ||
            gateup->dataType != fastllm::DataType::DATA_GGUF_FORMAT ||
            down->dataType != fastllm::DataType::DATA_GGUF_FORMAT ||
            gateup->ggmlType < 0 || down->ggmlType < 0 ||
            gateup->cudaData == nullptr || down->cudaData == nullptr)
            return false;
        hGateWeights[e] = (uint8_t*)gateup->cudaData;
        hGateTypes[e] = gateup->ggmlType;
        hDownWeights[e] = (uint8_t*)down->cudaData;
        hDownTypes[e] = down->ggmlType;
    }

    // 分配设备端指针数组并复制
    size_t ptrBytes = (size_t)experts * sizeof(uint8_t*);
    cached.gateWeights = (uint8_t**)FastllmCudaMalloc(ptrBytes);
    cached.downWeights = (uint8_t**)FastllmCudaMalloc(ptrBytes);
    size_t typeBytes = (size_t)experts * sizeof(int);
    cached.gateTypes = (int*)FastllmCudaMalloc(typeBytes);
    cached.downTypes = (int*)FastllmCudaMalloc(typeBytes);

    cudaMemcpy(cached.gateWeights, hGateWeights.data(), ptrBytes, cudaMemcpyHostToDevice);
    cudaMemcpy(cached.downWeights, hDownWeights.data(), ptrBytes, cudaMemcpyHostToDevice);
    cudaMemcpy(cached.gateTypes,  hGateTypes.data(),  typeBytes, cudaMemcpyHostToDevice);
    cudaMemcpy(cached.downTypes,  hDownTypes.data(),  typeBytes, cudaMemcpyHostToDevice);

    cached.experts = experts;
    cached.hidden = hidden;
    cached.inter = inter;
    cached.inited = true;
    table = &cached;
    return true;
}
```

### 步骤 2.3：定义 GGUF 反量化内联函数 (device)

在内核中，每个 thread 需要根据 ggmlType dispatch 到正确的反量化器。这是整个方案中最关键的部分——需要在 kernel 内部完成 GGUF block 的解量化。

```cpp
// GGUF 反量化：从 GGUF block 中解量化一个元素
__device__ __forceinline__ float DequantizeGGUFElement(
    const uint8_t *weightBlock, int localIdx, int ggmlType)
{
    // 根据 ggmlType dispatch
    // GGML_TYPE_Q5_K: block_size=256, 5-bit q + 6-bit scale + 6-bit min
    // GGML_TYPE_Q8_0: block_size=32,  8-bit q + 16-bit d
    // 通过 switch 或函数指针表 dispatch
    switch (ggmlType) {
    case GGML_TYPE_Q5_K:
        return DequantizeQ5_K(weightBlock, localIdx);
    case GGML_TYPE_Q8_0:
        return DequantizeQ8_0(weightBlock, localIdx);
    // ... 其他 GGUF 类型
    default:
        return 0.0f;
    }
}

// 从权重张量中读取一个 block_size 的 Q5_K 值
__device__ __forceinline__ void DecompressGGUFBlock(
    const uint8_t *weight, int blockIdx, int ggmlType,
    float *out, int count)
{
    const uint8_t *block = weight + (size_t)blockIdx * ggmlBlockSize(ggmlType);
    for (int i = 0; i < count; i++) {
        out[i] = DequantizeGGUFElement(block, i, ggmlType);
    }
}
```

### 步骤 2.4：实现 Grouped SwiGLU Kernel

仿照 `FastllmGemvTypedFP8E4M3GroupedTopKSwigluIndexedKernel` (L1754-1842)：

```cpp
template <typename T, int THREAD_PER_BLOCK, int PART>
__global__ void FastllmGemvTypedGGUFGroupedTopKSwigluIndexedKernel(
    T *A,                       // input: [batch, hidden]
    const int *routeRows,       // [totalTasks]
    const int *expertStarts,    // [experts]
    const int *expertCounts,    // [experts]
    uint8_t **weights,          // expert → gateup weight (GGUF encoded)
    int *ggmlTypes,             // expert → ggmlType
    T *C,                       // output: [totalTasks, inter] (SwiGLU结果)
    int maxChunks, int m, int k,  // m=hidden, k=inter
    int blockSize)              // GGUF block size (如 Q5K=256)
{
    __shared__ float sdataGate[PART][THREAD_PER_BLOCK];
    __shared__ float sdataUp[PART][THREAD_PER_BLOCK];

    int tid = threadIdx.x;
    int p = blockIdx.x;       // 输出维度块 (inter dim 的 block)
    int expert = blockIdx.y;  // expert 索引
    int chunk = blockIdx.z;   // token chunk

    int count = expertCounts[expert];
    int localBase = chunk * PART;
    if (chunk >= maxChunks || localBase >= count) return;

    int start = expertStarts[expert];
    int rows[PART];
    bool active[PART];
    #pragma unroll
    for (int x = 0; x < PART; x++) {
        int local = localBase + x;
        active[x] = local < count;
        rows[x] = active[x] ? routeRows[start + local] : 0;
        sdataGate[x][tid] = 0.0f;
        sdataUp[x][tid] = 0.0f;
    }

    uint8_t *weightData = weights[expert];
    int ggmlType = ggmlTypes[expert];
    int numBlocks = m / blockSize;  // hidden / block_size

    // 每个 thread 合作反量化 GGUF block + GEMV
    // 每个 block 处理 PART 个 token × 1 个输出维度
    for (int blk = tid; blk < numBlocks; blk += THREAD_PER_BLOCK) {
        float gateW[16], upW[16];  // 解压缩后的权重缓存

        // 从 gateup 权重中解量化 gate 部分和 up 部分
        // gate: inter 列, up: inter*2 列
        int gateBlock = p * numBlocks + blk;          // gateproj 对应 block
        int upBlock   = (p + k) * numBlocks + blk;     // upproj 对应 block

        // 解量化此 block 的 Q5_K → 256 float
        DecompressGGUFBlock(weightData, gateBlock, ggmlType, gateW, blockSize);
        DecompressGGUFBlock(weightData, upBlock,   ggmlType, upW,   blockSize);

        #pragma unroll
        for (int x = 0; x < PART; x++) {
            if (!active[x]) continue;
            T *rowInput = A + (size_t)rows[x] * m;
            float inputVals[16];
            // 加载输入并累加（与 FP8 kernel 相同的模式）
            int base = blk * blockSize;
            #pragma unroll
            for (int i = 0; i < blockSize && base + i < m; i++) {
                inputVals[i] = __half2float(rowInput[base + i]);
                sdataGate[x][tid] += inputVals[i] * gateW[i];
                sdataUp[x][tid]   += inputVals[i] * upW[i];
            }
        }
    }

    __syncthreads();
    // 规约和 SwiGLU 激活（与 FP8 版本完全相同）
    for (unsigned int s = THREAD_PER_BLOCK / 2; s > 0; s >>= 1) {
        if (tid < s) {
            #pragma unroll
            for (int x = 0; x < PART; x++) {
                sdataGate[x][tid] += sdataGate[x][tid + s];
                sdataUp[x][tid]   += sdataUp[x][tid + s];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        #pragma unroll
        for (int x = 0; x < PART; x++) {
            if (active[x]) {
                float gate = sdataGate[x][0];
                float up   = sdataUp[x][0];
                // SwiGLU: (gate / (1+e^(-gate))) * up
                C[(size_t)(start + localBase + x) * k + p] =
                    (T)((gate / (1.0f + expf(-gate))) * up);
            }
        }
    }
}
```

### 步骤 2.5：实现 Grouped Down+Scatter Kernel

仿照 `FastllmGemvTypedFP8E4M3GroupedTopKDownScatterIndexedKernel` (L1844-1941)，将 SwiGLU 结果与 down weight 计算，然后按路由权重 scatter 回 batch 输出。

核心差异：GGUF 版本需要对 down weight 做反量化，但 scatter 逻辑与 FP8 版本完全相同。

```cpp
template <typename T, int THREAD_PER_BLOCK, int PART>
__global__ void FastllmGemvTypedGGUFGroupedTopKDownScatterIndexedKernel(
    T *A,                       // SwiGLU 结果: [totalTasks, inter]
    const int *routeRows,       // [totalTasks]
    const float *routeScales,   // [totalTasks] — 路由权重
    const int *expertStarts,    // [experts]
    const int *expertCounts,    // [experts]
    uint8_t **weights,          // expert → down weight (GGUF encoded)
    int *ggmlTypes,             // expert → ggmlType
    T *C,                       // output: [batch, hidden] (累加结果)
    int maxChunks, int m, int k,  // m=inter, k=hidden
    int blockSize)              // GGUF block size
{
    __shared__ float sdata[PART][THREAD_PER_BLOCK];

    int tid = threadIdx.x;
    int p = blockIdx.x;       // 输出维度块 (hidden dim 的 block)
    int expert = blockIdx.y;
    int chunk = blockIdx.z;

    int count = expertCounts[expert];
    int localBase = chunk * PART;
    if (chunk >= maxChunks || localBase >= count) return;

    int start = expertStarts[expert];
    int rows[PART];
    float scales[PART];
    bool active[PART];
    #pragma unroll
    for (int x = 0; x < PART; x++) {
        int local = localBase + x;
        active[x] = local < count;
        rows[x] = active[x] ? routeRows[start + local] : 0;
        scales[x] = active[x] ? routeScales[start + local] : 0.0f;
        sdata[x][tid] = 0.0f;
    }

    uint8_t *weightData = weights[expert];
    int ggmlType = ggmlTypes[expert];
    int numBlocks = m / blockSize;

    for (int blk = tid; blk < numBlocks; blk += THREAD_PER_BLOCK) {
        float downW[16];  // 解压缩缓存
        DecompressGGUFBlock(weightData, p * numBlocks + blk, ggmlType, downW, blockSize);

        #pragma unroll
        for (int x = 0; x < PART; x++) {
            if (!active[x]) continue;
            T *rowA = A + (size_t)(start + localBase + x) * m;
            int base = blk * blockSize;
            #pragma unroll
            for (int i = 0; i < blockSize && base + i < m; i++) {
                sdata[x][tid] += __half2float(rowA[base + i]) * downW[i];
            }
        }
    }

    __syncthreads();
    for (unsigned int s = THREAD_PER_BLOCK / 2; s > 0; s >>= 1) {
        if (tid < s) {
            #pragma unroll
            for (int x = 0; x < PART; x++)
                sdata[x][tid] += sdata[x][tid + s];
        }
        __syncthreads();
    }

    // Scatter 带路由权重累加到 batch 输出
    if (tid == 0) {
        #pragma unroll
        for (int x = 0; x < PART; x++) {
            if (active[x]) {
                float val = sdata[x][0] * scales[x];
                atomicAdd((half*)(C + (size_t)rows[x] * k + p), (half)val);
            }
        }
    }
}
```

### 步骤 2.6：实现 kernel 选择分发器

```cpp
template <typename T>
static void LaunchFastllmGemmTypedGGUFGroupedTopKSwigluIndexed(
    T *cudaInput, const int *cudaRouteRows, const int *cudaExpertStarts,
    const int *cudaExpertCounts, uint8_t **gateWeights, int *gateTypes,
    T *cudaW1, int experts, int maxExpertTasks, int hidden, int inter,
    int blockSize)
{
    int blockM = blockSize;  // GGUF block 的 m 维度
    int blockK = 1024;       // inter 维度分块
    int ms = (inter - 1) / blockK + 1;
    int maxChunks = (maxExpertTasks + PART - 1) / PART;

    dim3 grid(ms, experts, maxChunks);
    if (PART == 8) {
        FastllmGemvTypedGGUFGroupedTopKSwigluIndexedKernel<T, THREAD, 8>
            <<<grid, THREAD>>>(cudaInput, cudaRouteRows, cudaExpertStarts,
                               cudaExpertCounts, gateWeights, gateTypes,
                               cudaW1, maxChunks, hidden, inter, blockSize);
    } else {
        FastllmGemvTypedGGUFGroupedTopKSwigluIndexedKernel<T, THREAD, 16>
            <<<grid, THREAD>>>(cudaInput, cudaRouteRows, cudaExpertStarts,
                               cudaExpertCounts, gateWeights, gateTypes,
                               cudaW1, maxChunks, hidden, inter, blockSize);
    }
}
```

### 步骤 2.7：实现主机端启动函数

```cpp
template <typename T>
static bool FastllmCudaTypedMergeMOEGGUFGroupedIndexed(
    const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &w2,
    fastllm::Data &output, fastllm::Data **weights, int weightsBatch,
    const int *routeRows, const float *routeScales, const int *routePositions,
    const int *expertStarts, const int *expertCounts,
    int batch, int topk, int totalTasks, int maxExpertTasks,
    int hidden, int inter)
{
    // 1. 参数验证
    if (batch <= 0 || topk <= 0 || totalTasks <= 0 || maxExpertTasks <= 0 ||
        hidden <= 0 || inter <= 0 || routeRows == nullptr ||
        routeScales == nullptr || routePositions == nullptr ||
        expertStarts == nullptr || expertCounts == nullptr ||
        input.dataType != GGUFTypeTraits<T>::dataType ||
        input.dataDevice != fastllm::DataDevice::CUDA ||
        input.dims.size() == 0 || input.dims[0] != batch)
        return false;

    // 2. 获取/构建 expert table
    FastllmMoeGGUFExpertTable *table = nullptr;
    if (!FastllmGetMoeGGUFExpertTable(weights, weightsBatch, hidden, inter, table))
        return false;

    int experts = table->experts;
    int blockSize = ggml_blck_size((ggml_type)table->gateTypes[0]);

    // 3. 分配中间 buffer
    w1.dataDevice = input.dataDevice;
    w2.dataDevice = input.dataDevice;
    output.dataDevice = input.dataDevice;
    w1.dataType = GGUFTypeTraits<T>::dataType;
    w1.Resize({totalTasks, inter});
    w2.dataType = GGUFTypeTraits<T>::dataType;
    w2.Resize({totalTasks, hidden});
    output.dataType = GGUFTypeTraits<T>::dataType;
    output.Resize({batch, hidden});
    w1.Allocate(false);
    w2.Allocate(false);
    output.Allocate(false);

    T *cudaInput  = (T*)FastllmCudaPrepareInput(input);
    T *cudaW1     = (T*)FastllmCudaPrepareOutput(w1);
    T *cudaW2     = (T*)FastllmCudaPrepareOutput(w2);
    T *cudaOutput = (T*)FastllmCudaPrepareOutput(output);

    // 4. 将路由元数据复制到 GPU
    int *cudaRouteRows     = (int*)FastllmCudaMalloc((size_t)totalTasks * sizeof(int));
    float *cudaRouteScales = (float*)FastllmCudaMalloc((size_t)totalTasks * sizeof(float));
    int *cudaRoutePositions = (int*)FastllmCudaMalloc((size_t)batch * topk * sizeof(int));
    int *cudaExpertStarts  = (int*)FastllmCudaMalloc((size_t)experts * sizeof(int));
    int *cudaExpertCounts  = (int*)FastllmCudaMalloc((size_t)experts * sizeof(int));

    cudaMemcpyAsync(cudaRouteRows,     routeRows,     totalTasks*sizeof(int),   cudaMemcpyHostToDevice);
    cudaMemcpyAsync(cudaRouteScales,   routeScales,   totalTasks*sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpyAsync(cudaRoutePositions, routePositions, batch*topk*sizeof(int),  cudaMemcpyHostToDevice);
    cudaMemcpyAsync(cudaExpertStarts,  expertStarts,  experts*sizeof(int),      cudaMemcpyHostToDevice);
    cudaMemcpyAsync(cudaExpertCounts,  expertCounts,  experts*sizeof(int),      cudaMemcpyHostToDevice);

    // 5. 根据 maxExpertTasks 选择 PART 参数
    if (maxExpertTasks <= 8) {
        LaunchFastllmGemmTypedGGUFGroupedTopKSwigluIndexed<T, 8>(
            cudaInput, cudaRouteRows, cudaExpertStarts, cudaExpertCounts,
            table->gateWeights, table->gateTypes, cudaW1,
            experts, maxExpertTasks, hidden, inter, blockSize);
        LaunchFastllmGemmTypedGGUFGroupedTopKDownScatterIndexed<T, 8>(
            cudaW1, cudaRouteRows, cudaRouteScales, cudaExpertStarts,
            cudaExpertCounts, table->downWeights, table->downTypes, cudaW2,
            experts, maxExpertTasks, inter, hidden, blockSize);
    } else {
        LaunchFastllmGemmTypedGGUFGroupedTopKSwigluIndexed<T, 16>(
            cudaInput, cudaRouteRows, cudaExpertStarts, cudaExpertCounts,
            table->gateWeights, table->gateTypes, cudaW1,
            experts, maxExpertTasks, hidden, inter, blockSize);
        LaunchFastllmGemmTypedGGUFGroupedTopKDownScatterIndexed<T, 16>(
            cudaW1, cudaRouteRows, cudaRouteScales, cudaExpertStarts,
            cudaExpertCounts, table->downWeights, table->downTypes, cudaW2,
            experts, maxExpertTasks, inter, hidden, blockSize);
    }

    // 6. Reduce: 将各 expert 的 down 结果按 routePositions 归约到 batch output
    LaunchFastllmGroupedMoeReduceOutputTyped(
        cudaW2, cudaRoutePositions, cudaOutput, batch, topk, hidden);

    // 7. 清理
    FastllmCudaFree(cudaRouteRows);
    FastllmCudaFree(cudaRouteScales);
    FastllmCudaFree(cudaRoutePositions);
    FastllmCudaFree(cudaExpertStarts);
    FastllmCudaFree(cudaExpertCounts);

    FastllmCudaFinishInput(input, cudaInput);
    return true;
}

// fp16 和 bf16 包装
bool FastllmCudaHalfMergeMOEGGUFGroupedIndexed(
    const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &w2,
    fastllm::Data &output, fastllm::Data **weights, int weightsBatch,
    const int *routeRows, const float *routeScales, const int *routePositions,
    const int *expertStarts, const int *expertCounts,
    int batch, int topk, int totalTasks, int maxExpertTasks, int hidden, int inter)
{
    return FastllmCudaTypedMergeMOEGGUFGroupedIndexed<half>(
        input, w1, w2, output, weights, weightsBatch,
        routeRows, routeScales, routePositions, expertStarts, expertCounts,
        batch, topk, totalTasks, maxExpertTasks, hidden, inter);
}

bool FastllmCudaBFloat16MergeMOEGGUFGroupedIndexed(
    const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &w2,
    fastllm::Data &output, fastllm::Data **weights, int weightsBatch,
    const int *routeRows, const float *routeScales, const int *routePositions,
    const int *expertStarts, const int *expertCounts,
    int batch, int topk, int totalTasks, int maxExpertTasks, int hidden, int inter)
{
    return FastllmCudaTypedMergeMOEGGUFGroupedIndexed<__nv_bfloat16>(
        input, w1, w2, output, weights, weightsBatch,
        routeRows, routeScales, routePositions, expertStarts, expertCounts,
        batch, topk, totalTasks, maxExpertTasks, hidden, inter);
}
```

---

## 阶段 3：在 cudadevice.cpp 中集成

### 步骤 3.1：添加 include

在 `src/devices/cuda/cudadevice.cpp` 头部 include 区域添加：

```cpp
#include "moe/fastllm-moe-gguf.cu"
```

### 步骤 3.2：实现入口条件检查函数

在 `cudadevice.cpp` 中，放在 `TryCudaMergeMOELargeBatchFp8Grouped` 附近 (~L2939)：

```cpp
static bool TryCudaMergeMOELargeBatchGGUFGrouped(
    Data &input, Data &output, const int32_t *indexData, const float *scoreData,
    int batch, int topk, Data &w1, Data &w2, Data **weights, int weightsBatch,
    float sharedScale, MoeGateType gateType)
{
    int minGroupedBatch = CudaEnvInt("FASTLLM_CUDA_MOE_GGUF_GROUPED_MIN_BATCH", 16);
    if (batch < minGroupedBatch ||
        gateType != MoeGateSwiglu ||
        !IsCudaMergeMoeGGUFInputType(input.dataType) ||
        input.dims.size() == 0 ||
        weightsBatch < 4 || (weightsBatch & 1) ||
        indexData == nullptr || scoreData == nullptr) {
        return false;
    }
    if (weights[0] != nullptr && sharedScale != 0.0f) {
        return false;
    }

    const int hidden = input.dims.back();
    Data *gateup = weights[2];
    Data *down = weights[3];
    if (gateup == nullptr || down == nullptr ||
        gateup->dataType != DataType::DATA_GGUF_FORMAT ||
        down->dataType != DataType::DATA_GGUF_FORMAT ||
        gateup->dims.size() != 2 || down->dims.size() != 2 ||
        gateup->dims[1] != hidden ||
        gateup->dims[0] != down->dims[1] * 2 ||
        down->dims[0] != hidden) {
        return false;
    }
    if (gateup->ggmlType < 0 || down->ggmlType < 0) {
        return false;
    }

    int inter = down->dims[1];
    int experts = weightsBatch / 2 - 1;
    if (experts <= 0) return false;

    // 验证所有 expert 权重
    for (int e = 0; e < experts; e++) {
        int idx = (e + 1) * 2;
        Data *egateup = weights[idx];
        Data *edown = weights[idx + 1];
        if (egateup == nullptr || edown == nullptr) continue;
        if (!FastllmMoeGGUFCanRunWeight(egateup, hidden, inter * 2) ||
            !FastllmMoeGGUFCanRunWeight(edown, inter, hidden)) {
            return false;
        }
    }

    // 构建路由元数据（完全复用 FP8 版本的逻辑）
    std::vector<int> expertCounts(experts, 0);
    for (int b = 0; b < batch; b++)
        for (int j = 0; j < topk; j++) {
            int expert = indexData[b * topk + j];
            if (expert < 0 || expert >= experts) return false;
            expertCounts[expert]++;
        }

    std::vector<int> expertStarts(experts, 0);
    int totalTasks = 0, maxExpertTasks = 0;
    for (int e = 0; e < experts; e++) {
        expertStarts[e] = totalTasks;
        totalTasks += expertCounts[e];
        maxExpertTasks = std::max(maxExpertTasks, expertCounts[e]);
    }
    if (totalTasks <= 0 || maxExpertTasks <= 0) return false;

    std::vector<int> offsets = expertStarts;
    std::vector<int> routeRows(totalTasks);
    std::vector<float> routeScales(totalTasks);
    std::vector<int> routePositions((size_t)batch * topk);
    for (int b = 0; b < batch; b++) {
        for (int j = 0; j < topk; j++) {
            int expert = indexData[b * topk + j];
            int pos = offsets[expert]++;
            routeRows[pos] = b;
            routeScales[pos] = scoreData[b * topk + j];
            routePositions[b * topk + j] = pos;
        }
    }

    // 调用新的 grouped kernel
    if (input.dataType == DataType::FLOAT16) {
        return FastllmCudaHalfMergeMOEGGUFGroupedIndexed(
            input, w1, w2, output, weights, weightsBatch,
            routeRows.data(), routeScales.data(), routePositions.data(),
            expertStarts.data(), expertCounts.data(),
            batch, topk, totalTasks, maxExpertTasks, hidden, inter);
    }
    return FastllmCudaBFloat16MergeMOEGGUFGroupedIndexed(
        input, w1, w2, output, weights, weightsBatch,
        routeRows.data(), routeScales.data(), routePositions.data(),
        expertStarts.data(), expertCounts.data(),
        batch, topk, totalTasks, maxExpertTasks, hidden, inter);
}
```

### 步骤 3.3：在 DoCudaMergeMOE 中插入调用点

在 `DoCudaMergeMOE` 函数中，在 `TryCudaMergeMOELargeBatchFp8Grouped` 之后、通用回退路径之前插入（即在 `cudadevice.cpp` L3148 之后）：

```cpp
// 在 L3144-3148 之后添加:
                if (CudaEnvFlagEnabled("FASTLLM_CUDA_MOE_GGUF_GROUPED_INDEXED") &&
                    TryCudaMergeMOELargeBatchGGUFGrouped(input, output, indexData, scoreData, batch, topk,
                                                         w1, w2, weights, weightsBatch, sharedScale, gateType)) {
                    return;
                }
```

环境变量默认启用（纯增益优化），通过 `FASTLLM_CUDA_MOE_GGUF_GROUPED_INDEXED=0` 关闭。

---

## 阶段 4：声明和注册

### 步骤 4.1：在 fastllm-cuda.cuh 中声明新函数

在 `include/devices/cuda/fastllm-cuda.cuh` 的 GGUF MergeMOE 声明区 (~L427 附近) 添加：

```cpp
// GGUF Grouped Indexed MergeMOE (prefill batch>1)
bool FastllmCudaHalfMergeMOEGGUFGroupedIndexed(
    const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &w2, fastllm::Data &output,
    fastllm::Data **weights, int weightsBatch,
    const int *routeRows, const float *routeScales, const int *routePositions,
    const int *expertStarts, const int *expertCounts,
    int batch, int topk, int totalTasks, int maxExpertTasks, int hidden, int inter);

bool FastllmCudaBFloat16MergeMOEGGUFGroupedIndexed(/* 同上 */);

// 工具函数
bool FastllmMoeGGUFCanRunWeight(fastllm::Data *weight, int m, int k);
bool IsCudaMergeMoeGGUFInputType(fastllm::DataType dtype);
```

### 步骤 4.2：确认工具函数可用

`FastllmMoeGGUFCanRunWeight` 已在 `fastllm-ggml-cuda.cu` L2504-2512 定义，无需重复实现。

`IsCudaMergeMoeGGUFInputType` 需要检查是否已存在，若不存在则添加：

```cpp
static inline bool IsCudaMergeMoeGGUFInputType(fastllm::DataType dtype) {
    return dtype == fastllm::DataType::FLOAT16 ||
           dtype == fastllm::DataType::BFLOAT16;
}
```

---

## 阶段 5：实现优先级与工作拆分

### 迭代 1：基础 grouped kernel（预计 2-3 天）

| 步骤 | 内容 | 文件 | 工作量 |
|------|------|------|--------|
| 2.1-2.2 | Expert table + 构建函数 | fastllm-moe-gguf.cu (新建) | 0.5天 |
| 2.3-2.4 | SwiGLU grouped kernel | fastllm-moe-gguf.cu | 1天 |
| 2.5 | Down+Scatter grouped kernel | fastllm-moe-gguf.cu | 0.5天 |
| 2.6-2.7 | 分发器 + 主机端启动函数 | fastllm-moe-gguf.cu | 0.5天 |
| 3.1-3.3 | 入口函数 + 集成 | cudadevice.cpp | 0.5天 |
| 4.1-4.2 | 声明 + 编译验证 | fastllm-cuda.cuh | 0.25天 |

> **预期效果**: moe_expert_compute 从 13s 降至 5-7s (约 2x 加速)

### 迭代 2：共享内存优化（预计 0.5 天）

- 分析 kernel 的 shared memory 使用量和 occupancy
- 调整 `THREAD_PER_BLOCK` 和 `PART` 参数
- 使用 `__ldg()` 加载 GGUF 权重以减少寄存器压力
- 将 GGUF 反量化器预编译为函数指针表避免 switch overhead

> **预期效果**: 额外 1.2-1.3x 加速

### 迭代 3：内存传输优化（预计 0.5 天）

- 使用 CUDA stream 并行化 gateup SwiGLU 和 down scatter kernel 的元数据复制
- 如果 possible，将多个 layer 的 kernel 流水线化（下一层的元数据构建与当前层的 kernel 执行重叠）
- 消除不必要的 `cudaDeviceSynchronize()` 调用

> **预期效果**: 额外 1.1-1.2x 加速

### 迭代 4：完全 Fused Kernel（长期目标，预计 3-5 天）

将 3 个 kernel（SwiGLU + DownScatter + Reduce）合并为 1 个，消除中间 buffer 的全局内存读写：
- 中间 SwiGLU 结果不去全局内存
- 直接计算 down*SwiGLU 并 scatter-atomic-add 到输出
- GGUF 反量化器通过模板参数编译时 dispatch

> **预期效果**: 额外 1.5-2x 加速，总加速达到 3-5x

---

## 阶段 6：测试和验证

### 步骤 6.1：正确性验证

1. **单元测试**: 在 `test/ops/regressionOps.cpp` 中，使用固定随机种子，构造小规模 MoE（4 expert, 128 hidden, 64 inter），对比 grouped path 和回退 path 的输出
2. **数值容差**: 由于浮点运算顺序不同（grouped 路径改变累加顺序），允许 1e-3 相对误差
3. **端到端测试**: 使用真实模型 (Qwen3-Coder-Next-Opus) 小 prompt (512 token) 验证 grouped path 输出一致

### 步骤 6.2：性能验证

1. 使用 `scripts/profile_prefill.py` 在 8x P100 上运行 8192 token 测试
2. 对比优化前后的 moe_expert_compute 耗时
3. 监控 `nvidia-smi` GPU 利用率变化
4. 使用 `ncu --set full` 分析 kernel 的 occupancy 和 memory 瓶颈

### 步骤 6.3：回归保护

```bash
# 环境变量开关
export FASTLLM_CUDA_MOE_GGUF_GROUPED_INDEXED=1  # 开启 (默认)
export FASTLLM_CUDA_MOE_GGUF_GROUPED_INDEXED=0  # 回退到原 per-expert 路径

# 最小 batch 阈值
export FASTLLM_CUDA_MOE_GGUF_GROUPED_MIN_BATCH=16
export FASTLLM_CUDA_MOE_GGUF_GROUPED_MIN_BATCH=1  # 强制所有 batch 走 grouped
```

---

## 风险与缓解

| 风险 | 等级 | 缓解措施 |
|------|------|----------|
| GGUF 反量化在 kernel 内完成，寄存器压力大、occupancy 低 | 中 | 先用 Q8_0 等简单格式验证；Q5_K 等复杂格式降级为 per-block shared memory 协作解量化 |
| Q5_K block size=256 导致 shared memory 不足 | 中 | 减小 THREAD_PER_BLOCK 到 128；或将反量化结果分多次产出 |
| weigthsBatch 的 expert 数不等于实际 expert 数 | 低 | 在入口条件检查中严格验证 |
| 不同层 GGUF type 混用导致 expert table 不一致 | 低 | 在构建 expert table 时检查所有 expert 类型一致；若不一致则 fallback |
| 与 8 GPU TP 的交互问题 (GGUF block 未对齐) | 中 | TP split 在 `MultiCudaMergeMOE::Run` 中已处理 GGUF 对齐 (`LcmInt(unit, blockSize)`)，仅需要验证 grouped path 下的 alignment |
| P100 (SM 6.0) 不支持某些 CUDA feature | 低 | 使用 CUDA 8.0 兼容的语法；用 `__ldg` 和 shared memory 而非 `__shfl_sync` 高级用法 |

---

## 附录：关键常量

```cpp
// 来自 fastllm-ggml-cuda.cu 和 ggml 库
#define QK5_K  256   // Q5_K block 大小
#define QK8_0  32    // Q8_0 block 大小
#define QK8_1  32    // Q8_1 block 大小 (量化输入)
```

```cpp
// kernel 参数调优
#define THREAD 256           // 默认 thread 数 per block
#define PART_SMALL 8         // maxExpertTasks <= 8 时的 PART
#define PART_LARGE 16        // maxExpertTasks > 8 时的 PART
```
