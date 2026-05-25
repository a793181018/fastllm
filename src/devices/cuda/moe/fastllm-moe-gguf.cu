//
// GGUF MoE grouped CUDA kernels with sparse grid optimization.
//

#define GGML_COMMON_DECL_CUDA

#include "fastllm-cuda.cuh"
#include "fastllm.h"
#include "gguf.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <vector>

#ifdef __CUDACC__
#include <cuda_bf16.h>
#endif

// Q5_K block constants
#define MOE_QK8_1  32
#define MOE_QK_K   256

// Kernel launch config
#define MOE_SWIGLU_TILE_W 16   // output dimensions per block
#define MOE_SWIGLU_PART    8   // tokens per block
#define MOE_SWIGLU_THREADS 128
#define MOE_DOWN_TILE_W    16   // hidden output dims per block
#define MOE_DOWN_THREADS   128

// ---- Type traits for half/bf16 operations ----

template <typename T> struct MoeGGUFTraits;

template <> struct MoeGGUFTraits<half> {
    __device__ static float toFloat(half v) { return __half2float(v); }
    __device__ static half fromFloat(float v) { return __float2half_rn(v); }
};

template <> struct MoeGGUFTraits<__nv_bfloat16> {
    __device__ static float toFloat(__nv_bfloat16 v) { return __bfloat162float(v); }
    __device__ static __nv_bfloat16 fromFloat(float v) { return __float2bfloat16_rn(v); }
};

// ---- Q8_1 quantization kernel ----

template <typename T>
__global__ void FastllmGGUFQuantizeInputQ8_1Kernel(
    const T * __restrict__ input, block_q8_1 * __restrict__ q8Output,
    int totalTasks, int hidden) {

    int token = blockIdx.x;
    int block8 = blockIdx.y * blockDim.x + threadIdx.x;
    int totalQ8Blocks = hidden / MOE_QK8_1;
    if (token >= totalTasks || block8 >= totalQ8Blocks) return;

    const T *row = input + (size_t)token * hidden;
    int col = block8 * MOE_QK8_1;

    float amax = 1e-8f;
    #pragma unroll
    for (int i = 0; i < MOE_QK8_1; i++) {
        float v = fabsf(MoeGGUFTraits<T>::toFloat(((const T *)(row + col))[i]));
        if (v > amax) amax = v;
    }

    float d = amax / 127.0f;
    float id = d != 0.0f ? 1.0f / d : 0.0f;

    block_q8_1 *out = q8Output + (size_t)token * totalQ8Blocks + block8;
    out->ds.x = __float2half_rn(d);
    out->ds.y = __float2half_rn(0.0f);

    #pragma unroll
    for (int i = 0; i < MOE_QK8_1; i++) {
        float v = MoeGGUFTraits<T>::toFloat(((const T *)(row + col))[i]);
        out->qs[i] = (int8_t)roundf(v * id);
    }
}

// ---- Q5_K dequant helpers ----

// Extract scale and min for Q5_K sub-block j from packed scales[12] array
// Same as get_scale_min_k4 from GGML
static __device__ __forceinline__ void get_scale_min_q5_k4(
    int j, const uint8_t * __restrict__ scales, uint8_t &d, uint8_t &m) {
    if (j < 4) {
        d = scales[j] & 63;
        m = scales[j + 4] & 63;
    } else {
        d = (scales[j+4] & 0xF) | ((scales[j-4] >> 6) << 4);
        m = (scales[j+4] >>  4) | ((scales[j-0] >> 6) << 4);
    }
}

// Q5_K super-block structure (matches gguf.h block_q5_K)
struct Q5KBlock {
    half d;
    half dmin;
    uint8_t scales[12];
    uint8_t qh[MOE_QK_K/8];   // 32: high bits
    uint8_t qs[MOE_QK_K/2];   // 128: low 4 bits
};

// Compute dot product between one Q5_K super-block and corresponding Q8_1 blocks
// q5k: pointer to Q5_K block (one row of weight)
// q8Row: pointer to start of Q8_1 blocks for one token
// blockOffset: which Q5_K super-block index along hidden dim (0..hiddenBlocks-1)
static __device__ __forceinline__ float q5k_q8_dot(
    const Q5KBlock * __restrict__ q5k,
    const block_q8_1 * __restrict__ q8Row,
    int blockOffset) {

    float d = __half2float(q5k->d);
    float dmin = __half2float(q5k->dmin);

    // Q8_1 blocks: each Q5_K block (256 values) matches 8 Q8_1 blocks (8*32=256)
    const block_q8_1 *q8Base = q8Row + blockOffset * (MOE_QK_K / MOE_QK8_1);
    // Q5_K data pointers
    const uint8_t *ql = q5k->qs;
    const uint8_t *qh = q5k->qh;

    float sum = 0.0f;
    int is = 0;
    uint8_t u1 = 1, u2 = 2;

    // Process 4 groups of 64 values (total 256 values per super-block)
    #pragma unroll
    for (int j = 0; j < MOE_QK_K; j += 64) {
        // Extract scales for this group of 64
        uint8_t sc0, m0, sc1, m1;
        get_scale_min_q5_k4(is + 0, q5k->scales, sc0, m0);
        get_scale_min_q5_k4(is + 1, q5k->scales, sc1, m1);
        float d1 = d * sc0;
        float m1_val = dmin * m0;
        float d2 = d * sc1;
        float m2_val = dmin * m1;

        // Q8_1 block for this group: each group of 64 uses 2 Q8_1 blocks (64/32=2)
        const block_q8_1 *bq8_0 = q8Base + (j / 32);
        const block_q8_1 *bq8_1 = q8Base + (j / 32) + 1;
        float d8_0 = __half2float(bq8_0->ds.x);
        float d8_1 = __half2float(bq8_1->ds.x);

        // 32 values per sub-group
        #pragma unroll
        for (int l = 0; l < 32; l++) {
            // Q5_K value 0: low nibble of ql[l], high bit from qh[l] & u1
            float q5_0 = d1 * ((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1_val;
            float q8_0 = (float)(int8_t)bq8_0->qs[l] * d8_0;
            sum += q5_0 * q8_0;

            // Q5_K value 1: high nibble of ql[l], high bit from qh[l] & u2
            float q5_1 = d2 * ((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2_val;
            float q8_1_val = (float)(int8_t)bq8_1->qs[l] * d8_1;
            sum += q5_1 * q8_1_val;
        }

        ql += 32;
        is += 2;
        u1 <<= 2;
        u2 <<= 2;
    }

    return sum;
}

// ---- Atomic scatter helper (P100 CC 6.0 compatible) ----

template <typename T>
static __device__ void atomicAdd_moe_device(T *addr, T val);

template <>
__device__ void atomicAdd_moe_device<half>(half *addr, half val) {
#if __CUDA_ARCH__ >= 700
    atomicAdd(addr, val);
#else
    int *addr_int = (int *)addr;
    int old = *addr_int, assumed;
    do {
        assumed = old;
        half cur = *(half *)&assumed;
        half sum = __float2half_rn(__half2float(cur) + __half2float(val));
        int new_val;
        if ((uintptr_t)addr & 2) {
            unsigned short lo = (unsigned short)(assumed & 0xFFFF);
            unsigned short hi = *(unsigned short *)&sum;
            new_val = (int)((unsigned int)hi << 16 | lo);
        } else {
            unsigned short lo = *(unsigned short *)&sum;
            unsigned short hi = (unsigned short)((assumed >> 16) & 0xFFFF);
            new_val = (int)((unsigned int)hi << 16 | lo);
        }
        old = atomicCAS(addr_int, assumed, new_val);
    } while (assumed != old);
#endif
}

template <>
__device__ void atomicAdd_moe_device<__nv_bfloat16>(__nv_bfloat16 *addr, __nv_bfloat16 val) {
#if __CUDA_ARCH__ >= 800
    atomicAdd(addr, val);
#else
    int *addr_int = (int *)addr;
    int old = *addr_int, assumed;
    do {
        assumed = old;
        __nv_bfloat16 cur = *(__nv_bfloat16 *)&assumed;
        float sum = __bfloat162float(cur) + __bfloat162float(val);
        __nv_bfloat16 bf_sum = __float2bfloat16_rn(sum);
        int new_val;
        if ((uintptr_t)addr & 2) {
            unsigned short lo = (unsigned short)(assumed & 0xFFFF);
            unsigned short hi = *(unsigned short *)&bf_sum;
            new_val = (int)((unsigned int)hi << 16 | lo);
        } else {
            unsigned short lo = *(unsigned short *)&bf_sum;
            unsigned short hi = (unsigned short)((assumed >> 16) & 0xFFFF);
            new_val = (int)((unsigned int)hi << 16 | lo);
        }
        old = atomicCAS(addr_int, assumed, new_val);
    } while (assumed != old);
#endif
}

// ---- Grouped SwiGLU kernel ----
// Grid: (ceil(inter / TILE_W), numActive * maxChunks)
// Each block: TILE_W output dims × PART tokens for one active expert

template <typename T>
__global__ void GGUFGroupedSwiGLUKernel(
    const block_q8_1 *q8Input,
    const int *routeRows, const int *expertStarts, const int *expertCounts,
    uint8_t **weights,  // [experts] pointers to Q5_K weight buffers
    T *output,          // [totalTasks][inter]
    int maxChunks, int hidden, int inter,
    const int *activeExperts, int numActive) {

    const int TILE_W = MOE_SWIGLU_TILE_W;
    const int PART = MOE_SWIGLU_PART;

    int tid = threadIdx.x;
    int p0 = blockIdx.x * TILE_W;
    int activeIdx = blockIdx.y / maxChunks;
    int chunk = blockIdx.y % maxChunks;
    if (activeIdx >= numActive) return;

    int expert = activeExperts[activeIdx];
    int count = expertCounts[expert];
    int localBase = chunk * PART;
    if (chunk >= maxChunks || localBase >= count) return;

    int start = expertStarts[expert];
    int hiddenQ5Blocks = hidden / MOE_QK_K;

    // Determine which (token, output_dim) this thread handles
    int numWorkItems = TILE_W * PART;
    // Each thread handles one work item; if more work items than threads, some threads loop
    int wi = tid;
    if (wi >= numWorkItems) return;

    int x = wi / TILE_W;          // token index within chunk
    int w = wi % TILE_W;          // output dim index within tile
    int local = localBase + x;
    if (local >= count) return;

    int row = routeRows[start + local];
    int outIdx = p0 + w;
    if (outIdx >= inter) return;

    const block_q8_1 *q8Row = q8Input + (size_t)row * (hidden / MOE_QK8_1);
    const Q5KBlock *expertWeight = (const Q5KBlock *)weights[expert];
    if (expertWeight == nullptr) return;

    // Compute gate and up dot products
    float gateSum = 0.0f;
    float upSum = 0.0f;

    int gateRowOffset = outIdx * hiddenQ5Blocks;
    int upRowOffset = (outIdx + inter) * hiddenQ5Blocks;

    for (int bk = 0; bk < hiddenQ5Blocks; bk++) {
        gateSum += q5k_q8_dot(expertWeight + gateRowOffset + bk, q8Row, bk);
        upSum   += q5k_q8_dot(expertWeight + upRowOffset + bk, q8Row, bk);
    }

    // SwiGLU
    float swiglu = (gateSum / (1.0f + expf(-gateSum))) * upSum;

    // Write output
    int globalRow = start + local;
    output[(size_t)globalRow * inter + outIdx] = MoeGGUFTraits<T>::fromFloat(swiglu);
}

// ---- Grouped Down+Scatter kernel ----
// Grid: (ceil(hidden / TILE_W), numActive * maxChunks)

template <typename T>
__global__ void GGUFGroupedDownScatterKernel(
    T *A,               // SwiGLU output [totalTasks][inter]
    const int *routeRows, const float *routeScales,
    const int *expertStarts, const int *expertCounts,
    uint8_t **weights,  // [experts] pointers to Q5_K weight buffers
    T *C,               // output [batch][hidden]
    int maxChunks, int inter, int hidden, int batch,
    const int *activeExperts, int numActive) {

    const int TILE_W = MOE_DOWN_TILE_W;
    const int PART = MOE_SWIGLU_PART;

    int tid = threadIdx.x;
    int h0 = blockIdx.x * TILE_W;
    int activeIdx = blockIdx.y / maxChunks;
    int chunk = blockIdx.y % maxChunks;
    if (activeIdx >= numActive) return;

    int expert = activeExperts[activeIdx];
    int count = expertCounts[expert];
    int localBase = chunk * PART;
    if (chunk >= maxChunks || localBase >= count) return;

    int start = expertStarts[expert];
    int interQ5Blocks = inter / MOE_QK_K;

    // Thread assignment: one thread per (token, hidden_dim)
    int numWorkItems = TILE_W * PART;
    int wi = tid;
    if (wi >= numWorkItems) return;

    int x = wi / TILE_W;
    int w = wi % TILE_W;
    int local = localBase + x;
    if (local >= count) return;

    int row = routeRows[start + local];
    float scale = routeScales[start + local];
    int hiddenIdx = h0 + w;
    if (hiddenIdx >= hidden) return;

    const Q5KBlock *expertWeight = (const Q5KBlock *)weights[expert];
    if (expertWeight == nullptr) return;

    // Read SwiGLU output for this token: need Q8_1 quantization
    // For simplicity, read as FP16 directly and compute float dot product
    T *swigluRow = A + (size_t)(start + local) * inter;
    int downRowOffset = hiddenIdx * interQ5Blocks;

    float sum = 0.0f;

    // Iterate over inter dimension Q5_K blocks
    for (int bk = 0; bk < interQ5Blocks; bk++) {
        const Q5KBlock *weightBlock = expertWeight + downRowOffset + bk;

        // Q8_1 quantize swigluRow[block] on-the-fly
        // Read 256 values from swigluRow, quantize to Q8_1 style, dot product
        // For simplicity: just read FP16 values and do float dot product with dequantized Q5_K
        float d = __half2float(weightBlock->d);
        float dmin = __half2float(weightBlock->dmin);

        int base = bk * MOE_QK_K;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;

        #pragma unroll
        for (int j = 0; j < MOE_QK_K; j += 64) {
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_q5_k4(is + 0, weightBlock->scales, sc0, m0);
            get_scale_min_q5_k4(is + 1, weightBlock->scales, sc1, m1);
            float d1 = d * sc0;
            float m1_val = dmin * m0;
            float d2 = d * sc1;
            float m2_val = dmin * m1;

            #pragma unroll
            for (int l = 0; l < 32; l++) {
                // Q5_K value 0
                float q5_0 = d1 * ((weightBlock->qs[l] & 0xF) + ((weightBlock->qh[l] & u1) ? 16 : 0)) - m1_val;
                float swiglu_0 = MoeGGUFTraits<T>::toFloat(swigluRow[base + j + l]);
                sum += q5_0 * swiglu_0;

                // Q5_K value 1
                float q5_1 = d2 * ((weightBlock->qs[l] >> 4) + ((weightBlock->qh[l] & u2) ? 16 : 0)) - m2_val;
                float swiglu_1 = MoeGGUFTraits<T>::toFloat(swigluRow[base + j + 32 + l]);
                sum += q5_1 * swiglu_1;
            }

            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }

    // Scatter-add with score
    float val = sum * scale;
    // Use atomicAdd for safety (different experts may write to same row)
    T *addr = C + (size_t)row * hidden + hiddenIdx;
    atomicAdd_moe_device(addr, MoeGGUFTraits<T>::fromFloat(val));
}

// ---- Host function ----

template <typename T>
static bool FastllmCudaTypedMergeMOEGGUFGroupedIndexed(
    const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &w2,
    fastllm::Data &output, fastllm::Data **weights, int weightsBatch,
    const int *routeRows, const float *routeScales, const int *routePositions,
    const int *expertStarts, const int *expertCounts,
    int batch, int topk, int totalTasks, int maxExpertTasks,
    int hidden, int inter,
    const std::vector<int> &activeExperts) {

    int experts = weightsBatch / 2 - 1;
    int numActive = (int)activeExperts.size();
    if (numActive == 0 || totalTasks == 0) return false;
    if (hidden % MOE_QK_K != 0 || hidden % MOE_QK8_1 != 0 || inter % MOE_QK_K != 0 || inter % MOE_QK8_1 != 0) return false;

    // Validate Q5_K weights
    for (int i = 0; i < numActive; i++) {
        int e = activeExperts[i];
        if (!weights[e * 2] || !weights[e * 2]->cudaData ||
            !weights[e * 2 + 1] || !weights[e * 2 + 1]->cudaData) return false;
        if (weights[e * 2]->ggmlType != GGML_TYPE_Q5_K) return false;
    }

    int hiddenQ8Blocks = hidden / MOE_QK8_1;

    // Step 1: Quantize all input tokens to Q8_1
    T *cudaInput = (T *)FastllmCudaPrepareInput(input);
    block_q8_1 *q8Input = (block_q8_1 *)FastllmCudaMalloc(
        (size_t)totalTasks * hiddenQ8Blocks * sizeof(block_q8_1));
    {
        dim3 qGrid(totalTasks, (hiddenQ8Blocks + 255) / 256);
        FastllmGGUFQuantizeInputQ8_1Kernel<T><<<qGrid, 256>>>(
            cudaInput, q8Input, totalTasks, hidden);
    }

    // Step 2: Copy routing metadata to GPU
    int *cudaRouteRows = (int *)FastllmCudaMalloc((size_t)totalTasks * sizeof(int));
    int *cudaExpertStarts = (int *)FastllmCudaMalloc((size_t)experts * sizeof(int));
    int *cudaExpertCounts = (int *)FastllmCudaMalloc((size_t)experts * sizeof(int));
    float *cudaRouteScales = (float *)FastllmCudaMalloc((size_t)totalTasks * sizeof(float));

    cudaMemcpy(cudaRouteRows, routeRows, (size_t)totalTasks * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(cudaExpertStarts, expertStarts, (size_t)experts * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(cudaExpertCounts, expertCounts, (size_t)experts * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(cudaRouteScales, routeScales, (size_t)totalTasks * sizeof(float), cudaMemcpyHostToDevice);

    // Step 3: Build GPU weight pointer array
    std::vector<uint8_t *> hostGateWeights(experts, nullptr);
    std::vector<uint8_t *> hostDownWeights(experts, nullptr);
    for (int e = 0; e < experts; e++) {
        if (weights[e * 2] && weights[e * 2]->cudaData)
            hostGateWeights[e] = (uint8_t *)weights[e * 2]->cudaData;
        if (weights[e * 2 + 1] && weights[e * 2 + 1]->cudaData)
            hostDownWeights[e] = (uint8_t *)weights[e * 2 + 1]->cudaData;
    }
    uint8_t **cudaGateWeights = (uint8_t **)FastllmCudaMalloc((size_t)experts * sizeof(uint8_t *));
    uint8_t **cudaDownWeights = (uint8_t **)FastllmCudaMalloc((size_t)experts * sizeof(uint8_t *));
    cudaMemcpy(cudaGateWeights, hostGateWeights.data(), (size_t)experts * sizeof(uint8_t *), cudaMemcpyHostToDevice);
    cudaMemcpy(cudaDownWeights, hostDownWeights.data(), (size_t)experts * sizeof(uint8_t *), cudaMemcpyHostToDevice);

    // Step 4: Copy activeExperts to GPU
    int *cudaActiveExperts = (int *)FastllmCudaMalloc((size_t)numActive * sizeof(int));
    cudaMemcpy(cudaActiveExperts, activeExperts.data(), (size_t)numActive * sizeof(int), cudaMemcpyHostToDevice);

    // Step 5: Allocate SwiGLU output
    w1.dataDevice = fastllm::DataDevice::CUDA;
    w1.dataType = input.dataType;
    w1.Resize({totalTasks, inter});
    w1.Allocate(false);
    T *cudaW1 = (T *)FastllmCudaPrepareOutput(w1);

    // Step 6: Allocate final output (zero-initialized)
    output.dataDevice = fastllm::DataDevice::CUDA;
    output.dataType = input.dataType;
    output.Resize({batch, hidden});
    output.Allocate(false);
    T *cudaOutput = (T *)FastllmCudaPrepareOutput(output);
    cudaMemset(cudaOutput, 0, (size_t)batch * hidden * sizeof(T));

    // Step 7: Launch SwiGLU grouped kernel
    {
        int interBlocks = (inter + MOE_SWIGLU_TILE_W - 1) / MOE_SWIGLU_TILE_W;
        int maxChunks = (maxExpertTasks + MOE_SWIGLU_PART - 1) / MOE_SWIGLU_PART;
        int totalBlocksY = numActive * maxChunks;

        if (totalBlocksY > 0 && totalBlocksY <= 65535) {
            dim3 grid(interBlocks, totalBlocksY);
            GGUFGroupedSwiGLUKernel<T><<<grid, MOE_SWIGLU_THREADS>>>(
                q8Input, cudaRouteRows, cudaExpertStarts, cudaExpertCounts,
                cudaGateWeights, cudaW1,
                maxChunks, hidden, inter,
                cudaActiveExperts, numActive);
        }
    }

    // Step 8: Launch Down+Scatter grouped kernel
    {
        int hiddenBlocks = (hidden + MOE_DOWN_TILE_W - 1) / MOE_DOWN_TILE_W;
        int maxChunks = (maxExpertTasks + MOE_SWIGLU_PART - 1) / MOE_SWIGLU_PART;
        int totalBlocksY = numActive * maxChunks;

        if (totalBlocksY > 0 && totalBlocksY <= 65535) {
            dim3 grid(hiddenBlocks, totalBlocksY);
            GGUFGroupedDownScatterKernel<T><<<grid, MOE_DOWN_THREADS>>>(
                cudaW1, cudaRouteRows, cudaRouteScales,
                cudaExpertStarts, cudaExpertCounts,
                cudaDownWeights, cudaOutput,
                maxChunks, inter, hidden, batch,
                cudaActiveExperts, numActive);
        }
    }

    // Step 9: Cleanup
    FastllmCudaFree(cudaActiveExperts);
    FastllmCudaFree(cudaDownWeights);
    FastllmCudaFree(cudaGateWeights);
    FastllmCudaFree(cudaRouteScales);
    FastllmCudaFree(cudaExpertCounts);
    FastllmCudaFree(cudaExpertStarts);
    FastllmCudaFree(cudaRouteRows);
    FastllmCudaFree(q8Input);
    FastllmCudaFinishInput(input, cudaInput);
    FastllmCudaFinishOutput(output, cudaOutput);

    return true;
}

// ---- Public API wrappers ----

bool FastllmCudaHalfMergeMOEGGUFGroupedIndexed(
    const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &w2,
    fastllm::Data &output, fastllm::Data **weights, int weightsBatch,
    const int *routeRows, const float *routeScales, const int *routePositions,
    const int *expertStarts, const int *expertCounts,
    int batch, int topk, int totalTasks, int maxExpertTasks,
    int hidden, int inter,
    const std::vector<int> &activeExperts) {
    return FastllmCudaTypedMergeMOEGGUFGroupedIndexed<half>(
        input, w1, w2, output, weights, weightsBatch,
        routeRows, routeScales, routePositions,
        expertStarts, expertCounts,
        batch, topk, totalTasks, maxExpertTasks,
        hidden, inter, activeExperts);
}

bool FastllmCudaBFloat16MergeMOEGGUFGroupedIndexed(
    const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &w2,
    fastllm::Data &output, fastllm::Data **weights, int weightsBatch,
    const int *routeRows, const float *routeScales, const int *routePositions,
    const int *expertStarts, const int *expertCounts,
    int batch, int topk, int totalTasks, int maxExpertTasks,
    int hidden, int inter,
    const std::vector<int> &activeExperts) {
    return FastllmCudaTypedMergeMOEGGUFGroupedIndexed<__nv_bfloat16>(
        input, w1, w2, output, weights, weightsBatch,
        routeRows, routeScales, routePositions,
        expertStarts, expertCounts,
        batch, topk, totalTasks, maxExpertTasks,
        hidden, inter, activeExperts);
}
