//
// GGUF MoE column-sharded CUDA kernels for 8-GPU tensor-parallel prefill.
//
// Each GPU computes 1/gpuCount of the intermediate (inter) output columns:
//   - Gateup: GPU i computes SwiGLU columns [i*interSlice, (i+1)*interSlice)
//   - Down: GPU i uses swiglu columns [i*interSlice, (i+1)*interSlice)
// NCCL AllReduce combines per-GPU partial down results into final output.
//
// Key dimensions:
//   hidden  = 2048,  inter = 512 (moe_intermediate_size)
//   gateup  = [2*inter, hidden] = [1024, 2048] (gate[0:512] + up[512:1024])
//   down    = [hidden, inter]    = [2048, 512]
//   interSlice = inter / gpuCount = 64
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

#define SHARDED_QK8_1  32
#define SHARDED_QK_K   256
#define SHARDED_TILE_W  16
#define SHARDED_PART     8
#define SHARDED_THREADS 128

// ---- Type traits ----
template <typename T> struct ShardedTraits;

template <> struct ShardedTraits<half> {
    __device__ static float toFloat(half v) { return __half2float(v); }
    __device__ static half fromFloat(float v) { return __float2half_rn(v); }
};

template <> struct ShardedTraits<__nv_bfloat16> {
    __device__ static float toFloat(__nv_bfloat16 v) { return __bfloat162float(v); }
    __device__ static __nv_bfloat16 fromFloat(float v) { return __float2bfloat16_rn(v); }
};

// ---- Q5_K helpers ----
static __device__ __forceinline__ void sharded_get_scale_min(
    int j, const uint8_t * __restrict__ scales, uint8_t &d, uint8_t &m) {
    if (j < 4) {
        d = scales[j] & 63; m = scales[j + 4] & 63;
    } else {
        d = (scales[j+4] & 0xF) | ((scales[j-4] >> 6) << 4);
        m = (scales[j+4] >>  4) | ((scales[j-0] >> 6) << 4);
    }
}

struct ShardedQ5KBlock {
    half d; half dmin; uint8_t scales[12];
    uint8_t qh[SHARDED_QK_K/8]; uint8_t qs[SHARDED_QK_K/2];
};

// ---- Atomic helpers (P100 CC 6.0 compatible) ----
template <typename T> static __device__ void sharded_atomicAdd(T *addr, T val);

template <> __device__ void sharded_atomicAdd<half>(half *addr, half val) {
#if __CUDA_ARCH__ >= 700
    atomicAdd(addr, val);
#else
    int *addr_int = (int *)addr; int old = *addr_int, assumed;
    do { assumed = old;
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

template <> __device__ void sharded_atomicAdd<__nv_bfloat16>(__nv_bfloat16 *addr, __nv_bfloat16 val) {
    int *addr_int = (int *)addr; int old = *addr_int, assumed;
    do { assumed = old;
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
}

// ---- Q8_1 quantize (same as gguf kernel) ----
template <typename T>
__global__ void ShardedQuantizeInputQ8_1Kernel(
    const T * __restrict__ input, block_q8_1 * __restrict__ q8Output,
    int totalTasks, int hidden) {
    int token = blockIdx.x;
    int block8 = blockIdx.y * blockDim.x + threadIdx.x;
    int totalQ8Blocks = hidden / SHARDED_QK8_1;
    if (token >= totalTasks || block8 >= totalQ8Blocks) return;
    const T *row = input + (size_t)token * hidden;
    int col = block8 * SHARDED_QK8_1;
    float amax = 1e-8f;
    #pragma unroll
    for (int i = 0; i < SHARDED_QK8_1; i++) {
        float v = fabsf(ShardedTraits<T>::toFloat(((const T *)(row + col))[i]));
        if (v > amax) amax = v;
    }
    float d = amax / 127.0f; float id = d != 0.0f ? 1.0f / d : 0.0f;
    block_q8_1 *out = q8Output + (size_t)token * totalQ8Blocks + block8;
    out->ds.x = __float2half_rn(d); out->ds.y = __float2half_rn(0.0f);
    #pragma unroll
    for (int i = 0; i < SHARDED_QK8_1; i++) {
        float v = ShardedTraits<T>::toFloat(((const T *)(row + col))[i]);
        out->qs[i] = (int8_t)roundf(v * id);
    }
}

// ---- Q5_K dot product for one weight row vs one Q8_1 row ----
// Computes full dot product over hidden dimension (all hidden/QK_K blocks).
static __device__ __forceinline__ float sharded_q5k_q8_full_dot(
    const ShardedQ5KBlock * __restrict__ weightRow,  // first QK_K block of this weight row
    const block_q8_1 * __restrict__ q8Row,            // Q8_1 input for one token
    int hiddenBlocks) {                                // hidden / QK_K
    float sum = 0.0f;
    for (int bk = 0; bk < hiddenBlocks; bk++) {
        const ShardedQ5KBlock *q5k = weightRow + bk;
        const block_q8_1 *q8Base = q8Row + bk * (SHARDED_QK_K / SHARDED_QK8_1);
        float d = __half2float(q5k->d), dmin = __half2float(q5k->dmin);
        const uint8_t *ql = q5k->qs, *qh = q5k->qh;
        int is = 0; uint8_t u1 = 1, u2 = 2;
        #pragma unroll
        for (int j = 0; j < SHARDED_QK_K; j += 64) {
            uint8_t sc0, m0, sc1, m1;
            sharded_get_scale_min(is+0, q5k->scales, sc0, m0);
            sharded_get_scale_min(is+1, q5k->scales, sc1, m1);
            float d1 = d * sc0, m1v = dmin * m0;
            float d2 = d * sc1, m2v = dmin * m1;
            const block_q8_1 *bq8_0 = q8Base + (j / 32), *bq8_1 = bq8_0 + 1;
            float d8_0 = __half2float(bq8_0->ds.x), d8_1 = __half2float(bq8_1->ds.x);
            #pragma unroll
            for (int l = 0; l < 32; l++) {
                sum += (d1 * ((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1v) * ((float)(int8_t)bq8_0->qs[l] * d8_0);
                sum += (d2 * ((ql[l] >> 4)  + ((qh[l] & u2) ? 16 : 0)) - m2v) * ((float)(int8_t)bq8_1->qs[l] * d8_1);
            }
            ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
        }
    }
    return sum;
}

// ---- Q5_K partial dot: only [colStart, colEnd) within a QK_K block ----
// swigluVals[0..N) maps to QK_K positions [colStart, colEnd).
static __device__ __forceinline__ float sharded_q5k_partial_dot(
    const ShardedQ5KBlock * __restrict__ q5k,   // one QK_K super-block
    const float *swigluVals,                     // swiglu values for this GPU's inter slice
    int colStart) {                              // start column within QK_K block [0, 256)

    float d = __half2float(q5k->d), dmin = __half2float(q5k->dmin);
    const uint8_t *ql = q5k->qs, *qh = q5k->qh;
    float sum = 0.0f;
    int is = 0; uint8_t u1 = 1, u2 = 2;
    int colEnd = colStart + 64;  // always 64 per GPU

    #pragma unroll
    for (int j = 0; j < SHARDED_QK_K; j += 64) {
        if (j + 64 <= colStart) { is += 2; ql += 32; u1 <<= 2; u2 <<= 2; continue; }
        if (j >= colEnd) break;

        uint8_t sc0, m0, sc1, m1;
        sharded_get_scale_min(is+0, q5k->scales, sc0, m0);
        sharded_get_scale_min(is+1, q5k->scales, sc1, m1);
        float d1 = d * sc0, m1v = dmin * m0;
        float d2 = d * sc1, m2v = dmin * m1;

        #pragma unroll
        for (int l = 0; l < 32; l++) {
            int abs0 = j + l, abs1 = j + 32 + l;
            if (abs0 >= colStart && abs0 < colEnd) {
                float q5 = d1 * ((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1v;
                sum += q5 * swigluVals[abs0 - colStart];
            }
            if (abs1 >= colStart && abs1 < colEnd) {
                float q5 = d2 * ((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2v;
                sum += q5 * swigluVals[abs1 - colStart];
            }
        }
        ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
    }
    return sum;
}

// ---- Sharded SwiGLU kernel ----
// Grid: (ceil(interSlice/TILE_W), numActive * maxChunks)
// Each GPU only computes its slice of intermediate columns.
// inter = 512, interSlice = 64, ceil(64/16) = 4 blocks X.
// gate weight rows: [gpuId*interSlice, (gpuId+1)*interSlice)
// up weight rows:  [gpuId*interSlice + inter, (gpuId+1)*interSlice + inter)
// Output: swiglu[totalTasks][interSlice]

template <typename T>
__global__ void ShardedGGUFSwiGLUKernel(
    const block_q8_1 *q8Input,
    const int *routeRows, const int *expertStarts, const int *expertCounts,
    uint8_t **weights, T *output,
    int maxChunks, int hidden, int inter,
    int gpuId, int gpuCount,
    const int *activeExperts, int numActive) {

    const int TILE_W = SHARDED_TILE_W, PART = SHARDED_PART;
    int interSlice = inter / gpuCount;  // 64

    int tid = threadIdx.x;
    int p0 = blockIdx.x * TILE_W;
    int activeIdx = blockIdx.y / maxChunks, chunk = blockIdx.y % maxChunks;
    if (activeIdx >= numActive) return;

    int expert = activeExperts[activeIdx];
    int count = expertCounts[expert];
    int localBase = chunk * PART;
    if (chunk >= maxChunks || localBase >= count) return;

    int start = expertStarts[expert];
    int hiddenQ5Blocks = hidden / SHARDED_QK_K;

    int wi = tid;
    if (wi >= TILE_W * PART) return;
    int x = wi / TILE_W, w = wi % TILE_W;
    int localTok = localBase + x;
    if (localTok >= count) return;

    int row = routeRows[start + localTok];
    int localOutIdx = p0 + w;
    if (localOutIdx >= interSlice) return;

    // Global column indices: gate in first half [0, inter), up in second half [inter, 2*inter)
    int globalGateIdx = gpuId * interSlice + localOutIdx;
    int globalUpIdx   = globalGateIdx + inter;

    const block_q8_1 *q8Row = q8Input + (size_t)row * (hidden / SHARDED_QK8_1);
    const ShardedQ5KBlock *expertWeight = (const ShardedQ5KBlock *)weights[expert];

    const ShardedQ5KBlock *gateWeightRow = expertWeight + (size_t)globalGateIdx * hiddenQ5Blocks;
    const ShardedQ5KBlock *upWeightRow   = expertWeight + (size_t)globalUpIdx   * hiddenQ5Blocks;

    float gateSum = sharded_q5k_q8_full_dot(gateWeightRow, q8Row, hiddenQ5Blocks);
    float upSum   = sharded_q5k_q8_full_dot(upWeightRow,   q8Row, hiddenQ5Blocks);

    float swiglu = (gateSum / (1.0f + expf(-gateSum))) * upSum;
    output[(size_t)(start + localTok) * interSlice + localOutIdx] = ShardedTraits<T>::fromFloat(swiglu);
}

// ---- Sharded Down + Scatter kernel ----
// Grid: (ceil(hidden/TILE_W), numActive * maxChunks)
// For each (token, hidden_idx), computes partial dot product between
// swiglu[gpuId*interSlice:(gpuId+1)*interSlice] and down weight columns in the same range.
// Scatter-adds weighted result to per-GPU accumulator [batch, hidden].
//
// Down weight layout: [hidden, inter], stored as QK_K super-blocks along inter dim.
// Each row = inter/QK_K = 2 QK_K blocks.
// GPU i processes [i*interSlice, (i+1)*interSlice) = [i*64, (i+1)*64) columns.
// For GPUs 0-3: within QK_K block 0. For GPUs 4-7: within QK_K block 1.
// interSlice = 64, QK_K = 256, so the slice is exactly 1/4 of a QK_K block.

template <typename T>
__global__ void ShardedGGUFDownKernel(
    T *swigluOutput,       // [totalTasks][interSlice] per-GPU
    const int *routeRows, const float *routeScales,
    const int *expertStarts, const int *expertCounts,
    uint8_t **weights,     // down weight pointers
    T *accum,              // [batch, hidden] per-GPU accumulator
    int maxChunks, int inter, int hidden, int batch,
    int gpuId, int gpuCount,
    const int *activeExperts, int numActive) {

    const int TILE_W = SHARDED_TILE_W, PART = SHARDED_PART;
    int interSlice = inter / gpuCount;  // 64
    int interQ5Blocks = inter / SHARDED_QK_K;  // 2

    int tid = threadIdx.x;
    int h0 = blockIdx.x * TILE_W;
    int activeIdx = blockIdx.y / maxChunks, chunk = blockIdx.y % maxChunks;
    if (activeIdx >= numActive) return;

    int expert = activeExperts[activeIdx];
    int count = expertCounts[expert];
    int localBase = chunk * PART;
    if (chunk >= maxChunks || localBase >= count) return;
    int start = expertStarts[expert];

    int wi = tid;
    if (wi >= TILE_W * PART) return;
    int x = wi / TILE_W, w = wi % TILE_W;
    int localTok = localBase + x;
    if (localTok >= count) return;

    int row = routeRows[start + localTok];
    float scale = routeScales[start + localTok];
    int hiddenIdx = h0 + w;
    if (hiddenIdx >= hidden) return;

    const ShardedQ5KBlock *downWeight = (const ShardedQ5KBlock *)weights[expert];
    if (!downWeight) return;

    // Read swiglu slice for this token as float
    T *swigluRow = swigluOutput + (size_t)(start + localTok) * interSlice;
    float swigluBuf[64];
    #pragma unroll
    for (int k = 0; k < 64; k++) {
        swigluBuf[k] = ShardedTraits<T>::toFloat(swigluRow[k]);
    }

    // QK_K block index and offset within block
    // GPU i covers global columns [i*64, (i+1)*64) in inter dim
    int colStart = gpuId * 64;
    int qkIdx = colStart / SHARDED_QK_K;      // 0 for GPU 0-3, 1 for GPU 4-7
    int offInBlock = colStart % SHARDED_QK_K; // 0, 64, 128, 192

    const ShardedQ5KBlock *q5kBlock = downWeight + (size_t)hiddenIdx * interQ5Blocks + qkIdx;

    // Partial dot: swigluBuf[0..63] maps to QK_K positions [offInBlock, offInBlock+64)
    float sum = sharded_q5k_partial_dot(q5kBlock, swigluBuf, offInBlock);

    // Atomic scatter-add to accumulator
    float val = sum * scale;
    T *addr = accum + (size_t)row * hidden + hiddenIdx;
    sharded_atomicAdd(addr, ShardedTraits<T>::fromFloat(val));
}

// ---- Host dispatch ----

template <typename T>
static bool FastllmCudaTypedMergeMOEGGUFShardedGrouped(
    const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &w2,
    fastllm::Data &output, fastllm::Data **weights, int weightsBatch,
    const int *routeRows, const float *routeScales, const int *routePositions,
    const int *expertStarts, const int *expertCounts,
    int batch, int topk, int totalTasks, int maxExpertTasks,
    int hidden, int inter,
    const std::vector<int> &activeExperts,
    int gpuId, int gpuCount) {

    int experts = weightsBatch / 2 - 1;
    int numActive = (int)activeExperts.size();
    if (numActive == 0 || totalTasks == 0 || gpuCount <= 1) return false;
    if (hidden % SHARDED_QK_K != 0 || hidden % SHARDED_QK8_1 != 0) return false;
    if (inter % gpuCount != 0) return false;

    int interSlice = inter / gpuCount;
    if (interSlice % SHARDED_TILE_W != 0) return false;

    // Validate Q5_K
    // weights[0] = shared expert gateup, weights[1] = shared expert down
    // weights[(e+1)*2] = expert e gateup, weights[(e+1)*2+1] = expert e down
    bool anyQ5 = false;
    for (int i = 0; i < numActive; i++) {
        int e = activeExperts[i];
        int idx = (e + 1) * 2;
        if (weights[idx] && weights[idx]->cudaData && weights[idx]->ggmlType == GGML_TYPE_Q5_K) {
            anyQ5 = true; break;
        }
    }
    if (!anyQ5) return false;

    int hiddenQ8Blocks = hidden / SHARDED_QK8_1;

    // 1. Quantize input
    T *cudaInput = (T *)FastllmCudaPrepareInput(input);
    block_q8_1 *q8Input = (block_q8_1 *)FastllmCudaMalloc((size_t)totalTasks * hiddenQ8Blocks * sizeof(block_q8_1));
    {
        dim3 qGrid(totalTasks, (hiddenQ8Blocks + 255) / 256);
        ShardedQuantizeInputQ8_1Kernel<T><<<qGrid, 256>>>(cudaInput, q8Input, totalTasks, hidden);
    }

    // 2. Copy routing metadata
    int *cudaRouteRows = (int *)FastllmCudaMalloc((size_t)totalTasks * sizeof(int));
    int *cudaExpertStarts = (int *)FastllmCudaMalloc((size_t)experts * sizeof(int));
    int *cudaExpertCounts = (int *)FastllmCudaMalloc((size_t)experts * sizeof(int));
    float *cudaRouteScales = (float *)FastllmCudaMalloc((size_t)totalTasks * sizeof(float));
    cudaMemcpy(cudaRouteRows, routeRows, (size_t)totalTasks * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(cudaExpertStarts, expertStarts, (size_t)experts * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(cudaExpertCounts, expertCounts, (size_t)experts * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(cudaRouteScales, routeScales, (size_t)totalTasks * sizeof(float), cudaMemcpyHostToDevice);

    // 3. Build weight pointer arrays
    // Weight indexing: weights[(e+1)*2] = expert e gateup, weights[(e+1)*2+1] = expert e down
    std::vector<uint8_t *> hostGateWeights(experts, nullptr), hostDownWeights(experts, nullptr);
    for (int e = 0; e < experts; e++) {
        int idx = (e + 1) * 2;
        if (weights[idx] && weights[idx]->cudaData) hostGateWeights[e] = (uint8_t *)weights[idx]->cudaData;
        if (weights[idx + 1] && weights[idx + 1]->cudaData) hostDownWeights[e] = (uint8_t *)weights[idx + 1]->cudaData;
    }
    uint8_t **cudaGateWeights = (uint8_t **)FastllmCudaMalloc((size_t)experts * sizeof(uint8_t *));
    uint8_t **cudaDownWeights = (uint8_t **)FastllmCudaMalloc((size_t)experts * sizeof(uint8_t *));
    cudaMemcpy(cudaGateWeights, hostGateWeights.data(), (size_t)experts * sizeof(uint8_t *), cudaMemcpyHostToDevice);
    cudaMemcpy(cudaDownWeights, hostDownWeights.data(), (size_t)experts * sizeof(uint8_t *), cudaMemcpyHostToDevice);

    int *cudaActiveExperts = (int *)FastllmCudaMalloc((size_t)numActive * sizeof(int));
    cudaMemcpy(cudaActiveExperts, activeExperts.data(), (size_t)numActive * sizeof(int), cudaMemcpyHostToDevice);

    // 4. Allocate partial swiglu [totalTasks, interSlice]
    w1.dataDevice = fastllm::DataDevice::CUDA;
    w1.dataType = input.dataType;
    w1.Resize({totalTasks, interSlice});
    w1.Allocate(false);
    T *cudaW1 = (T *)FastllmCudaPrepareOutput(w1);

    // 5. Allocate per-GPU accumulator [batch, hidden]
    output.dataDevice = fastllm::DataDevice::CUDA;
    output.dataType = input.dataType;
    output.Resize({batch, hidden});
    output.Allocate(false);
    T *cudaOutput = (T *)FastllmCudaPrepareOutput(output);
    cudaMemset(cudaOutput, 0, (size_t)batch * hidden * sizeof(T));

    // 6. SwiGLU kernel
    {
        int swiBlocksX = (interSlice + SHARDED_TILE_W - 1) / SHARDED_TILE_W;
        int maxChunks = (maxExpertTasks + SHARDED_PART - 1) / SHARDED_PART;
        int totalBlocksY = numActive * maxChunks;
        if (totalBlocksY > 0 && totalBlocksY <= 65535) {
            dim3 grid(swiBlocksX, totalBlocksY);
            ShardedGGUFSwiGLUKernel<T><<<grid, SHARDED_THREADS>>>(
                q8Input, cudaRouteRows, cudaExpertStarts, cudaExpertCounts,
                cudaGateWeights, cudaW1,
                maxChunks, hidden, inter, gpuId, gpuCount,
                cudaActiveExperts, numActive);
        }
    }

    // 7. Down+Scatter kernel
    {
        int hiddenBlocksX = (hidden + SHARDED_TILE_W - 1) / SHARDED_TILE_W;
        int maxChunks = (maxExpertTasks + SHARDED_PART - 1) / SHARDED_PART;
        int totalBlocksY = numActive * maxChunks;
        if (totalBlocksY > 0 && totalBlocksY <= 65535) {
            dim3 grid(hiddenBlocksX, totalBlocksY);
            ShardedGGUFDownKernel<T><<<grid, SHARDED_THREADS>>>(
                cudaW1, cudaRouteRows, cudaRouteScales,
                cudaExpertStarts, cudaExpertCounts,
                cudaDownWeights, cudaOutput,
                maxChunks, inter, hidden, batch, gpuId, gpuCount,
                cudaActiveExperts, numActive);
        }
    }

    // 8. Cleanup (keep w1 and output for AllReduce+scatter in multicuda layer)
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

// ---- Public API ----

bool FastllmCudaHalfMergeMOEGGUFShardedGrouped(
    const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &w2,
    fastllm::Data &output, fastllm::Data **weights, int weightsBatch,
    const int *routeRows, const float *routeScales, const int *routePositions,
    const int *expertStarts, const int *expertCounts,
    int batch, int topk, int totalTasks, int maxExpertTasks,
    int hidden, int inter,
    const std::vector<int> &activeExperts, int gpuId, int gpuCount) {
    return FastllmCudaTypedMergeMOEGGUFShardedGrouped<half>(
        input, w1, w2, output, weights, weightsBatch,
        routeRows, routeScales, routePositions,
        expertStarts, expertCounts,
        batch, topk, totalTasks, maxExpertTasks,
        hidden, inter, activeExperts, gpuId, gpuCount);
}

bool FastllmCudaBFloat16MergeMOEGGUFShardedGrouped(
    const fastllm::Data &input, fastllm::Data &w1, fastllm::Data &w2,
    fastllm::Data &output, fastllm::Data **weights, int weightsBatch,
    const int *routeRows, const float *routeScales, const int *routePositions,
    const int *expertStarts, const int *expertCounts,
    int batch, int topk, int totalTasks, int maxExpertTasks,
    int hidden, int inter,
    const std::vector<int> &activeExperts, int gpuId, int gpuCount) {
    return FastllmCudaTypedMergeMOEGGUFShardedGrouped<__nv_bfloat16>(
        input, w1, w2, output, weights, weightsBatch,
        routeRows, routeScales, routePositions,
        expertStarts, expertCounts,
        batch, topk, totalTasks, maxExpertTasks,
        hidden, inter, activeExperts, gpuId, gpuCount);
}
