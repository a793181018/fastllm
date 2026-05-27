//
// GGUF MoE column-sharded with GGML-standard dequant + cuBLAS.
// Each GPU dequants its 1/gpuCount column slice to FP16, then uses cuBLAS GEMM.
// Numerically identical to the original DoCudaLinear path.
//
// Key dimensions:
//   hidden = 2048,  inter = 512 (moe_intermediate_size)
//   gateup = [2*inter, hidden] = [1024, 2048]
//   down   = [hidden, inter]    = [2048, 512]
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

#define SHARDED_QK_K    256
#define SHARDED_QK8_1   32

// ---- Q8_1 quantize kernel (preprocess input, same as original GGUF kernel) ----

template <typename T>
struct ShardedTraits;

template <> struct ShardedTraits<half> {
    __device__ static float toFloat(half v) { return __half2float(v); }
    __device__ static half fromFloat(float v) { return __float2half_rn(v); }
};
template <> struct ShardedTraits<__nv_bfloat16> {
    __device__ static float toFloat(__nv_bfloat16 v) { return __bfloat162float(v); }
    __device__ static __nv_bfloat16 fromFloat(float v) { return __float2bfloat16_rn(v); }
};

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

// ---- GGML-standard Q5_K → FP16 dequant kernel ----
// Exact copy of dequantize_block_q5_K from fastllm-ggml-cuda.cu.

static __device__ void sharded_get_scale_min_k4(int j, const uint8_t *q, uint8_t &d, uint8_t &m) {
    if (j < 4) {
        d = q[j] & 63; m = q[j + 4] & 63;
    } else {
        d = (q[j+4] & 0xF) | ((q[j-4] >> 6) << 4);
        m = (q[j+4] >>  4) | ((q[j-0] >> 6) << 4);
    }
}

template <typename dst_t>
__global__ void DequantQ5KBlock(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const block_q5_K * x = (const block_q5_K *) vx;

    const int64_t i = blockIdx.x;

    // assume 64 threads
    const int64_t tid = threadIdx.x;
    const int64_t il  = tid/16;   // il is in 0...3 — which 64-value group
    const int64_t ir  = tid%16;   // ir is in 0..15 — position within group (2 values per ir)
    const int64_t is  = 2*il;     // is is in 0..6 — scale index

    dst_t * y = yy + i*QK_K + 64*il + 2*ir;

    const float dall = __half2float(x[i].dm.x);
    const float dmin = __half2float(x[i].dm.y);

    // Vectorized load: uint16_t loads 2 bytes at once
    const uint16_t ql_val = *(const uint16_t *)(x[i].qs + 32*il + 2*ir);
    const uint16_t qh_val = *(const uint16_t *)(x[i].qh + 2*ir);
    const uint8_t ql0 = (uint8_t)(ql_val & 0xFF);
    const uint8_t ql1 = (uint8_t)(ql_val >> 8);
    const uint8_t qh0 = (uint8_t)(qh_val & 0xFF);
    const uint8_t qh1 = (uint8_t)(qh_val >> 8);

    uint8_t sc, m;
    sharded_get_scale_min_k4(is + 0, x[i].scales, sc, m);
    const float d1 = dall * sc; const float m1 = dmin * m;
    sharded_get_scale_min_k4(is + 1, x[i].scales, sc, m);
    const float d2 = dall * sc; const float m2 = dmin * m;

    uint8_t   hm  = 1 << (2*il);
    y[ 0] = ShardedTraits<dst_t>::fromFloat(d1 * ((ql0 & 0xF) + (qh0 & hm ? 16 : 0)) - m1);
    y[ 1] = ShardedTraits<dst_t>::fromFloat(d1 * ((ql1 & 0xF) + (qh1 & hm ? 16 : 0)) - m1);
    hm <<= 1;
    y[32] = ShardedTraits<dst_t>::fromFloat(d2 * ((ql0 >>  4) + (qh0 & hm ? 16 : 0)) - m2);
    y[33] = ShardedTraits<dst_t>::fromFloat(d2 * ((ql1 >>  4) + (qh1 & hm ? 16 : 0)) - m2);
}

// Host wrapper: dequant Q5_K rows to FP16
template <typename dst_t>
static void DequantQ5KRowSlice(
    const void *q5kData, dst_t *fp16Out,
    int rowStart, int numRows, int n_per_row,
    cudaStream_t stream) {
    int blocksPerRow = n_per_row / QK_K;
    int totalBlocks  = numRows * blocksPerRow;

    // First Q5_K block for rowStart
    const block_q5_K *firstBlock = (const block_q5_K *)q5kData + (size_t)rowStart * blocksPerRow;

    // Launch: one block per Q5_K super-block, 64 threads each
    DequantQ5KBlock<dst_t><<<totalBlocks, 64, 0, stream>>>(firstBlock, fp16Out);
}

// ---- BF16→FP16 conversion kernel (for P100 cuBLAS compatibility) ----
__global__ void Bf16ToFp16Kernel(const __nv_bfloat16 *src, half *dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(__bfloat162float(src[i]));
}

// ---- SwiGLU kernel ----
template <typename T>
__global__ void ShardedSwiGLUActivationKernel(
    T *gateup, int numTokens, int interSlice) {
    // gateup layout: [numTokens, interSlice*2] where first half=gate, second half=up
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= numTokens * interSlice) return;

    int row = tid / interSlice;
    int col = tid % interSlice;

    float gate = ShardedTraits<T>::toFloat(gateup[row * interSlice * 2 + col]);
    float up   = ShardedTraits<T>::toFloat(gateup[row * interSlice * 2 + col + interSlice]);
    float swiglu = (gate / (1.0f + expf(-gate))) * up;

    // Write swiglu output compactly, overwriting gate half
    gateup[row * interSlice + col] = ShardedTraits<T>::fromFloat(swiglu);
}

// ---- Scatter-add kernel (FP16/BF16 accumulator) ----

template <typename T>
__device__ void ShardedAtomicAdd(T *addr, T val);

template <> __device__ void ShardedAtomicAdd<half>(half *addr, half val) {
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

template <> __device__ void ShardedAtomicAdd<__nv_bfloat16>(__nv_bfloat16 *addr, __nv_bfloat16 val) {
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

// Scatter-add: reads FP16 down partial, writes to FP16/BF16 accumulator
template <typename T>
__global__ void ShardedScatterAddKernel(
    const half *downPartial,  // [count, hidden] FP16
    T *accum,                 // [batch, hidden] per-GPU accumulator
    const int *tokenRows,     // batch row indices
    const float *scales,      // route scales
    int count, int hidden, int batch) {

    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= count * hidden) return;

    int row = tid / hidden;
    int col = tid % hidden;

    float val = __half2float(downPartial[row * hidden + col]) * scales[row];
    int batchRow = tokenRows[row];
    T *addr = accum + (size_t)batchRow * hidden + col;
    // Deterministic: within same expert call, no two threads write to same (token, hidden_dim)
    *addr = ShardedTraits<T>::fromFloat(ShardedTraits<T>::toFloat(*addr) + val);
}

// ---- Main host function ----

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

    int interSlice = inter / gpuCount;  // 64
    if (interSlice * 2 != 128) return false; // sanity check: gateup slice = 128 rows

    // Validate Q5_K weights
    bool anyQ5 = false;
    for (int i = 0; i < numActive; i++) {
        int e = activeExperts[i];
        int idx = (e + 1) * 2;
        if (weights[idx] && weights[idx]->cudaData && weights[idx]->ggmlType == GGML_TYPE_Q5_K) {
            anyQ5 = true; break;
        }
    }
    if (!anyQ5) return false;

    cublasHandle_t cublasHandle = getFastllmCublasHandle();
    cudaStream_t stream = 0;

    // Step 1: Quantize all input tokens to Q8_1
    T *cudaInput = (T *)FastllmCudaPrepareInput(input);
    int hiddenQ8Blocks = hidden / SHARDED_QK8_1;
    block_q8_1 *q8Input = (block_q8_1 *)FastllmCudaMalloc(
        (size_t)totalTasks * hiddenQ8Blocks * sizeof(block_q8_1));
    {
        dim3 qGrid(totalTasks, (hiddenQ8Blocks + 255) / 256);
        ShardedQuantizeInputQ8_1Kernel<T><<<qGrid, 256>>>(
            cudaInput, q8Input, totalTasks, hidden);
    }

    // Step 2: Copy routing metadata to GPU
    int *cudaRouteRows   = (int *)FastllmCudaMalloc((size_t)batch * sizeof(int));
    float *cudaRouteScales = (float *)FastllmCudaMalloc((size_t)totalTasks * sizeof(float));
    int *cudaExpertStarts = (int *)FastllmCudaMalloc((size_t)experts * sizeof(int));
    int *cudaExpertCounts = (int *)FastllmCudaMalloc((size_t)experts * sizeof(int));
    cudaMemcpy(cudaRouteScales, routeScales, (size_t)totalTasks * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(cudaExpertStarts, expertStarts, (size_t)experts * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(cudaExpertCounts, expertCounts, (size_t)experts * sizeof(int), cudaMemcpyHostToDevice);

    // Step 3: Allocate per-GPU accumulator [batch, hidden] (zero-init)
    output.dataDevice = fastllm::DataDevice::CUDA;
    output.dataType = input.dataType;
    output.Resize({batch, hidden});
    output.Allocate(false);
    T *cudaOutput = (T *)FastllmCudaPrepareOutput(output);
    cudaMemset(cudaOutput, 0, (size_t)batch * hidden * sizeof(T));

    // Step 4: Allocate reusable FP16 dequant buffers (always half, cuBLAS native)
    // gateup: dequant [interSlice*2, hidden] = [128, 2048] → 256K half values → 512 KB
    // down_full: dequant [hidden, inter] = [2048, 512] → 1M half values → 2 MB
    size_t gateupFp16Count = (size_t)interSlice * 2 * hidden;   // 262144
    size_t downFp16Count   = (size_t)hidden * inter;             // 1048576
    half *gateupFp16 = (half *)FastllmCudaMalloc(gateupFp16Count * sizeof(half));
    half *downFp16   = (half *)FastllmCudaMalloc(downFp16Count * sizeof(half));

    // Step 5: Allocate temp buffers
    int maxCount = maxExpertTasks;
    half *cuTmpInputFp16 = (half *)FastllmCudaMalloc((size_t)maxCount * hidden * sizeof(half));
    half *cuTmpGateup = (half *)FastllmCudaMalloc((size_t)maxCount * interSlice * 2 * sizeof(half));
    half *cuTmpSwiglu = (half *)FastllmCudaMalloc((size_t)maxCount * interSlice * sizeof(half));
    half *cuTmpDown   = (half *)FastllmCudaMalloc((size_t)maxCount * hidden * sizeof(half));

    int blocksPerRowGateup = hidden / SHARDED_QK_K;   // 8
    int blocksPerRowDown   = inter / SHARDED_QK_K;     // 2

    // Step 6: Process each active expert
    for (int ai = 0; ai < numActive; ai++) {
        int expert = activeExperts[ai];
        int count  = expertCounts[expert];
        int start  = expertStarts[expert];
        if (count <= 0) continue;

        // --- Gateup ---
        // Dequant gateup Q5_K slice to FP16
        {
            int gateRowStart = gpuId * interSlice;
            int upRowStart   = gateRowStart + inter;

            const block_q5_K *q5kGateup = (const block_q5_K *)weights[(expert + 1) * 2]->cudaData;
            DequantQ5KRowSlice<half>(q5kGateup, gateupFp16, gateRowStart, interSlice, hidden, stream);
            DequantQ5KRowSlice<half>(q5kGateup, gateupFp16 + (size_t)interSlice * hidden,
                                     upRowStart, interSlice, hidden, stream);
        }

        // Gather input tokens → FP16 for cuBLAS
        {
            for (int t = 0; t < count; t++) {
                int row = routeRows[start + t];
                const void *src = (const uint8_t *)cudaInput + (size_t)row * hidden * sizeof(T);
                half *dst = cuTmpInputFp16 + (size_t)t * hidden;
                if constexpr (std::is_same<T, half>::value) {
                    cudaMemcpyAsync(dst, src, (size_t)hidden * sizeof(half),
                                    cudaMemcpyDeviceToDevice, stream);
                } else {
                    int threads = 256, blocks = (hidden + 255) / 256;
                    Bf16ToFp16Kernel<<<blocks, threads, 0, stream>>>(
                        (const __nv_bfloat16 *)src, dst, hidden);
                }
            }
        }

        // cuBLAS gate + up (FP16 GEMM)
        {
            float one = 1.0f, zero = 0.0f;
            // C_out[count, interSlice] = input[count, hidden] × gate_weight[interSlice, hidden]^T
            cublasGemmEx(cublasHandle,
                CUBLAS_OP_N, CUBLAS_OP_T,
                count, interSlice, hidden,
                &one,
                cuTmpInputFp16, CUDA_R_16F, hidden,
                gateupFp16, CUDA_R_16F, hidden,
                &zero,
                cuTmpGateup, CUDA_R_16F, interSlice,  // [count, interSlice]
                CUDA_R_32F, CUBLAS_GEMM_DEFAULT);

            // C_out[count, interSlice] = input[count, hidden] × up_weight[interSlice, hidden]^T
            cublasGemmEx(cublasHandle,
                CUBLAS_OP_N, CUBLAS_OP_T,
                count, interSlice, hidden,
                &one,
                cuTmpInputFp16, CUDA_R_16F, hidden,
                gateupFp16 + (size_t)interSlice * hidden, CUDA_R_16F, hidden,
                &zero,
                cuTmpGateup + (size_t)count * interSlice, CUDA_R_16F, interSlice,  // [count, interSlice] appended
                CUDA_R_32F, CUBLAS_GEMM_DEFAULT);
        }

        // SwiGLU: sigmoid(gate) * up, write back to first half (cuTmpSwiglu)
        {
            int threads = 256;
            int blocks = (count * interSlice + threads - 1) / threads;
            ShardedSwiGLUActivationKernel<half><<<blocks, threads, 0, stream>>>(
                cuTmpGateup, count, interSlice);
            // Copy gate part (now swiglu result) to cuTmpSwiglu
            cudaMemcpyAsync(cuTmpSwiglu, cuTmpGateup,
                            (size_t)count * interSlice * sizeof(half),
                            cudaMemcpyDeviceToDevice, stream);
        }

        // --- Down ---
        // Dequant FULL down weight [hidden, inter] → FP16
        {
            const block_q5_K *q5kDown = (const block_q5_K *)weights[(expert + 1) * 2 + 1]->cudaData;
            DequantQ5KRowSlice<half>(q5kDown, downFp16, 0, hidden, inter, stream);
        }

        // cuBLAS down: C[count, hidden] = swiglu[count, interSlice] × down_slice^T[interSlice, hidden]
        {
            float one = 1.0f, zero = 0.0f;
            int colStart = gpuId * interSlice;
            half *downSlice = downFp16 + colStart;

            // C = A × B^T  where B is stored as [hidden=2048, interSlice=64] in memory
            // B has stride = inter = 512 (full down matrix width, since we sliced columns)
            // cuBLAS: M=count, N=hidden, K=interSlice, lda=interSlice, ldb=inter, ldc=hidden
            cublasGemmEx(cublasHandle,
                CUBLAS_OP_N, CUBLAS_OP_T,
                count, hidden, interSlice,
                &one,
                cuTmpSwiglu, CUDA_R_16F, interSlice,          // A[M=count][K=interSlice]
                downSlice,   CUDA_R_16F, inter,                // B^T[N=hidden][K=interSlice] stored with stride=inter
                &zero,
                cuTmpDown, CUDA_R_16F, hidden,                 // C[M=count][N=hidden]
                CUDA_R_32F, CUBLAS_GEMM_DEFAULT);
        }

        // Scatter-add to per-GPU accumulator
        {
            int *tokenIdx = (int *)FastllmCudaMalloc((size_t)count * sizeof(int));
            float *tokenScales = (float *)FastllmCudaMalloc((size_t)count * sizeof(float));
            cudaMemcpy(tokenIdx, routeRows + start, (size_t)count * sizeof(int), cudaMemcpyHostToDevice);
            cudaMemcpy(tokenScales, routeScales + start, (size_t)count * sizeof(float), cudaMemcpyHostToDevice);

            int threads = 256;
            int blocks = (count * hidden + threads - 1) / threads;
            ShardedScatterAddKernel<T><<<blocks, threads, 0, stream>>>(
                cuTmpDown, cudaOutput,
                tokenIdx, tokenScales,
                count, hidden, batch);

            FastllmCudaFree(tokenScales);
            FastllmCudaFree(tokenIdx);
        }
    }

    // Step 7: Cleanup
    FastllmCudaFree(cuTmpDown);
    FastllmCudaFree(cuTmpSwiglu);
    FastllmCudaFree(cuTmpGateup);
    FastllmCudaFree(cuTmpInputFp16);
    FastllmCudaFree(downFp16);
    FastllmCudaFree(gateupFp16);
    FastllmCudaFree(cudaExpertCounts);
    FastllmCudaFree(cudaExpertStarts);
    FastllmCudaFree(cudaRouteScales);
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
