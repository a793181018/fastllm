//
// Created by huangyuyang on 6/13/23.
//

#include "utils.h"

#include "executor.h"

#include "devices/cpu/cpudevice.h"
#include "devices/disk/diskdevice.h"

#ifdef __ANDROID__
#include <android/log.h>
#endif

#ifdef USE_CUDA
#include "devices/cuda/cudadevice.h"
#include "devices/cuda/fastllm-cuda.cuh"
#include "devices/multicuda/multicudadevice.h"
#include "devices/multicuda/fastllm-multicuda.cuh"
#endif

#ifdef USE_TFACC
#include "devices/tfacc/tfaccdevice.h"
#endif

#ifdef USE_TOPS
#include "devices/tops/topsdevice.h"
#endif

#ifdef USE_NUMA
#include "devices/numa/numadevice.h"
#endif

#ifdef USE_NUMAS
#include "devices/numas/numasdevice.h"
#endif

namespace fastllm {
    Executor::Executor() {
        this->devices.clear();
#ifdef USE_CUDA
        if (FastllmCudaGetDeviceCount() > 0) {
            this->devices.push_back((BaseDevice*) new CudaDevice());
            this->devices.push_back((BaseDevice*) new MultiCudaDevice((CudaDevice*)this->devices.back()));
        }
#endif
#ifdef USE_TOPS
        this->devices.push_back((BaseDevice*) new TopsDevice());
#endif
#ifdef USE_TFACC
        this->devices.push_back((BaseDevice*) new TfaccDevice());
#endif
#ifdef USE_NUMA
        try {
            if (GetFastllmEnv().activateNuma) {
                printf("ACTIVATE NUMA = ON\n");
                this->devices.push_back((BaseDevice*) new NumaDevice());
            }
        } catch (...) {
        }
#endif

#ifdef USE_NUMAS
        this->devices.push_back((BaseDevice*) new NumasDevice());
#endif
        this->devices.push_back((BaseDevice*) new DiskDevice());
        this->devices.push_back((BaseDevice*) new CpuDevice());
    }

    Executor::~Executor() {
        for (int i = 0; i < devices.size(); i++) {
            delete devices[i];
        }
    }

    void Executor::ClearDevices() {
        this->devices.clear();
    }

    void Executor::AddDevice(fastllm::BaseDevice *device) {
        this->devices.push_back(device);
    }

    std::string Executor::GetFirstDeviceType() {
        return this->devices[0]->deviceType;
    }

    void Executor::SetFirstDevice(const std::string &device) {
        auto temp = this->devices;
        this->devices.clear();
        for (int i = 0; i < temp.size(); i++) {
            if (StartWith(device, temp[i]->deviceType)) {
                this->devices.push_back(temp[i]);
                this->devices.back()->deviceIds = ParseDeviceIds(device, temp[i]->deviceType, this->devices.back()->deviceIdsRatio);
            }
        }
        for (int i = 0; i < temp.size(); i++) {
            if (!StartWith(device, temp[i]->deviceType)) {
                this->devices.push_back(temp[i]);
            }
        }

        this->firstDevice = device;
    }

    bool Executor::HasDevice(const std::string &deviceType) {
        for (int i = 0; i < devices.size(); i++) {
            if (devices[i]->deviceType == deviceType) {
                return true;
            }
        }
        return false;
    }

    std::vector <int> Executor::GetDeviceIds(const std::string &device) {
        for (int i = 0; i < devices.size(); i++) {
            if (StartWith(devices[i]->deviceType, device)) {
                return devices[i]->deviceIds;
            }
        }
        return {0};
    }

    bool Executor::CanRunOnFirstDevice(const std::string &opType, const fastllm::DataDict &datas, const fastllm::FloatDict &floatParams,
                       const fastllm::IntDict &intParams) {     
        return this->devices[0]->CanRun(opType, datas, floatParams, intParams);
    }

    // 向多维度 profiler map 中累加时间
    static void AddDetailedTime(std::map<std::string, double> &m, const std::string &key, double t) {
        m[key] += t;
    }

    // 生成层级 key: "L{layer}.{opType}"，若 layer 无效则返回空
    static std::string LayerKey(int layer, const std::string &opType) {
        if (layer < 0) return "";
        return "L" + std::to_string(layer) + "." + opType;
    }

    // 生成 chunk key: "C{chunk}.{suffix}"，若 chunk 无效则返回空
    static std::string ChunkKey(int chunk, const std::string &suffix) {
        if (chunk < 0) return "";
        return "C" + std::to_string(chunk) + "." + suffix;
    }

    // 生成设备 key: "{devType}:{id}.{opType}"
    static std::string DevKey(BaseDevice *device, const std::string &opType) {
        if (!device || device->deviceIds.empty()) return "";
        return device->deviceType + ":" + std::to_string(device->deviceIds[0]) + "." + opType;
    }

    void Executor::Run(const std::string &opType, const fastllm::DataDict &datas, const fastllm::FloatDict &floatParams,
                       const fastllm::IntDict &intParams) {
        if (detailedProfilerEnabled) {
            ForceDeviceSync();
        }
        auto st = std::chrono::system_clock::now();
        bool lockInCPU = false;
        if (GetKVCacheInCPU() || GetHistoryCacheInCPU()) {
            for (auto &it: datas) {
                if (intParams.find(it.first + "___batch") != intParams.end()) {
                    int batch = intParams.find(it.first + "___batch")->second;
                    for (int i = 0; i < batch; i++) {
                        lockInCPU |= (((Data**)it.second)[i] && ((Data**)it.second)[i]->lockInCPU);
                    }
                } else {
                    lockInCPU |= (it.second && it.second->lockInCPU);
                }
            }
        }

        bool run = false;
        BaseDevice *usedDevice = nullptr;

        // ── 阶段1: dispatch ──
        for (auto device: devices) {
            if (lockInCPU && device->deviceType != "cpu") {
                continue;
            }
            if (device->CanRun(opType, datas, floatParams, intParams)) {
                usedDevice = device;
#ifdef USE_CUDA
                if (device->deviceType == "cuda" && device->deviceIds.size() > 0) {
                    FastllmCudaSetDevice(device->deviceIds[0]);
                }
                if (device->deviceType == "multicuda" && device->deviceIds.size() > 0) {
                    FastllmMultiCudaSetDevice(device->deviceIds);
                    if (device->deviceIdsRatio.size() > 0) {
                        FastllmMultiCudaSetDeviceRatio(device->deviceIdsRatio);
                    }
                }
#endif
                break;
            }
        }

        if (!usedDevice) {
            ErrorInFastLLM("Can't run " + opType + " in any device.");
        }

        auto afterDispatch = std::chrono::system_clock::now();

        // ── 阶段2: IO (ToDevice) ──
        bool intParamsSize = intParams.size();
        for (auto &it: datas) {
            if (intParamsSize > 0 && intParams.find(it.first + "___batch") != intParams.end()) {
                int batch = intParams.find(it.first + "___batch")->second;
                if ((it.first == "weights" || it.first == "biass") && ((Data**)it.second)[2]) {
                    if ((usedDevice->deviceType == "cpu" || usedDevice->deviceType == "numa" || usedDevice->deviceType == "tfacc" || usedDevice->deviceType == "disk") &&
                        ((Data**)it.second)[2]->dataDevice == DataDevice::CPU) {
                        continue;
                    }
                    if ((usedDevice->deviceType == "cuda" || usedDevice->deviceType == "multicuda") && ((Data**)it.second)[2]->dataDevice == DataDevice::CUDA) {
                        continue;
                    }
                }
                if ((it.first == "biass") && !((Data**)it.second)[2]) {
                    continue;
                }
                for (int i = 0; i < batch; i++) {
                    if (((Data**)it.second)[i]) {
                        ((Data**)it.second)[i]->ToDevice((void *) usedDevice);
                    }
                }
            } else {
                if (it.second) {
                    bool copyData = true;
                    if (it.first == "output") {
                        copyData = false;
                    } else if (opType == "SelectExpert" && (it.first == "index" || it.first == "score")) {
                        copyData = false;
                    }
                    it.second->ToDevice((void *) usedDevice, copyData);
                }
            }
        }
        auto afterIO = std::chrono::system_clock::now();

        // ── 阶段3: prep (Reshape) ──
        usedDevice->Reshape(opType, datas, floatParams, intParams);
        auto afterPrep = std::chrono::system_clock::now();

        // ── 阶段4: kernel ──
        usedDevice->Run(opType, datas, floatParams, intParams);
        auto afterKernel = std::chrono::system_clock::now();
        run = true;

        if (!run) {
            ErrorInFastLLM("Can't run " + opType + " in any device.");
        }

        // ── 详细 profiler 记录 ──
        if (detailedProfilerEnabled) {
            ForceDeviceSync();
            auto now = std::chrono::system_clock::now();
            double kernelElapsed = GetSpan(afterPrep, afterKernel);
            double ioElapsed     = GetSpan(afterDispatch, afterIO);
            double prepElapsed   = GetSpan(afterIO, afterPrep);
            double dispatchElapsed = GetSpan(st, afterDispatch);

            // 确定 layer (优先 intParams，其次 currentLayer)
            int layer = currentLayer;
            auto layerIt = intParams.find("layer");
            if (layerIt != intParams.end()) layer = layerIt->second;
            int chunk = currentChunk;

            std::string lk = LayerKey(layer, opType);
            std::string ck = ChunkKey(chunk, opType);
            std::string dk = DevKey(usedDevice, opType);
            std::string lck = (chunk >= 0 && layer >= 0) ? ChunkKey(chunk, "L" + std::to_string(layer) + "." + opType) : "";

            // 按 op 类型聚合
            AddDetailedTime(kernelProfiler, opType, kernelElapsed);
            AddDetailedTime(ioProfiler, opType, ioElapsed);
            AddDetailedTime(prepProfiler, opType, prepElapsed);
            AddDetailedTime(dispatchProfiler, opType, dispatchElapsed);

            // 逐层
            if (!lk.empty()) {
                AddDetailedTime(layerKernelProfiler, lk, kernelElapsed);
                AddDetailedTime(layerIoProfiler, lk, ioElapsed);
                AddDetailedTime(layerPrepProfiler, lk, prepElapsed);
                layerCallCount[lk]++;
            }

            // 逐卡
            if (!dk.empty()) {
                AddDetailedTime(devKernelProfiler, dk, kernelElapsed);
            }
            if (!lk.empty() && !dk.empty()) {
                AddDetailedTime(devLayerKernelProfiler, DevKey(usedDevice, "L" + std::to_string(layer) + "." + opType), kernelElapsed);
            }

            // 逐 chunk
            if (!ck.empty()) {
                AddDetailedTime(chunkOpProfiler, ck, kernelElapsed);
            }
            if (!lck.empty()) {
                AddDetailedTime(chunkLayerProfiler, lck, kernelElapsed);
            }
        }

        float spend = GetSpan(st, std::chrono::system_clock::now());
        profiler[opType] += spend;
    }

    void Executor::RunOnDevice(const std::string &deviceType,
                               const std::string &opType,
                               const fastllm::DataDict &datas,
                               const fastllm::FloatDict &floatParams,
                               const fastllm::IntDict &intParams) {
        if (detailedProfilerEnabled) {
            ForceDeviceSync();
        }
        auto st = std::chrono::system_clock::now();

        // ── dispatch ──
        BaseDevice *usedDevice = nullptr;
        for (auto device: devices) {
            if (device->deviceType != deviceType) {
                continue;
            }
            if (!device->CanRun(opType, datas, floatParams, intParams)) {
                continue;
            }
            usedDevice = device;
#ifdef USE_CUDA
            if (device->deviceType == "cuda" && device->deviceIds.size() > 0) {
                FastllmCudaSetDevice(device->deviceIds[0]);
            }
            if (device->deviceType == "multicuda" && device->deviceIds.size() > 0) {
                FastllmMultiCudaSetDevice(device->deviceIds);
                if (device->deviceIdsRatio.size() > 0) {
                    FastllmMultiCudaSetDeviceRatio(device->deviceIdsRatio);
                }
            }
#endif
            break;
        }
        if (!usedDevice) {
            ErrorInFastLLM("Can't run " + opType + " on device " + deviceType + ".");
        }
        auto afterDispatch = std::chrono::system_clock::now();

        // ── IO ──
        bool intParamsSize = intParams.size();
        for (auto &it: datas) {
            if (intParamsSize > 0 && intParams.find(it.first + "___batch") != intParams.end()) {
                int batch = intParams.find(it.first + "___batch")->second;
                if ((it.first == "weights" || it.first == "biass") && ((Data**)it.second)[2]) {
                    if ((usedDevice->deviceType == "cpu" || usedDevice->deviceType == "numa" || usedDevice->deviceType == "tfacc" || usedDevice->deviceType == "disk") &&
                        ((Data**)it.second)[2]->dataDevice == DataDevice::CPU) {
                        continue;
                    }
                    if ((usedDevice->deviceType == "cuda" || usedDevice->deviceType == "multicuda") && ((Data**)it.second)[2]->dataDevice == DataDevice::CUDA) {
                        continue;
                    }
                }
                if ((it.first == "biass") && !((Data**)it.second)[2]) {
                    continue;
                }
                for (int i = 0; i < batch; i++) {
                    if (((Data**)it.second)[i]) {
                        ((Data**)it.second)[i]->ToDevice((void *) usedDevice);
                    }
                }
            } else {
                if (it.second) {
                    bool copyData = true;
                    if (it.first == "output") {
                        copyData = false;
                    } else if (opType == "SelectExpert" && (it.first == "index" || it.first == "score")) {
                        copyData = false;
                    }
                    it.second->ToDevice((void *) usedDevice, copyData);
                }
            }
        }
        auto afterIO = std::chrono::system_clock::now();

        // ── prep ──
        usedDevice->Reshape(opType, datas, floatParams, intParams);
        auto afterPrep = std::chrono::system_clock::now();

        // ── kernel ──
        usedDevice->Run(opType, datas, floatParams, intParams);
        auto afterKernel = std::chrono::system_clock::now();

        // ── 详细 profiler 记录 ──
        if (detailedProfilerEnabled) {
            ForceDeviceSync();
            double kernelElapsed   = GetSpan(afterPrep, afterKernel);
            double ioElapsed       = GetSpan(afterDispatch, afterIO);
            double prepElapsed     = GetSpan(afterIO, afterPrep);
            double dispatchElapsed = GetSpan(st, afterDispatch);

            int layer = currentLayer;
            auto layerIt = intParams.find("layer");
            if (layerIt != intParams.end()) layer = layerIt->second;
            int chunk = currentChunk;

            std::string lk = LayerKey(layer, opType);
            std::string ck = ChunkKey(chunk, opType);
            std::string dk = DevKey(usedDevice, opType);
            std::string lck = (chunk >= 0 && layer >= 0) ? ChunkKey(chunk, "L" + std::to_string(layer) + "." + opType) : "";

            AddDetailedTime(kernelProfiler, opType, kernelElapsed);
            AddDetailedTime(ioProfiler, opType, ioElapsed);
            AddDetailedTime(prepProfiler, opType, prepElapsed);
            AddDetailedTime(dispatchProfiler, opType, dispatchElapsed);

            if (!lk.empty()) {
                AddDetailedTime(layerKernelProfiler, lk, kernelElapsed);
                AddDetailedTime(layerIoProfiler, lk, ioElapsed);
                AddDetailedTime(layerPrepProfiler, lk, prepElapsed);
                layerCallCount[lk]++;
            }
            if (!dk.empty()) {
                AddDetailedTime(devKernelProfiler, dk, kernelElapsed);
            }
            if (!lk.empty() && !dk.empty()) {
                AddDetailedTime(devLayerKernelProfiler, DevKey(usedDevice, "L" + std::to_string(layer) + "." + opType), kernelElapsed);
            }
            if (!ck.empty()) {
                AddDetailedTime(chunkOpProfiler, ck, kernelElapsed);
            }
            if (!lck.empty()) {
                AddDetailedTime(chunkLayerProfiler, lck, kernelElapsed);
            }
        }

        float spend = GetSpan(st, std::chrono::system_clock::now());
        profiler[opType] += spend;
    }

    void Executor::ClearProfiler() {
        profiler.clear();
        kernelProfiler.clear();
        ioProfiler.clear();
        prepProfiler.clear();
        dispatchProfiler.clear();
        layerKernelProfiler.clear();
        layerIoProfiler.clear();
        layerPrepProfiler.clear();
        layerCallCount.clear();
        devKernelProfiler.clear();
        devLayerKernelProfiler.clear();
        chunkOpProfiler.clear();
        chunkLayerProfiler.clear();
    }

    void Executor::AddProfiler(const std::string &opType, float spend) {
        profiler[opType] += spend;
    }

    float Executor::GetProfilerTotal() const {
        float sum = 0.0f;
        for (auto &it : profiler) {
            sum += it.second;
        }
        return sum;
    }

    void Executor::PrintProfiler() {
        float sum = 0.0;
        for (auto &it : profiler) {
            printf("%s spend %f\n", it.first.c_str(), it.second);
            sum += it.second;
        }
        printf("total spend %f\n", sum);
        if (detailedProfilerEnabled || !kernelProfiler.empty()) {
            printf("===== Detailed Profiler (GPU-synced) =====\n");
            double dsum = 0.0;
            for (auto &it : kernelProfiler) {
                printf("  %s: %.4f s\n", it.first.c_str(), it.second);
                dsum += it.second;
            }
            printf("  Detailed total: %.4f s\n", dsum);
        }
#ifdef __ANDROID__
        __android_log_print(ANDROID_LOG_INFO, "FastllmProfiler", "===== Profiler Results =====");
        for (auto &it : profiler) {
            __android_log_print(ANDROID_LOG_INFO, "FastllmProfiler",
                "%s spend %.4f s (%.1f%%)", it.first.c_str(), it.second, sum > 0 ? it.second * 100.0f / sum : 0);
        }
        __android_log_print(ANDROID_LOG_INFO, "FastllmProfiler", "total spend %.4f s", sum);
#endif
    }

    void Executor::EnableDetailedProfiler(bool enable) {
        detailedProfilerEnabled = enable;
        if (enable) {
            detailedProfilerStart = std::chrono::system_clock::now();
            ClearProfiler();
            currentLayer = -1;
            currentChunk = -1;
        }
    }

    bool Executor::IsDetailedProfilerEnabled() const {
        return detailedProfilerEnabled;
    }

    void Executor::SetCurrentLayer(int layer) {
        currentLayer = layer;
    }

    void Executor::SetCurrentChunk(int chunk) {
        currentChunk = chunk;
    }

    static void AppendMap(std::map<std::string, double> &dst, const std::string &prefix, const std::map<std::string, double> &src) {
        for (const auto &kv : src) {
            dst[prefix + kv.first] = kv.second;
        }
    }

    std::map<std::string, double> Executor::GetDetailedProfilerResults() const {
        std::map<std::string, double> result;
        // kernel breakdown
        AppendMap(result, "op.", kernelProfiler);
        AppendMap(result, "io.", ioProfiler);
        AppendMap(result, "prep.", prepProfiler);
        AppendMap(result, "dispatch.", dispatchProfiler);
        // per-layer
        AppendMap(result, "layer.", layerKernelProfiler);
        AppendMap(result, "layer_io.", layerIoProfiler);
        AppendMap(result, "layer_prep.", layerPrepProfiler);
        for (const auto &kv : layerCallCount) {
            result["layer_cnt." + kv.first] = (double)kv.second;
        }
        // per-device
        AppendMap(result, "dev.", devKernelProfiler);
        AppendMap(result, "dev_layer.", devLayerKernelProfiler);
        // per-chunk
        AppendMap(result, "chunk.", chunkOpProfiler);
        AppendMap(result, "chunk_ln.", chunkLayerProfiler);
        return result;
    }
}
