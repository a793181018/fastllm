//
// Created by huangyuyang on 6/13/23.
//

#ifndef FASTLLM_EXECUTOR_H
#define FASTLLM_EXECUTOR_H

#include "device.h"

namespace fastllm {
    class Executor {
    private:
        std::vector <BaseDevice*> devices;
        std::map <std::string, float> profiler;

        // 详细profiler: GPU同步 + 分层 + 分算子类型 + 多维度
        bool detailedProfilerEnabled = false;
        std::chrono::system_clock::time_point detailedProfilerStart;

        // 上下文
        int currentLayer = -1;
        int currentChunk = -1;

        // 按 op 类型聚合 (kernel)
        std::map <std::string, double> kernelProfiler;     // opType -> kernel time
        // 按 op 类型聚合 (io / prep / dispatch)
        std::map <std::string, double> ioProfiler;          // opType -> ToDevice time
        std::map <std::string, double> prepProfiler;        // opType -> Reshape time
        std::map <std::string, double> dispatchProfiler;    // opType -> dispatch overhead

        // 逐层: "L{layer}.{opType}" -> time
        std::map <std::string, double> layerKernelProfiler;
        std::map <std::string, double> layerIoProfiler;
        std::map <std::string, double> layerPrepProfiler;
        std::map <std::string, int>    layerCallCount;

        // 逐卡: "{devType}:{id}.{opType}" -> time
        std::map <std::string, double> devKernelProfiler;
        std::map <std::string, double> devLayerKernelProfiler; // "{devType}:{id}.L{layer}.{opType}"

        // 逐 chunk: "C{chunk}.{opType}" -> time
        std::map <std::string, double> chunkOpProfiler;
        std::map <std::string, double> chunkLayerProfiler;     // "C{chunk}.L{layer}.{opType}"

    public:
        Executor (); // 创建默认的Executor

        ~Executor(); // 析构

        void ClearDevices(); // 清空 devices

        void AddDevice(BaseDevice *device); // 增加一个device

        void SetFirstDevice(const std::string &device); // 设定优先的device

        std::string GetFirstDeviceType(); // 获取优先device的type

        std::vector <int> GetDeviceIds(const std::string &device); // 获取指定device的deviceIds

        bool HasDevice(const std::string &deviceType); // 判断devices中是否包含指定类型的device

        bool CanRunOnFirstDevice(const std::string &opType, const fastllm::DataDict &datas, const fastllm::FloatDict &floatParams,
                       const fastllm::IntDict &intParams);

        // 运行一个op
        void Run(const std::string &opType, const fastllm::DataDict &datas, const fastllm::FloatDict &floatParams,
                 const fastllm::IntDict &intParams);

        // 强制在指定 deviceType 的设备上运行一个 op (例如 "cpu")。
        // 如果存在多个匹配的设备，按 devices 列表中的注册顺序选择第一个能跑该 op 的设备。
        void RunOnDevice(const std::string &deviceType,
                         const std::string &opType,
                         const fastllm::DataDict &datas,
                         const fastllm::FloatDict &floatParams,
                         const fastllm::IntDict &intParams);

        void ClearProfiler();

        void AddProfiler(const std::string &opType, float spend);

        float GetProfilerTotal() const;

        void PrintProfiler();

        // 详细profiler: 启用后每次Run都会ForceDeviceSync获得精确GPU计时
        void EnableDetailedProfiler(bool enable);
        bool IsDetailedProfilerEnabled() const;
        std::map<std::string, double> GetDetailedProfilerResults() const;

        // 上下文设置 (用于逐层/逐chunk追踪)
        void SetCurrentLayer(int layer);
        void SetCurrentChunk(int chunk);

        std::string firstDevice;
    };
}

#endif //FASTLLM_EXECUTOR_H
