# attn_rope 性能优化方案

## 问题定位

根据 `Info/Test/Prefill-profill-8192token-B.txt` 的 profiling 数据：

| 指标 | 数值 |
|---|---|
| Prefill 总耗时 | 45.25s |
| `attn_rope` phase 耗时 | 9.56s（21.1%） |
| `rope_q` sub-phase | 9.54s（占 attn_rope 的 99.9%） |
| `LlamaRotatePosition2DPart` kernel 时间 | 0.009s |
| `LlamaRotatePosition2DPart` **IO/ToDevice** | **7.93s** |

### 根因

`sinData`/`cosData`（RoPE 频率表）在模型加载时创建为 **CPU 端 Data 对象**，且从未被缓存到 GPU：

```cpp
// src/models/qwen3_next.cpp:179-183
sinData.ToDevice(DataDevice::CPU);   // 固定在 CPU
cosData.ToDevice(DataDevice::CPU);
sinData.CopyFrom(...);               // 数据存放在 CPU 内存
cosData.CopyFrom(...);
```

每次调用 `LlamaRotatePosition2DPart` 时，executor 会触发 `ToDevice(CUDA)` → `cudaMemcpyHostToDevice` 将整张 sin/cos 表从 CPU 拷贝到 GPU。对于 48 层模型，每层调用 2 次（q 和 k），共计 **96 次完整拷贝**，累积 IO 时间达 7.93s。

### 已有的缓存基础设施

`basellm::UpdateRotaryPtr` 已经实现（`src/models/basellm.cpp:2236-2246`），但仅被 `DeepseekV2Model` 使用：

```cpp
void basellm::UpdateRotaryPtr(Data **sinDataPtr, Data **cosDataPtr, const std::string &device) {
    if (this->deviceSinDatas.find(device) == this->deviceSinDatas.end()) {
        // 首次调用：在 GPU 上分配并拷贝一次，后续调用直接复用
        this->deviceSinDatas[device] = new Data();
        this->deviceCosDatas[device] = new Data();
        Mul(sinData, 1.0f, *this->deviceSinDatas[device]);  // 触发 1 次 CPU→GPU 拷贝
        Mul(cosData, 1.0f, *this->deviceCosDatas[device]);
    }
    *sinDataPtr = this->deviceSinDatas[device];  // 指向 GPU 缓存
    *cosDataPtr = this->deviceCosDatas[device];
}
```

---

## 优化方案

### 目标

将 RoPE 的 IO 时间从 **7.93s 降至 ~0s**（首次调用仅 1 次 memcpy，< 10ms），预期 `attn_rope` phase 从 **9.56s 降至 ~1.6s**，Prefill 总耗时从 **45.25s 降至 ~37s**（优化 ~18%）。

### 修改范围

涉及 2 个模型文件，共 3 个 `ForwardBatch` 函数的 layer 循环。

---

## 实现步骤

### Step 1: Qwen3NextModel — 第一个 ForwardBatch（单条推理）

**文件**: `src/models/qwen3_next.cpp`，第一个 `ForwardBatch`（约 line 288–957）

**1a. 在 layer 循环内添加 UpdateRotaryPtr 调用**

在第 332 行 `for (int i = 0; i < block_cnt; i++)` 循环体内，在 `ApplyDeviceMap` 之后、RoPE 调用之前加入：

```cpp
for (int i = 0; i < block_cnt; i++) {
    SetCurrentLayer(i);
    ApplyDeviceMap(this->deviceMap, i + 1, block_cnt);
    UpdateRotaryPtr(&sinDataPtr, &cosDataPtr, excutor.firstDevice);  // <-- 新增：缓存 GPU sin/cos

    // ... 后续代码不变 ...
```

> **原理**：`UpdateRotaryPtr` 内部用 `device` 字符串做 key。首次调用时执行 `Mul` 触发 CPU→GPU 拷贝（仅 1 次，~5ms），后续调用命中 map 直接返回 GPU 指针。之后第 397/400 行的 `LlamaRotatePosition2DPart` 传入的 sinDataPtr/cosDataPtr 已指向 GPU 数据，executor 不再触发 ToDevice 拷贝。

**1b. 删除旧的清理代码**

删除第 951–954 行（`sinDataPtr` 不再指向动态分配的内存，而是模型管理的缓存）：

```cpp
// 删除以下 4 行：
//         if (sinDataPtr != &sinData)
//             delete sinDataPtr;
//         if (cosDataPtr != &cosData)
//             delete cosDataPtr;
```

### Step 2: Qwen3NextModel — 第二个 ForwardBatch（批量推理）

**文件**: `src/models/qwen3_next.cpp`，第二个 `ForwardBatch`（约 line 959–1540）

**2a. 在 layer 循环内添加 UpdateRotaryPtr 调用**

找到该函数中的 layer 循环（`for (int i = 0; i < block_cnt; i++)`），在 `ApplyDeviceMap` 之后添加：

```cpp
UpdateRotaryPtr(&sinDataPtr, &cosDataPtr, excutor.firstDevice);
```

### Step 3: LlamaModel — 两个 ForwardBatch

**文件**: `src/models/llama.cpp`

LlamaModel 有动态 NTK 场景需要在 layer 0 重新计算 sin/cos，处理稍复杂。

**3a. 第一个 ForwardBatch（单条推理，约 line 165–420）**

在 layer 循环内 `ApplyDeviceMap` 之后添加 `UpdateRotaryPtr`。对于动态 NTK 场景（line 261–267），新创建的 sin/cos Data 需要替换缓存：

```cpp
for (int i = 0; i < block_cnt; i++) {
    ApplyDeviceMap(this->deviceMap, i + 1, block_cnt);

    if (i == 0 && targetSeqLength >= max_positions && RoPEType::DYMAMIC_NTK == rope_type) {
        // 动态 NTK：需要重新计算频率表
        float scale = pow(...);
        float newbase = rope_base * scale;
        std::pair<...> pair = this->UpdateRotaryPosEmb(newbase, rope_factor, targetSeqLength);
        sinDataPtr = new Data(DataType::FLOAT32, {...}, pair.first);
        cosDataPtr = new Data(DataType::FLOAT32, {...}, pair.second);
        // 新增：将动态 NTK 表也上传到 GPU（使用特殊 device key）
        std::string ntkDevice = excutor.firstDevice + "_ntk";
        if (this->deviceSinDatas.find(ntkDevice) == this->deviceSinDatas.end()) {
            this->deviceSinDatas[ntkDevice] = new Data();
            this->deviceCosDatas[ntkDevice] = new Data();
            Mul(*sinDataPtr, 1.0f, *this->deviceSinDatas[ntkDevice]);
            Mul(*cosDataPtr, 1.0f, *this->deviceCosDatas[ntkDevice]);
        }
        sinDataPtr = this->deviceSinDatas[ntkDevice];
        cosDataPtr = this->deviceCosDatas[ntkDevice];
    } else {
        UpdateRotaryPtr(&sinDataPtr, &cosDataPtr, excutor.firstDevice);
    }
    // ... 后续代码不变 ...
```

> **注意**：对于不使用动态 NTK 的场景（如 Qwen3-Coder），走 `else` 分支直接使用标准缓存，行为与 Step 1 一致。

**3b. 删除清理代码**

删除 `if (sinDataPtr != &sinData) delete sinDataPtr;` 等行（原本 ~line 415–418）。

**3c. 第二个 ForwardBatch（批量推理，约 line 435–890）**

同样在 layer 循环中添加 `UpdateRotaryPtr`，处理动态 NTK 场景。

---

## 验证方法

### 编译

```bash
cd /home/heipi/DiskNvme/GitProject/fastllm
mkdir -p build && cd build
cmake .. -DUSE_CUDA=ON
make -j$(nproc)
```

### 功能验证

使用相同的 8192-token 输入运行 prefill profiling，确认：
1. `rope_q` sub-phase 时间从 9.54s 显著下降（预期 < 1s）
2. `LlamaRotatePosition2DPart` 的 IO/ToDevice 从 7.93s 降至接近 0
3. 模型输出与优化前一致（token 级别对比）

### 性能对比

| 指标 | 优化前 | 优化后（预期） |
|---|---|---|
| attn_rope phase | 9.56s | ~1.6s |
| rope_q sub-phase | 9.54s | ~1.6s |
| LlamaRotatePosition2DPart IO | 7.93s | ~0.005s |
| Prefill 总耗时 | 45.25s | ~37s |
| Prefill 速度 | 229.9 tok/s | ~280 tok/s |

---

## 风险与注意事项

1. **多 GPU 场景**：`UpdateRotaryPtr` 以 device 字符串为 key，每个 GPU 独立缓存，`ApplyDeviceMap` 切换设备后自动适配。
2. **动态 NTK**：仅在 LlamaModel 的特定条件下触发（序列长度超过 `max_positions`），不影响 Qwen3Next。
3. **内存开销**：GPU 端 sin/cos 表大小 = `max_positions × rotary_dim × 4 bytes × 2 (sin+cos)`。对于 `max_positions=131072, rotary_dim=128`，约 128MB/GPU，可接受。
4. **权重更新场景**：如果 `sinData`/`cosData`（CPU 端）被更新（如重新加载模型），需同步清除 `deviceSinDatas`/`deviceCosDatas` 缓存。当前代码路径无此场景。
