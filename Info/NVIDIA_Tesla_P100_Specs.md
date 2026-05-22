# NVIDIA Tesla P100 完整性能参数

## 架构信息

| 参数 | 规格 |
|---|---|
| **架构** | Pascal (GP100) |
| **制程** | TSMC 16nm FinFET (16FF+) |
| **晶体管数** | 153 亿 |
| **芯片面积** | 610 mm² |
| **发布日** | 2016/04/05 (SXM), 2016/06/20 (PCIe) |
| **CUDA 计算能力** | 6.0 |

## GPU 核心

| 参数 | 规格 |
|---|---|
| **SM 数量** | 56 |
| **CUDA Core (FP32)** | 3,584 |
| **FP64 Core** | 1,792 |
| **L1 缓存** | 24 KB/SM，总计 1,344 KB |
| **L2 缓存** | 4 MB (4,096 KB) |

## 时钟频率

| 版本 | 基础频率 | 最大 Boost |
|---|---|---|
| **SXM (Mezzanine)** | 1,328 MHz | 1,480 MHz |
| **PCIe (16GB)** | 1,126 MHz | 1,303 MHz |

## 显存

| 参数 | SXM | PCIe 16GB | PCIe 12GB |
|---|---|---|---|
| **类型** | HBM2 | HBM2 | HBM2 |
| **容量** | 16 GB | 16 GB | 12 GB |
| **位宽** | 4,096-bit | 4,096-bit | 3,072-bit |
| **带宽** | 732 GB/s | ~720 GB/s | 549 GB/s |

## 理论算力

| 精度 | SXM | PCIe |
|---|---|---|
| **FP16** | ~19.0–21.2 TFLOPS | ~16.1–18.7 TFLOPS |
| **FP32** | 9.5–10.6 TFLOPS | 8.1–9.3 TFLOPS |
| **FP64** | 4.8–5.3 TFLOPS | 4.0–4.7 TFLOPS |
| **INT8** | 不支持硬件加速 (无 Tensor Core) | 不支持 |

> **说明**: Pascal 架构没有 Tensor Core，FP16 通过 packed math 实现 2x FP32 吞吐量；FP64 为 FP32 的 1/2。

## 功耗与接口

| 参数 | SXM | PCIe |
|---|---|---|
| **TDP** | 300 W | 250 W |
| **接口** | SXM/SXM2 (支持 NVLink) | PCIe 3.0 x16 |
| **NVLink** | NVLink 1.0, 160 GB/s 双向 | 不支持 |

## 关键特点与限制

- **无 Tensor Core**: INT8/INT4 无硬件加速；FP16 仅通过 packed FP16 math 实现加速，无混合精度矩阵运算优化。
- **高 FP64 比例**: GP100 的 FP64:FP32 = 1:2，为科学计算优化，但对大模型推理基本无帮助。
- **HBM2 高带宽**: SXM 版 732 GB/s，在同代产品中领先，有利于推理 Memory-bound 场景。
- **无 DP4A 支持**: GP100 (P100) **不支持** DP4A (8-bit integer dot product) 指令。DP4A 仅在 GP102 (Tesla P40)、GP104 (Tesla P4)、GP106 等 Pascal 子架构上受支持。P100 仅支持 packed FP16 math (2x FP32)，无法利用 INT8 DP4A 加速量化推理（来源：NVIDIA Developer Blog - Mixed Precision Programming with CUDA 8）。
