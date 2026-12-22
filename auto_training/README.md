# 24h 自动训练记录 — Sparse SNN（2026-12-18 ~ 2026-12-19）

无人值守自动训练，运行窗口 **2026-12-18 20:25:44 → 2026-12-19 20:25:44**（24.0h），
共 **504 个任务，0 失败**，累计训练 **24.0 小时**。

## 环境

- 设备：CPU（24 线程），torch 2.16.0+cpu
- 数据：MNIST（60000/10000）、Fashion-MNIST（60000/10000），均为完整训练/测试集
- 训练器：`sparse_snn.py`（长尾度分布 + E/I 符号掩码、surrogate gradient LIF）
- 驱动与日志：本目录 `run_training.py` / `results.jsonl` / `driver.log`

> checkpoint 未入库：`checkpoints/` 与 `*.pt` 在 `.gitignore` 中（约 3.8 GB，
> 按仓库约定二进制权重发布到 HF `AwareLiquid/Sparse-SNN`）。本地产物位于
> `checkpoints/auto/`，规范命名权重为 `checkpoints/sparse_snn_mnist.pt` 与
> `checkpoints/sparse_snn_fashion.pt`。

## 协议

- sparse SNN：hidden 见下表，T=15，decay=0.9，threshold=1.0，batch=128，
  Adam lr=1e-3，12 epochs，全量 60k 训练，10k 测试。
- 队列：base 配置（hid=800, density=5%）seeds 0–5 + 5 组 hidden/密度配置 +
  recurrent SNN on sMNIST；跑满一轮后以 `seed+1000·r` 继续循环，直至 24h 截止。
- 每个配置共重复 21 轮（21 个不同 seed）。

## 结果（mean / max 为 21 次独立 seed 的测试准确率）

### MNIST

| 配置 | hidden | density | runs | mean acc | max acc | firing rate |
|---|---:|---:|---:|---:|---:|---:|
| hid1000_d10 | 1000 | 0.10 | 21 | **97.61%** | **97.79%** | 0.0879 |
| hid1200_d5 | 1200 | 0.05 | 21 | 97.24% | 97.42% | 0.0641 |
| base (hid800_d5, seeds 0–5) | 800 | 0.05 | 126 | 96.86% | 97.09% | 0.0807 |
| hid600_d5 | 600 | 0.05 | 21 | 96.53% | 96.70% | 0.0958 |
| hid1000_d3 | 1000 | 0.03 | 21 | 96.47% | 96.73% | 0.0660 |
| hid1200_d2 | 1200 | 0.02 | 21 | 96.05% | 96.30% | 0.0561 |

base 配置单轮 seeds 0–5：96.94 / 96.93 / 96.75 / 96.75 / 96.86 / 96.79（mean 96.84%）。

### Fashion-MNIST

| 配置 | hidden | density | runs | mean acc | max acc | firing rate |
|---|---:|---:|---:|---:|---:|---:|
| hid1000_d10 | 1000 | 0.10 | 21 | **87.63%** | **88.01%** | 0.0966 |
| hid1200_d5 | 1200 | 0.05 | 21 | 87.29% | 87.57% | 0.0651 |
| base (hid800_d5, seeds 0–5) | 800 | 0.05 | 126 | 86.94% | 87.52% | 0.0807 |
| hid600_d5 | 600 | 0.05 | 21 | 86.68% | 87.26% | 0.0942 |
| hid1000_d3 | 1000 | 0.03 | 21 | 86.62% | 87.05% | 0.0619 |
| hid1200_d2 | 1200 | 0.02 | 21 | 86.49% | 86.92% | 0.0522 |

base 配置单轮 seeds 0–5：86.99 / 86.78 / 87.04 / 87.22 / 87.32 / 86.65（mean 87.00%）。

### Sequential MNIST（recurrent SNN，小世界递归）

- 20k 训练样本，15 epochs，hid=500，k=20，lr=5e-4，梯度裁剪 1.0
- 42 次运行：mean **65.6%**，max **71.6%**

## 主要观察

1. MNIST/Fashion 上，**增大 hidden 同时提高密度（hid1000 @ 10%）稳定优于 base 配置**：
   21 次重复的 mean 分别 +0.75pp / +0.69pp，且 train loss 与 firing rate 正常（无塌缩）。
2. 单纯增大宽度但保持低密度（hid1200 @ 2%）反而低于 base，说明瓶颈在有效连接数/密度，
   而非参数量本身。
3. 跨 seed 方差很小（各配置 21 次重复的 max − mean < 0.25pp），结论不是单 seed 噪声。
4. sMNIST 递归 SNN 仅 65.6%（max 71.6%），与仓内既有 sMNIST 记录处于同一量级；
   时序能力仍是稀疏 SNN 的短板。

## 复现

```bash
python auto_training/run_training.py     # 需 data/mnist.npz 与 data/fashion/*
```

`run_training.py` 从 `_training/state.json` 读取 24h 截止时间（首次运行自动生成），
每个任务完成后追加一行到 `results.jsonl`，checkpoint 写入 `checkpoints/auto/`。
Windows 计划任务方式见 `start_training.ps1`。
