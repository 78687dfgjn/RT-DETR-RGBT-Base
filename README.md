# Fast-Converging RGB-T RT-DETR Base (`v2_fast`, `score >= 0.05`)

本目录是从 `SET` 项目导出的 **快速收敛版 RT-DETR `base` 基线（`v2_fast`）** 独立工程（仅保留双流骨干平均 + `P2→P3` 融合基线，已移除额外融合组合分支），并在验证阶段默认启用了 **`score >= 0.05`** 置信度过滤（`num_top_queries=100`）。

## 核心配置（已设为默认）

- **结构**：双流 `RGBTResNet18`（`PResNet-18d` RGB/Thermal 对齐特征平均 + `p2_to_p3` 注入 `P3`，`out_strides=[8, 16, 32]`）+ `HybridEncoder` + `RTDETRTransformer`。
- **快速收敛超参 (`--fast-v2 --amp`)**：
  - `max_epochs = 40`、`patience = 10`、`batch_size = 4`
  - `AdamW`：`backbone lr = 1e-5`、`encoder/decoder lr = 1.5e-4`、`p2_to_p3 lr = 2e-4`、`weight_decay = 1e-4`
  - `CosineAnnealingLR(T_max=40, eta_min=1e-6)` + 前 `500` step 线性 warmup（`1/3 → 1`）
  - `ModelEMA(decay=0.999, warmups=500)`
  - `multi_scale = [576, 608, 640, 672, 704]`
  - `RandomZoomOut(side_range=(1.0, 1.5), p=0.3)`、`RandomIoUCrop(p=0.5)`
  - `AMP`（`init_scale=1024.0`，`enable_cudnn_sdp(False)`）
- **评估过滤**：
  - `RTDETRPostProcessor.num_top_queries = 100`
  - **`--score-thr 0.05`**（只保留 `score >= 0.05` 的预测框送入 Tiny COCOeval / COCOeval；`vtuav` 额外记录 `AP_s / AP_m / AP_l`）

## 目录结构

- `scripts/train_rtdetr_rgbt.py`：训练 / 断点续训 / `--eval-only` 主入口
- `scripts/rtdetr_rgbt_backbone.py`：双流 `RGBTResNet18`（平均融合 + `p2_to_p3`）
- `scripts/rtdetr_rgbt_data.py`：成对 RGB-T 数据读取与 `v2_fast` 增强
- `scripts/early_stop.py`：早停记录器
- `scripts/run_rtdetr_fast.sh`：一键启动脚本
- `vendor/cocoeval.py`：`Tiny COCOeval` 评估器
- `vendor/RT-DETR/rtdetr_pytorch/`：固定版本的官方 RT-DETR PyTorch 代码

## 集群环境与两账号最终数据集路径

### 1. Conda / Python 环境（两账号共用）

- **Conda 环境名**：`torch`（路径：`/nfs/home/gaoxupeng/miniconda3/envs/torch`，Python `3.11.13`，PyTorch `2.5.0+cu118`，已含 `torchvision`、`pyyaml`、`scipy`、`pycocotools`）
- **原调度使用的 venv 封装**：`/nfs/home/gaoxupeng/code/SET/venvs/rtdetr`（基于 `--system-site-packages` 指向上述 `torch` 环境）

```bash
# 方式 A：直接激活 conda torch 环境
source /nfs/home/gaoxupeng/miniconda3/etc/profile.d/conda.sh
conda activate /nfs/home/gaoxupeng/miniconda3/envs/torch

# 方式 B：或激活原任务使用的 venv
source /nfs/home/gaoxupeng/code/SET/venvs/rtdetr/bin/activate
```

### 2. 跑 RT-DETR 使用的最终数据集路径

两个账号共用同一套最终版数据（`djaydj` 下 `/nfs/home/djaydj/code/SET/data` 为软链接，指向 `gaoxupeng` 目录；`train.json` / `val.json` 内的图像路径也均指向 `/nfs/home/gaoxupeng/code/SET/data/...` 绝对路径）：

| 账号 | 数据集根路径 (`--data-root`) | `rgbtdroneperson` 最终版路径 | `vtuav` 最终版路径 |
| :--- | :--- | :--- | :--- |
| **`gaoxupeng`** | `/nfs/home/gaoxupeng/code/SET/data` | `/nfs/home/gaoxupeng/code/SET/data/rgbtdroneperson` | `/nfs/home/gaoxupeng/code/SET/data/vtuav` |
| **`djaydj`** | `/nfs/home/djaydj/code/SET/data` *(软链 → `gaoxupeng`)* | `/nfs/home/djaydj/code/SET/data/rgbtdroneperson` | `/nfs/home/djaydj/code/SET/data/vtuav` |

## 使用示例

在集群服务器上上传本工程并激活上述环境后，直接通过 `--data-root` 指定数据路径（或执行 `ln -s /nfs/home/gaoxupeng/code/SET/data data`）：

```bash
# 1. 训练 rgbtdroneperson（默认 --fast-v2 --amp --max-epochs 40 --patience 10 --score-thr 0.05）
python -u scripts/train_rtdetr_rgbt.py rgbtdroneperson \
    --data-root /nfs/home/gaoxupeng/code/SET/data \
    --work-dir runs/rtdetr_fast_rgbtdroneperson_base

# 2. 训练 vtuav（djaydj 账号同理可直接用 /nfs/home/djaydj/code/SET/data）
python -u scripts/train_rtdetr_rgbt.py vtuav \
    --data-root /nfs/home/djaydj/code/SET/data \
    --work-dir runs/rtdetr_fast_vtuav_base

# 3. 对已有权重仅做 score >= 0.05 只读复评
python -u scripts/train_rtdetr_rgbt.py rgbtdroneperson \
    --data-root /nfs/home/gaoxupeng/code/SET/data \
    --work-dir runs/eval_check \
    --eval-only --checkpoint /path/to/best_AP50.pth \
    --score-thr 0.05
```
