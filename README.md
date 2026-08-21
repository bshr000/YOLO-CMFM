<div align="center">

# YOLO-CMFM

### 基于边缘引导与门控交叉注意力的可见光–SAR 多模态目标检测

**Official implementation of “YOLO-CMFM: A Visible-SAR Multimodal Object Detection Method Based on Edge-Guided and Gated Cross-Attention Fusion”**

[![Paper](<https://img.shields.io/badge/Remote%20Sensing-18(1)%3A136-2563eb?style=flat-square>)](https://doi.org/10.3390/rs18010136)
[![CI](https://img.shields.io/github/actions/workflow/status/bshr000/YOLO-CMFM/ci.yml?branch=main&label=CI&style=flat-square)](https://github.com/bshr000/YOLO-CMFM/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.9%20%7C%203.10-3776ab?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-AGPL--3.0-16a34a?style=flat-square)](LICENSE)

[论文](https://doi.org/10.3390/rs18010136) · [数据集](#数据准备) · [快速开始](#快速开始) · [实验结果](#实验结果) · [引用](#引用)

</div>

---

## 项目概览

YOLO-CMFM 是一个面向可见光–SAR 配准图像的双分支目标检测框架。核心跨模态融合模块 **CMFM** 由三个互补组件组成：

- **LEGA**：利用局部边缘先验增强目标结构；
- **BCA**：在双模态特征之间建立双向交叉注意力；
- **CGG**：根据场景内容自适应分配可见光与 SAR 信息的融合权重。

该方法面向云遮挡、复杂背景、SAR 散斑噪声和小目标等遥感检测场景，在保持实时推理能力的同时提升了高 IoU 阈值下的定位性能。

> [!NOTE]
> 论文与核心代码已经公开；预训练权重正在整理，将通过 GitHub Releases 或公共存储服务发布。当前仓库可直接完成模型构建、数据配置、训练、验证和推理。

## 方法概览

### 整体架构

<p align="center">
  <img src="PaperImages/architecture.png" width="100%" alt="YOLO-CMFM overall architecture">
</p>

<p align="center"><em>YOLO-CMFM 双分支可见光–SAR 检测架构</em></p>

### CMFM 融合模块

<p align="center">
  <img src="PaperImages/CMFM.png" width="100%" alt="CMFM module architecture">
</p>

<p align="center"><em>由 LEGA、BCA 与 CGG 组成的跨模态融合模块</em></p>

## 核心特点

- **四通道多模态输入**：三通道可见光图像与单通道 SAR 图像组成配准输入；
- **多尺度跨模态融合**：在 P3、P4 和 P5 三个尺度注入 CMFM；
- **完整实验入口**：提供训练、验证、推理、FPS 与 Params/GFLOPs 脚本；
- **轻量可信 CI**：在 Ubuntu + Python 3.10 + CPU 环境中验证源码编译、模块导入、YAML 解析和模型构建；
- **可移植数据配置**：仓库不依赖个人机器的绝对路径。

## 仓库结构

```text
YOLO-CMFM/
├── .github/                       # CI、Dependabot 与 Issue 模板
├── data/
│   └── OGSOD.yaml                 # OGSOD 数据集配置
├── multimodels/
│   └── 11s-hybridfusion-CMFM_lega_cross_gate2.yaml
├── PaperImages/                   # 论文方法图
├── tests/
│   └── ci_smoke.py                # 无数据、无权重的 CPU 冒烟测试
├── ultralytics/                   # 修改后的 Ultralytics 源码
│   └── nn/Addmodules/             # CMFM 与多模态自定义模块
├── train_hybridfusion.py          # 训练入口
├── val.py                         # 验证入口
├── detect.py                      # 推理入口
├── get_FPS.py                     # 延迟与 FPS 测试
├── get_Params.py                  # Params、GFLOPs 与速度统计
├── vis_yolo_labels.py             # 标签可视化
├── requirements.txt
└── CITATION.cff
```

## 环境配置

### 1. 获取代码

```bash
git clone https://github.com/bshr000/YOLO-CMFM.git
cd YOLO-CMFM
```

### 2. 创建 Python 环境

推荐使用 Python 3.10；论文实验环境为 Python 3.9.18。

```bash
conda create -n yolo-cmfm python=3.10 -y
conda activate yolo-cmfm
python -m pip install --upgrade pip
```

### 3. 安装 PyTorch

CUDA 11.8 环境：

```bash
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu118
```

仅使用 CPU：

```bash
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cpu
```

### 4. 安装其余依赖

```bash
python -m pip install -r requirements.txt
```

PyTorch 单独安装是为了避免将 CUDA 版本绑定到某一台机器。当前 CI 使用 Python 3.10、PyTorch 2.4.1 和 CPU；论文指标对应的实验软件环境见[实验设置](#实验设置)。

### 5. 验证安装

```bash
python tests/ci_smoke.py
```

成功时会输出：

```text
YOLO-CMFM import successful
CMFM model construction successful
```

该测试不会下载数据集、模型权重或启动训练。

## 数据准备

### 数据集下载

论文正式实验使用 **OGSOD-1.0** 与 **OSPRC**。MVSDA 和 AirMOS 作为后续扩展数据集单独维护，避免与论文实验范围混淆。

| 数据集    | 用途           | 下载地址                                                                                                                                                                  | 状态              |
| --------- | -------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------- |
| OGSOD-1.0 | 论文主实验     | [百度网盘](https://pan.baidu.com/s/1C5NxUWPQ9FVraeI1rvOx8A?pwd=7l6j) · [Google Drive](https://drive.google.com/file/d/1CN_qOyMLY0aRqvvAhY6af76PobXwXNyf/view?usp=sharing) | 百度提取码 `7l6j` |
| OSPRC     | 论文鲁棒性实验 | [百度网盘](https://pan.baidu.com/s/1rLSx8NzewvQi9O9Bsw6Hzg?pwd=d7bs)                                                                                                      | 提取码 `d7bs`     |
| MVSDA     | 扩展机场检测   | [Science Data Bank](https://doi.org/10.57760/sciencedb.j00001.01276) · [论文DOI](https://doi.org/10.57760/sciencedb.j00001.01276)                                         | 以数据页面为准    |
| AirMOS    | 扩展机场检测   | [Science Data Bank](https://doi.org/10.57760/sciencedb.33830) · [论文 DOI](https://doi.org/10.1109/CAIT70489.2026.11553880)                                               | 以数据页面为准    |

下载和使用数据集前，请遵守对应许可协议与引用要求。更多信息可参考[数据集维护页面](https://chenglongli.cn/Datasets-and-benchmark-code/)。

### 可见光–SAR 数据组织

将 OGSOD 解压到仓库根目录的 `datasets/OGSOD/`：

```text
datasets/OGSOD/
├── images/
│   ├── visible/
│   │   ├── 000001.jpg
│   │   └── 000002.jpg
│   └── infrared/
│       ├── 000001.jpg
│       └── 000002.jpg
├── labels/
│   ├── visible/
│   │   ├── 000001.txt
│   │   └── 000002.txt
│   └── infrared/
│       ├── 000001.txt
│       └── 000002.txt
├── train.txt
└── val.txt
```

> [!IMPORTANT]
> 数据内容是 SAR，但目录名必须保留为 `infrared`。当前加载器通过把可见光路径中的 `visible` 替换为 `infrared` 来定位配对 SAR 图像。

配对规则：

1. 可见光与 SAR 文件名必须完全一致；
2. 两种模态必须完成空间配准，并建议保持相同宽高；
3. `train.txt` 和 `val.txt` 每行记录一张可见光图像；
4. 推荐使用以 `./` 开头、相对于列表文件的路径；
5. 训练标签由 `images/visible` 自动映射到 `labels/visible`；
6. 标签格式为 `class_id x_center y_center width height`，坐标归一化到 `[0, 1]`。

`train.txt` 示例：

```text
./images/visible/000001.jpg
./images/visible/000002.jpg
```

默认数据配置 [`data/OGSOD.yaml`](data/OGSOD.yaml)：

```yaml
path: OGSOD
train: train.txt
val: val.txt
nc: 3
names: [bridge, harbor, oil tank]
```

## 快速开始

以下命令默认从仓库根目录执行。

### 训练

```bash
python train_hybridfusion.py \
  --model multimodels/11s-hybridfusion-CMFM.yaml \
  --data data/OGSOD.yaml \
  --device 0 \
  --epochs 400
```

PowerShell 可使用单行命令：

```powershell
python train_hybridfusion.py --model multimodels/11s-hybridfusion-CMFM.yaml --data data/OGSOD.yaml --device 0 --epochs 400
```

默认训练目录：

```text
runs/train/yolo11s-hybridfusion-CMFM-400/
└── weights/
    ├── best.pt
    └── last.pt
```

### 验证

```bash
python val.py \
  --weights runs/train/yolo11s-hybridfusion-CMFM-400/weights/best.pt \
  --data data/OGSOD.yaml \
  --device 0
```

### 推理

```bash
python detect.py \
  --weights runs/train/yolo11s-hybridfusion-CMFM-400/weights/best.pt \
  --source datasets/OGSOD/val.txt \
  --device 0
```

结果默认保存在 `runs/detect/exp/`。

### FPS 测试

```bash
python get_FPS.py \
  --weights runs/train/yolo11s-hybridfusion-CMFM-400/weights/best.pt \
  --device 0 \
  --channels 4
```

### Params / GFLOPs 统计

```bash
python get_Params.py \
  --weights runs/train/yolo11s-hybridfusion-CMFM-400/weights/best.pt \
  --device 0 \
  --channels 4
```

## 模型权重

模型权重统一托管于[百度网盘](https://pan.baidu.com/s/1d4NBQA24B8ysoND2g32MOw?pwd=cmfm), 提取码: cmfm。

| 数据集 / 条件           | 建议权重文件                          |    用途    |
| ----------------------- | ------------------------------------- | :--------: |
| OGSOD-1.0 · YOLO-CMFM-n | `yolo-cmfm-ogsod-n.pt`                |   主实验   |
| OGSOD-1.0 · YOLO-CMFM-s | `yolo-cmfm-ogsod-s.pt`                |   主实验   |
| OGSOD-1.0 · YOLO-CMFM-m | `yolo-cmfm-ogsod-m.pt`                |   主实验   |
| OSPRC · 10 m + VH / VV  | `yolo-cmfm-osprc-10-{vh,vv}.pt`       | 鲁棒性实验 |
| OSPRC · 20 m + VH / VV  | `yolo-cmfm-osprc-20-{vh,vv}.pt`       | 鲁棒性实验 |
| OSPRC · Cloud + VH / VV | `yolo-cmfm-osprc-cloud-{vh,vv}.pt`    | 鲁棒性实验 |
| MVSDA                   | `yolo-cmfm-mvsda-s.pt`                |  扩展实验  |
| AirMOS                  | `yolo-cmfm-airmos-<combination>-s.pt` |  扩展实验  |

## 实验结果

### OGSOD-1.0 主结果

YOLO-CMFM 在 OGSOD-1.0 上取得最高 **96.2% mAP@50** 和 **75.1% mAP@50:95**。

| 模型            |   mAP@50 | mAP@50:95 | Params (M) | GFLOPs |  FPS |
| --------------- | -------: | --------: | ---------: | -----: | ---: |
| YOLO-CMFM-n     |     94.9 |      66.0 |        6.3 |   18.5 | 75.3 |
| YOLO-CMFM-s     |     96.0 |      70.8 |       23.2 |   64.2 | 60.5 |
| **YOLO-CMFM-m** | **96.2** |  **75.1** |       48.4 |  212.3 | 58.6 |

### OSPRC 复杂成像条件

括号内为多模态模型相对最佳单模态结果的绝对提升。

| 成像组合       | Bridge AP50 | Harbor AP50 | Oil Tank AP50 |           mAP@50 |        mAP@50:95 |
| -------------- | ----------: | ----------: | ------------: | ---------------: | ---------------: |
| 10 m + VH      |        91.7 |        99.3 |          60.3 |     83.8（+1.7） |     53.2（+3.0） |
| 10 m + VV      |        91.1 |        99.4 |          57.8 |     82.7（+0.8） |     53.0（+2.9） |
| 20 m + VH      |        91.3 |        99.2 |          55.3 |     82.0（+2.1） |     51.0（+3.2） |
| 20 m + VV      |        91.7 |        99.4 |          56.4 |     82.5（+2.6） |     51.3（+3.5） |
| Cloud + VH     |        88.9 |        99.4 |          53.0 |     81.4（+6.3） |     50.4（+4.5） |
| **Cloud + VV** |    **91.1** |    **99.4** |      **58.6** | **82.9（+6.3）** | **52.0（+4.6）** |

在云遮挡场景中，可见光单模态模型的 mAP@50 下降至 51.7%，YOLO-CMFM 借助 SAR 结构信息将 Cloud + VV 条件下的 mAP@50 提升至 82.9%。

### 跨 YOLO 框架泛化

| 模型          |           mAP@50 |        mAP@50:95 |
| ------------- | ---------------: | ---------------: |
| YOLOv5s-CMFM  |     96.0（+0.7） |     69.7（+4.8） |
| YOLOv6s-CMFM  |     94.4（+0.4） |     63.2（+1.6） |
| YOLOv8s-CMFM  |     95.8（+0.4） |     71.7（+4.9） |
| YOLOv9s-CMFM  |     95.7（+0.5） |     69.8（+2.6） |
| YOLOv10s-CMFM |     95.6（+1.9） | **71.8（+4.6）** |
| YOLOv11s-CMFM |     96.0（+0.4） |     70.8（+2.9） |
| YOLOv12s-CMFM | **96.2（+0.5）** |     71.7（+4.6） |

### 消融实验

| LEGA | BCA | CGG |           mAP@50 |        mAP@50:95 |
| :--: | :-: | :-: | ---------------: | ---------------: |
|      |     |     |             95.7 |             69.5 |
|      |  ✓  |     |             95.7 |             69.8 |
|      |     |  ✓  |             95.9 |             69.9 |
|  ✓   |  ✓  |     |             95.9 |             70.6 |
|  ✓   |     |  ✓  |             95.8 |             70.8 |
|  ✓   |  ✓  |  ✓  | **96.0（+0.3）** | **70.8（+1.3）** |

### 实验设置

| 项目         | 论文配置                      |
| ------------ | ----------------------------- |
| GPU          | NVIDIA GeForce RTX 4090 24 GB |
| CPU          | Intel Xeon Gold 6530          |
| Python       | 3.9.18                        |
| CUDA         | 11.8                          |
| PyTorch      | 2.1                           |
| 输入尺寸     | 640 × 640                     |
| Batch size   | 16                            |
| 训练轮数     | 400 epochs                    |
| 优化器       | SGD                           |
| 初始学习率   | 0.01                          |
| Momentum     | 0.937                         |
| Weight decay | 0.0005                        |

> FPS 会受到 GPU、CUDA、PyTorch、批大小、预热次数和计时方式影响。复现实验时请同时记录完整环境和命令。

## 常见问题

<details>
<summary><strong>为什么 SAR 目录叫 infrared？</strong></summary>

这是当前多模态加载器沿用的路径约定。加载器使用 `visible → infrared` 的字符串替换查找配对图像；改变目录名会导致配对失败。

</details>

<details>
<summary><strong>为什么不能直接运行验证或推理？</strong></summary>

仓库暂未包含 `.pt` 权重。请先完成训练，并将 `--weights` 指向生成的 `best.pt`；或等待预训练权重发布。

</details>

<details>
<summary><strong>CI 会运行完整训练吗？</strong></summary>

不会。CI 仅检查 Python 源码、关键导入、模型 YAML 和 CPU 模型构建，通常可在几分钟内完成。

</details>

## 引用

如果本项目对你的研究有帮助，请引用：

```bibtex
@article{zhao2026yolo,
  title     = {YOLO-CMFM: A Visible-SAR Multimodal Object Detection Method Based on Edge-Guided and Gated Cross-Attention Fusion},
  author    = {Zhao, Xuyang and Zhao, Lijun and Shi, Keli and Ren, Ruotian and Zhang, Zheng},
  journal   = {Remote Sensing},
  volume    = {18},
  number    = {1},
  pages     = {136},
  year      = {2026},
  doi       = {10.3390/rs18010136},
  publisher = {MDPI}
}
```

仓库同时提供机器可读的 [`CITATION.cff`](CITATION.cff)。

## 致谢与许可证

本项目基于 [Ultralytics](https://github.com/ultralytics/ultralytics) 代码进行多模态扩展，并参考了 YOLO-RGBT 相关开源工作与“魔鬼面具”的部分工程实现思路。感谢相关作者和开源社区。

代码按 [GNU AGPL-3.0](LICENSE) 许可证发布。使用数据集、第三方代码和预训练权重时，还需遵守其各自的许可条款。
