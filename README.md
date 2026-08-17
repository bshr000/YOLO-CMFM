# YOLO-CMFM
## 基于边缘引导与门控交叉注意力的可见光-SAR多模态目标检测方法

本仓库是本人论文 **YOLO-CMFM** 的官方实现，完整复现了论文提出的网络结构、训练流程与实验配置。

> **论文核心创新**：提出以跨模态融合模块 **CMFM** 为核心的双分支检测框架。  
> CMFM 由 **LEGA**、**BCA** 与 **CGG** 三个子模块协同构成，在跨模态特征对齐与互补信息利用中引入边缘引导与门控交叉注意力机制，从而有效提升复杂场景下的检测性能与鲁棒性。更多技术细节请参见论文正文。

---
> 🚧 仓库持续更新中，相关代码与文档将逐步补充完善。
## 项目特点



- 支持多模态输入（如 `use_simotm="RGBT"`）。
- 新增融合模块，位于 `ultralytics/nn/Addmodules/`。
- 提供完整实验流程：
  - 训练：`train_hybridfusion.py`
  - 验证：`val.py`
  - 推理：`detect.py`
  - 速度测试：`get_FPS.py`
  - 参数量与 GFLOPs 统计：`get_Params.py`

---

## 目录结构（核心）

```text
YOLO-CMFM
├─ ultralytics/                 # 主体框架与自定义模块
│  └─ nn/Addmodules/            # CMFM/HybridFusion 等新增模块
├─ multimodels/                 # 模型结构配置（yaml）
├─ data/
│  └─ OGSOD.yaml                # 数据集配置
├─ train_hybridfusion.py        # 训练入口
├─ val.py                       # 验证入口
├─ detect.py                    # 推理入口
├─ get_FPS.py                   # 推理速度测试
├─ get_Params.py                # 参数量 / FLOPs 统计
├─ requirements.txt
└─ LICENSE
```

---

## 环境配置

```bash
pip install -r requirements.txt
```

---

## 数据准备

### 数据集下载

论文正式实验使用 OGSOD-1.0 与 OSPRC；MVSDA 和 AirMOS 作为后续扩展数据集单独维护，避免与论文实验范围混淆。

| 数据集 | 定位 | 下载地址 | 提取码/状态 |
| --- | --- | --- | --- |
| OGSOD-1.0 | 论文主实验 | [百度网盘](https://pan.baidu.com/s/1C5NxUWPQ9FVraeI1rvOx8A?pwd=7l6j) / [Google Drive](https://drive.google.com/file/d/1CN_qOyMLY0aRqvvAhY6af76PobXwXNyf/view?usp=sharing) | `7l6j`（百度网盘） |
| OSPRC | 论文鲁棒性实验 | [百度网盘](https://pan.baidu.com/s/1rLSx8NzewvQi9O9Bsw6Hzg?pwd=d7bs) | `d7bs` |
| MVSDA | 扩展机场检测实验 | [Science Data Bank](https://doi.org/10.57760/sciencedb.j00001.01276) | 以数据页面说明为准 |
| AirMOS | 扩展机场检测实验 | [论文 DOI](https://doi.org/10.1109/CAIT70489.2026.11553880) | 数据下载链接待更新 |

更多信息请参阅[数据集维护页面](https://chenglongli.cn/Datasets-and-benchmark-code/)。下载和使用数据集前，请遵守其许可协议及引用要求。

### 可见光–SAR 数据组织

本项目使用成对的可见光与 SAR 图像。推荐按以下目录组织数据：

```text
OGSOD/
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

需要满足以下配对规则：

- 可见光目录名必须包含 `visible`，程序通过将路径中的 `visible` 替换为 `infrared` 查找对应的 SAR 图像。
- 两种模态的文件名必须完全相同，例如 `images/visible/000001.jpg` 对应 `images/infrared/000001.jpg`。
- 每对图像应完成空间配准。推荐保持相同的宽、高；程序可以缩放尺寸不同的图像，但无法修正空间错位。
- 可见光图像按 BGR 三通道读取，SAR 图像按灰度单通道读取，最终组成四通道输入，因此训练参数使用 `use_simotm="RGBT"` 和 `channels=4`。
- `train.txt` 和 `val.txt` 每行填写一张可见光图像的绝对路径，或以 `./` 开头、相对于列表文件所在目录的路径，例如 `./images/visible/000001.jpg`。
- 训练标签由可见光图像路径中的 `images` 自动映射到 `labels`，即 `images/visible/000001.jpg` 对应 `labels/visible/000001.txt`。`labels/infrared` 可保留同名标签以维持数据集对称结构，但当前训练流程使用 `labels/visible` 中的标签。
- 标签采用标准 YOLO 检测格式，每行为 `class_id x_center y_center width height`，坐标均归一化到 `[0, 1]`。

`train.txt` 内容示例：

```text
./images/visible/000001.jpg
./images/visible/000002.jpg
```

将数据集解压到仓库根目录下的 `datasets/OGSOD/`。`data/OGSOD.yaml` 默认使用以下可移植相对路径：

```yaml
path: OGSOD
train: train.txt
val: val.txt
nc: 3
names: [bridge, harbor, oil tank]
```

---

## 快速开始

### 1) 训练

```bash
python train_hybridfusion.py \
  --model multimodels/11s-hybridfusion-CMFM_lega_cross_gate2.yaml \
  --data data/OGSOD.yaml \
  --device 0 \
  --epochs 400
```

Windows PowerShell 可使用单行命令：

```powershell
python train_hybridfusion.py --model multimodels/11s-hybridfusion-CMFM_lega_cross_gate2.yaml --data data/OGSOD.yaml --device 0 --epochs 400
```

训练结果默认保存在 `runs/train/yolo11s-hybridfusion-CMFM-400/`，最佳权重为 `weights/best.pt`。

### 2) 验证

```bash
python val.py --weights weights/best.pt --data data/OGSOD.yaml --device 0
```

### 3) 推理

```bash
python detect.py --weights weights/best.pt --source datasets/OGSOD/val.txt --device 0
```

### 4) 速度测试

```bash
python get_FPS.py --weights path/to/best.pt --device 0 --channels 4
```

### 5) 参数量 / FLOPs 统计

```bash
python get_Params.py --weights path/to/best.pt --device 0 --channels 4
```

---

## 模型权重

模型权重后续通过 GitHub Releases 或其他公共存储服务发布。推荐同时提供模型配置、训练参数、结果文件和 SHA-256 校验值。

### OGSOD-1.0

| 模型 | 建议文件名 | 权重 |
| --- | --- | --- |
| YOLO-CMFM-n | `yolo-cmfm-ogsod-n.pt` | 待更新 |
| YOLO-CMFM-s | `yolo-cmfm-ogsod-s.pt` | 待更新 |
| YOLO-CMFM-m | `yolo-cmfm-ogsod-m.pt` | 待更新 |

### OSPRC

| 成像组合 | 建议文件名 | 权重 |
| --- | --- | --- |
| 10 m + VH | `yolo-cmfm-osprc-10-vh.pt` | 待更新 |
| 10 m + VV | `yolo-cmfm-osprc-10-vv.pt` | 待更新 |
| 20 m + VH | `yolo-cmfm-osprc-20-vh.pt` | 待更新 |
| 20 m + VV | `yolo-cmfm-osprc-20-vv.pt` | 待更新 |
| Cloud + VH | `yolo-cmfm-osprc-cloud-vh.pt` | 待更新 |
| Cloud + VV | `yolo-cmfm-osprc-cloud-vv.pt` | 待更新 |

### 扩展数据集

| 数据集 | 建议文件名 | 指标 | 权重 |
| --- | --- | --- | --- |
| MVSDA | `yolo-cmfm-mvsda-s.pt` | 待补充 | 待更新 |
| AirMOS | `yolo-cmfm-airmos-<combination>-s.pt` | 待补充 | 待更新 |

当前仓库尚未包含训练完成的 `.pt` 权重。使用本仓库训练时，最佳权重默认生成在 `runs/train/<experiment>/weights/best.pt`。MVSDA 与 AirMOS 不属于本文正式实验，其指标将在对应扩展实验完成后补充。

---

## 结果展示

### OGSOD-1.0 主结果

YOLO-CMFM 在 OGSOD-1.0 上取得最高 **96.2% mAP@50** 和 **75.1% mAP@50:95**，同时保持实时推理能力。

| 模型 | mAP@50 | mAP@50:95 | Params (M) | GFLOPs | FPS |
| --- | ---: | ---: | ---: | ---: | ---: |
| YOLO-CMFM-n | 94.9 | 66.0 | 6.3 | 18.5 | 75.3 |
| YOLO-CMFM-s | 96.0 | 70.8 | 23.2 | 64.2 | 60.5 |
| **YOLO-CMFM-m** | **96.2** | **75.1** | 48.4 | 212.3 | 58.6 |

### OSPRC 复杂成像条件

OSPRC 用于验证不同可见光分辨率、SAR 极化方式和云遮挡条件下的鲁棒性。括号内为多模态模型相对最佳单模态结果的绝对提升。

| 成像组合 | Bridge AP50 | Harbor AP50 | Oil Tank AP50 | mAP@50 | mAP@50:95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10 m + VH | 91.7 | 99.3 | 60.3 | 83.8（+1.7） | 53.2（+3.0） |
| 10 m + VV | 91.1 | 99.4 | 57.8 | 82.7（+0.8） | 53.0（+2.9） |
| 20 m + VH | 91.3 | 99.2 | 55.3 | 82.0（+2.1） | 51.0（+3.2） |
| 20 m + VV | 91.7 | 99.4 | 56.4 | 82.5（+2.6） | 51.3（+3.5） |
| Cloud + VH | 88.9 | 99.4 | 53.0 | 81.4（+6.3） | 50.4（+4.5） |
| **Cloud + VV** | **91.1** | **99.4** | **58.6** | **82.9（+6.3）** | **52.0（+4.6）** |

云遮挡场景中，可见光单模态模型的 mAP@50 下降至 51.7%，而 YOLO-CMFM 通过 SAR 结构信息补偿，将 Cloud-VV 条件下的 mAP@50 提升至 82.9%，体现了跨模态互补优势。

### 跨 YOLO 框架泛化结果

CMFM 可集成到多个 Ultralytics YOLO 检测框架中。下表只列出加入 CMFM 后的可见光–SAR 多模态结果，括号内为相对对应最佳单模态模型的提升。

| 模型 | mAP@50 | mAP@50:95 |
| --- | ---: | ---: |
| YOLOv5s-CMFM | 96.0（+0.7） | 69.7（+4.8） |
| YOLOv6s-CMFM | 94.4（+0.4） | 63.2（+1.6） |
| YOLOv8s-CMFM | 95.8（+0.4） | 71.7（+4.9） |
| YOLOv9s-CMFM | 95.7（+0.5） | 69.8（+2.6） |
| YOLOv10s-CMFM | 95.6（+1.9） | **71.8（+4.6）** |
| YOLOv11s-CMFM | 96.0（+0.4） | 70.8（+2.9） |
| YOLOv12s-CMFM | **96.2（+0.5）** | 71.7（+4.6） |

### 消融实验

消融实验以 YOLOv11s-Add 为基线，依次验证 LEGA、BCA 和 CGG 的独立贡献与协同作用。

| LEGA | BCA | CGG | mAP@50 | mAP@50:95 |
| :---: | :---: | :---: | ---: | ---: |
|  |  |  | 95.7 | 69.5 |
|  | ✓ |  | 95.7 | 69.8 |
|  |  | ✓ | 95.9 | 69.9 |
| ✓ | ✓ |  | 95.9 | 70.6 |
| ✓ |  | ✓ | 95.8 | 70.8 |
| ✓ | ✓ | ✓ | **96.0（+0.3）** | **70.8（+1.3）** |

### 定性结果与可视化

论文通过多阈值 PR 曲线和 Grad-CAM 热力图进一步分析模型性能。YOLO-CMFM 在 IoU=0.75 和 IoU=0.90 的严格阈值下保持更平滑的 PR 曲线；热力图响应更集中于真实目标区域，同时减少纹理背景和 SAR 散斑噪声造成的无关激活。后续将补充以下原始高清图：

- OGSOD-1.0 可见光、SAR 与检测结果对比；
- OSPRC 云遮挡场景下的单模态与多模态检测对比；
- IoU=0.50、0.75、0.90 的 PR 曲线；
- Visible、SAR 与 CMFM 模型的 Grad-CAM 对比。

### 论文实验设置

| 项目 | 配置 |
| --- | --- |
| GPU | NVIDIA GeForce RTX 4090 24 GB |
| CPU | Intel Xeon Gold 6530 |
| Python | 3.9.18 |
| CUDA | 11.8 |
| PyTorch | 2.1 |
| 输入尺寸 | 640 × 640 |
| Batch size | 16 |
| 训练轮数 | 400 epochs |
| 优化器 | SGD |
| 初始学习率 | 0.01 |
| Momentum | 0.937 |
| Weight decay | 0.0005 |

---

## 参考文献

- [YOLO-CMFM: A Visible-SAR Multimodal Object Detection Method Based on Edge-Guided and Gated Cross-Attention Fusion](https://www.mdpi.com/2072-4292/18/1/136)

```bibtex
@article{zhao2026yolo,
  title={YOLO-CMFM: A Visible-SAR Multimodal Object Detection Method Based on Edge-Guided and Gated Cross-Attention Fusion},
  author={Zhao, Xuyang and Zhao, Lijun and Shi, Keli and Ren, Ruotian and Zhang, Zheng},
  journal={Remote Sensing},
  volume={18},
  number={1},
  pages={136},
  year={2026},
  doi={10.3390/rs18010136},
  publisher={MDPI}
}
```

---

## 致谢

- Ultralytics YOLO
- YOLO-RGBT 相关开源工作
- B站“魔鬼面具”相关实现思路与代码参考
