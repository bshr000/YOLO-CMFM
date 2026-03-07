# YOLO-CMFM

基于 **Ultralytics YOLO** 的 RGBT（可见光-红外）多模态目标检测改进实现，包含 CMFM/HybridFusion 等融合模块，并提供训练、验证、推理与模型速度统计脚本。

> 当前实现基于 YOLOv11 双分支思路，参考了 YOLO-RGBT 与相关开源实践。

---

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
conda create -n yolo11 python=3.10 -y
conda activate yolo11
pip install -r requirements.txt
```

---

## 数据准备

1. 按 YOLO 数据组织方式准备数据。
2. 将 `data/OGSOD.yaml` 中的 `train`、`val` 路径修改为本地实际路径。
3. 类别配置示例：

```yaml
nc: 3
names: ['bridge', 'harbor', 'oil tank']
```

---

## 快速开始

### 1) 训练

```bash
python train_hybridfusion.py
```

### 2) 验证

```bash
python val.py
```

### 3) 推理

```bash
python detect.py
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

## 结果展示

可在此补充核心实验结果（如 mAP、FPS、Params、GFLOPs）与可视化示例图。

---

## 参考文献

- [YOLO-CMFM: A Visible-SAR Multimodal Object Detection Method Based on Edge-Guided and Gated Cross-Attention Fusion](https://www.mdpi.com/2072-4292/18/1/136)

```bibtex
@article{zhao2025yolo,
  title={YOLO-CMFM: A Visible-SAR Multimodal Object Detection Method Based on Edge-Guided and Gated Cross-Attention Fusion},
  author={Zhao, Xuyang and Zhao, Lijun and Shi, Keli and Ren, Ruotian and Zhang, Zheng},
  journal={Remote Sensing},
  volume={18},
  number={1},
  pages={136},
  year={2025},
  publisher={MDPI}
}
```

---

## 致谢

- Ultralytics YOLO
- YOLO-RGBT 相关开源工作
- B站“魔鬼面具”相关实现思路与代码参考