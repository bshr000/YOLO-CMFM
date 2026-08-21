# Contributing to YOLO-CMFM

感谢你关注 YOLO-CMFM。我们欢迎能够提升复现性、可读性、数据兼容性和工程质量的贡献。

## 贡献范围

优先欢迎以下内容：

- 修复可复现的安装、训练、验证或推理问题；
- 改进可见光–SAR 数据加载与异常提示；
- 补充轻量、无需数据集和权重即可运行的测试；
- 完善实验复现说明、模型权重元数据和结果可视化；
- 在不改变论文默认实验设置的前提下提升代码质量。

涉及 CMFM 核心算法、默认训练策略或论文结果的修改，请在 Pull Request 中说明动机、配置差异及验证结果。

## 开发环境

推荐使用 Python 3.10。先根据本机 CUDA/CPU 环境安装 PyTorch，再安装项目依赖：

```bash
python -m pip install --upgrade pip
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

GPU 用户请将 PyTorch 安装源替换为对应的 CUDA 版本，具体命令见 README。

## 提交前检查

至少运行以下轻量检查：

```bash
python -m compileall -q train_hybridfusion.py detect.py val.py ultralytics tests/ci_smoke.py
python tests/ci_smoke.py
```

这些检查不会下载数据集、模型权重或启动训练。

## Pull Request

1. 从最新 `main` 创建功能分支。
2. 保持改动聚焦，不要混入数据集、权重、训练输出或本地绝对路径。
3. 在 PR 中说明问题、修改内容、验证命令及结果。
4. 若指标发生变化，请同时给出数据集划分、模型 YAML、随机种子和完整训练参数。
5. 确保 `YOLO-CMFM CI` 通过后再请求合并。

## 问题反馈

提交 Issue 时请使用仓库模板，并附上操作系统、Python、PyTorch、CUDA、GPU、执行命令和完整错误信息。请勿上传私有数据、凭据或个人机器的绝对路径。

## 许可证

提交贡献即表示你同意按本仓库的 [AGPL-3.0](LICENSE) 许可证发布相关代码。
