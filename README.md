# DLinear 时间序列预测实验

本仓库提供长期时间序列预测实验的代码、公开 ETT 数据及匿名汇总结果，包含 Linear、NLinear、DLinear、多尺度分解、末值中心化、周期稀疏连接、周期模板和岭回归对照。

本公开版本不包含论文、个人署名、Agent 对话、原始日志、截图、环境快照、原始检查点或其他课程提交附件。详细发布范围见 [GITHUB_UPLOAD.md](GITHUB_UPLOAD.md)。

## 目录

| 路径 | 内容 |
| --- | --- |
| [src/](src/) | 原模型、四轮训练评价和数值分析代码 |
| [vendor/](vendor/) | 实际使用的上游实现及原许可证 |
| [data/](data/) | 公开 ETTh1、ETTh2 数据 |
| [reference_results/](reference_results/) | 四轮匿名汇总表，仅含模型、误差、种子数和参数量等研究字段 |
| [round3/protocol.md](round3/protocol.md)、[round4/protocol.md](round4/protocol.md) | 公开实验协议 |
| [tools/](tools/) | 完整性检查与独立工作目录训练入口 |
| [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) | 数据来源、上游版本和许可证 |

## 安装与检查

文件检查仅需要 Python 3.10 及以上版本：

```bash
python -B tools/verify_public_repo.py
python -B tools/run_training.py preflight
```

训练使用 Linux 和 CUDA 版 PyTorch。原记录的主要依赖为 Python 3.13、PyTorch 2.7.1+cu118、NumPy 2.1.3、pandas 2.2.3 和 matplotlib 3.10.0：

```bash
python -m pip install -r requirements.txt
```

## 从头运行

从仓库根目录执行，使用仓库外尚不存在的目录：

```bash
python -B tools/run_training.py prepare --workdir ../dlinear-retrain/experiment
OPENBLAS_NUM_THREADS=1 python -B -u tools/run_training.py run --workdir ../dlinear-retrain/experiment --device cuda:0
```

入口先创建不含权重和旧训练记录的工作副本，再依次执行四轮原训练、评价和分析程序。上游版本查询使用核验过的 [source_manifest.json](source_manifest.json) 中记录的提交号。旧程序需要的两份文档留档使用本公开 README，不读取个人论文或其他本机材料。

前三轮为 168 次正式神经网络训练，另有 4 次先导、2 次协议重放和 48 个岭回归候选；第四轮冻结本次新训练的模型，评价后续时段。建议预留至少 10 GiB 磁盘空间。中途失败时保留工作目录，另建目录重新运行；已完整完成的轮次可继续使用。

新生成的权重、日志、环境记录和预测均留在仓库外，不属于公开上传文件。原始检查点未公开，因此本仓库不提供直接加载原权重的推理入口。

## 研究范围

输入为过去 336 小时的七个变量，预测长度为 96 或 336 小时。训练、验证和原测试区间分别为行号 `[0,8640)`、`[8640,11520)`、`[11520,14400)`；第四轮评价 `[14400,17420)`。

前三轮包含探索性后续实验。动态门控未超过验证集选择的固定尺度，周期先验也没有获得额外收益；这些边界保留在汇总结果中。后续时段比较不能解释为独立数据集上的确认性结论。

匿名汇总表来自既有实验记录，数值未改写。本次公开整理未重新执行 GPU 训练。不同 GPU、CUDA 或软件构建的逐位一致性需另行验证。项目使用了 Agent 辅助，相关对话不在本公开仓库中。
