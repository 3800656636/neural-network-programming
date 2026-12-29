# 神经网络编程：跨越架构与模态边界

**Neural Network Programming Across Architectures and Modalities**

本仓库收录论文实验代码、数值记录与自训练权重。通用编程协议、编译器、运行时与 SDK 单独维护在 [NFunc](https://github.com/3800656636/NFunc)。

**[中文实验主页](https://3800656636.github.io/neural-network-programming/) · [English explorer](https://3800656636.github.io/neural-network-programming/en/)**

[命题簇图谱](https://3800656636.github.io/neural-network-programming/#clusters)展示 50 条测试轨迹中每个观测窗的五轮簇归属。[双球实验](https://3800656636.github.io/neural-network-programming/#motion)可切换输入状态、程序与干预方式。运行 `python tools/export_motion.py` 可从已发布的冻结权重重新生成双球回放数据。

## 从 CPU 复核开始

在仓库根目录用 Python 3.10 或更新版本运行以下命令。第一条只用标准库，从逐次记录复算机器人与 Push-T 结果。后三条使用 NumPy 和随仓库提供的八组冻结权重重新运行受控实验。

~~~bash
python tools/verify_results.py
python -m pip install numpy
cd control
python replay.py --all --panels 64 --out replay_results
~~~

快速试跑可使用 `python replay.py --seed 6201 --panels 1`。完整运行覆盖 512 个词表和 1,024 个程序。可与 `control/retrained/summary.json` 对照，浮点误差可能随运行环境略有变化。

附录 H.1 的五组对照可在仓库根目录运行 `python control/ablation/run.py` 复核。完整记录见 [trials.csv](control/ablation/trials.csv)。

## 实验索引

| 研究问题 | 代码与记录 |
| --- | --- |
| 无配对语义发现与组合执行 | `control/blind.py`、`control/replay.py`、`control/retrained/` |
| 视觉状态机、内部命题与干预 | `robot/machine.py`、`robot/discover.py`、`robot/lab/` |
| LIBERO 技能组合、持物重试与 LIBERO-Plus 扰动 | `robot/final/runbench.py`、`robot/final/plan/`、`robot/final/record/` |
| 倾倒函数提取与临界力搜索 | `work/phase2/physics.py`、`work/phase2/out/physics/` |
| 声音、视觉、金融与跨模态复用 | `work/phase2/`、`work/early3/`、`qcode/` |
| Push-T 多源知识融合 | `lewm/le_reproduce.py`、`lewm/model-results/Le_goals.csv` |
| 消融与重复训练 | `work/ablation/`、`bin/replica.py` |

## 权重与复现材料

[下载 paper-v2 附件](https://github.com/3800656636/neural-network-programming/releases/tag/paper-v2)。每个 ZIP 独立解压到仓库根目录。按组下载该组的全部编号，编号只用于控制包大小。也可以在根目录使用已登录的 GitHub CLI 下载全部附件并校验解包。

~~~bash
gh release download paper-v2 -R 3800656636/neural-network-programming -D downloads -p '*.zip'
python tools/restore.py downloads
~~~

| 分组 | 内容 |
| --- | --- |
| robot | 机器人自训练模型、状态机、记忆与写入模块 |
| replicas | 独立复跑、分层命题与阶段一检查点 |
| multimodal | 多模态、物理、消融权重与部分预测记录 |
| lewm | Push-T 回放输入及统计量 |

[清单](artifacts/manifest.json)记录每个文件的位置、来源和 SHA-256。rerun 表示最终复跑，local 表示本机保留的配套权重，phase2、ablation 和 replay 表示相应的独立归档。protocol_lock 标记与机器人实验锁定摘要匹配的权重。仅加载可信来源的模型文件。

## 运行范围

复核已有数值无需 GPU。重新训练和仿真需另外配置 PyTorch、对应的模拟器与数据。外部预训练骨干、原始视听数据、机器人数据集及云主机部署脚本未随包分发。请按原项目的许可获取 V-JEPA 2、LIBERO、LIBERO-Plus、DROID、LeWM 等相应资源。可从 `robot/download.py`、`robot/final/fetch_lp.py` 和 `lewm/le_assets.py` 查看资源入口。

为保留实验脚本间的相对路径，保留了 `work/phase1` 和 `robot` 两个运行目录。前者用于阶段训练，后者用于最终评测。部分研究脚本使用实验时的目录约定，运行前应核对输入路径和输出位置。建议在独立副本中复跑，保留原始评测记录。

## 许可证

本项目的实验代码、文档与项目自有模型权重采用 [MIT 许可证](LICENSE)。第三方资源保留各自的许可条款。微调的视觉模块见[第三方声明](THIRD_PARTY_NOTICES.md)。
