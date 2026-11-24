# C-track-LaGoVAD 最新交接

更新于 2026-11-25，Asia/Shanghai。

### 1. 本次任务

在用户授权后，在 Sariel74 账号下创建私有仓库 C-track-LaGoVAD，配置本地远程 `origin`，将本地 `main` 首次推送至 GitHub，并核对远程分支指向已审核的提交。此次未运行新实验。最近完成的研究仍为原版推理诊断及 ShanghaiTech、Avenue 两组固定查询对照。

### 2. 修改的代码

| 文件 | 变化 |
|---|---|
| `reports/HANDOFF.md` | 更新最新任务和 GitHub 同步状态 |
| `reports/EXPERIMENT_LOG.md` | 追加本次同步记录，注明没有新增实验 |
| `reports/CHANGELOG.md` | 记录首次建立私有远程及分支跟踪 |

远程地址保存在本地 Git 配置中。模型和实验代码未在本次调整，历史结果保留原位置。

### 3. 实验环境

Windows 本地 PyCharm，使用项目 `.venv`。2026-11-24 实测 Python 3.14.7、PyTorch 2.15.0+cpu，`torch.version.cuda=None`，CUDA 和 XPU 对当前 PyTorch 均不可用。设备检测为 Intel Arc 140T，实验使用 CPU float32。

主要依赖为 Transformers 4.57.6、Lightning 2.6.6、PyAV 19.0.2、NumPy 2.5.5、SciPy 1.18.1、Matplotlib 3.11.2、TorchMetrics 1.9.0、Pillow 13.0.0、einops 0.8.2。作者 CUDA 环境尚未做数值复跑。

### 4. 实验设置

本节回顾上次已完成实验。LaGoVAD 使用作者发布的 `upstream/ckpts/best.ckpt` 与同包配置，CLIP 采用 OpenAI ViT-B/16，文件在 `clip16/`。两套权重的 SHA-256 已与前次诊断复核。模型保持 eval，使用原版单文本 `query_captions` 分支和一次 `sigmoid(cap_bin_logits)`，每 8 个原始帧采样一个特征，224×224 输入，批大小 16，CPU 线程 8。每个采样分数回填最多 8 帧。

- 原始 Avenue 基线和实验 B 使用 21 段官方测试 AVI，15,324 帧，其中 3,712 帧为异常。实测 25 FPS，640×360，采样周期 0.32 秒。16 段训练视频仅用来验证数据或提供正常参照。
- 实验 A 使用与独立公开标注副本逐字节匹配的 ShanghaiTech 107 段测试划分，40,791 帧，其中 17,326 帧为异常。输入为 856×480 JPEG 帧序列，按帧索引采样和计分，未从帧文件验证 FPS。各序列只下载每 8 帧的采样图和完整标签。
- 两数据集的固定通用查询为 “Unusual activity on a campus walkway, such as running, walking in the wrong direction, or throwing an object.”
- Avenue 实验 B 的其余查询为 “A person loses their balance and falls to the ground.”、“Two people are physically fighting each other.”、“A person is walking in the wrong direction along the campus walkway.”、“A person is running across the campus walkway.” 和 “A person throws a bag into the air.” 每条查询单独推理。
- AUC 采用连续分数。原始 Avenue 基线的区间阈值固定为 0.50，时间 IoU-mF1 在 0.1、0.2、0.3、0.4、0.5 求均值。A/B 未调阈值，也未按测试结果选择文本。

从项目根目录运行可移植的 Avenue 命令。每次用新输出目录。

~~~powershell
& .\.venv\Scripts\python.exe .\avenue_baseline.py --threads 8 --batch-size 16 --output .\local_results\avenue_rerun_01
& .\.venv\Scripts\python.exe .\avenue_demo.py
~~~

A/B 历史运行命令及当前可复现性限制见 [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md)。

### 5. 实验结果

下表为实测指标，本次交接任务没有新增测量。

| 实验 | 实测结果 | 条件 |
|---|---|---|
| Avenue 原版 | 全帧 ROC-AUC 0.507119，AP 0.295511，IoU-mF1 0，区间 Precision、Recall、F1 均为 0 | 最高分 0.050709，阈值 0.50，零预测区间 |
| 官方 JPEG 对照 | 全帧 ROC-AUC 0.509085 | 同一权重、同一查询、CPU |
| A · ShanghaiTech | 全帧 ROC-AUC 0.470248，106 段可计算视频平均 AUC 0.498786 | 107 段，按测试相机场景重采样的描述性 95% 区间为 0.375350–0.552103 |
| B · Avenue | 通用查询全帧 ROC-AUC 0.507119，六条查询范围 0.506991–0.512275 | 19 段可计算逐视频 AUC；其余两段仍计入全帧 AUC |

A/B 逐帧结果、每段 AUC 和图留在本地 `local_results/experiment_A_shanghaitech_20261124_205353_478859/` 和 `local_results/experiment_B_avenue_queries_20261124_204418_326083/`。此处未报告模型在竞赛正式数据上的表现。原项目导入的竞赛候选实验见 `RESULTS.md`，评价口径与上述不同。

### 6. 问题与分析

- 权重张量、实际文本分支、分数激活、标签方向和帧对齐均已核对。当前两套校园数据的通用异常分排序接近随机。JPEG/直接 RGB 的差异实测只使 Avenue 的 AUC 从 0.507119 变为 0.509085。
- Avenue 的六条查询主要改变分值大小。其余五条与通用曲线的逐视频时间排序中位 Spearman 均超过 0.998，每条有 20–21 段视频的峰值同帧。现有掩码没有逐动作语义标注。
- 原 Avenue 输出目录在排查时曾出现 9 段逐帧 CSV 和 21 段旧指标并存。历史文件保留。后续须每轮使用独立输出目录并核对完成标记。
- A/B 运行器及下载辅助脚本当时写在临时目录。其设置、历史命令和本机结果已记录，暂未整理成可随 GitHub 分发的一键复跑入口。
- 未执行同环境 CUDA 对照。此次结论限于已测权重、数据和查询协议。

### 7. 下一步建议

ChatGPT 优先审查如何用独立视频构造带动作起止时间的匹配/不匹配文本对，提前锁定分数与评价协议。在验证集上对照原版异常头、官方文本匹配分和简单 CLIP 基线，测试集只做一次固定评估。Codex 可在方案确定后整理可复跑的 A/B 入口，再决定是否投入模型改造。

### 8. Git 信息

- 当前分支 `main`，跟踪 `origin/main`。
- 远程为 [Sariel74/C-track-LaGoVAD](https://github.com/Sariel74/C-track-LaGoVAD)，已通过 GitHub 确认是私有仓库。
- 首次 Push 已成功，远程 `main` 当时与本地 `8042493 Establish project handoff and track Avenue tools` 一致。本次追加的交接文件另作同步记录提交。
- 用 `git log -1 --oneline` 查询最新提交，用 `git status --short --branch` 查看未提交改动及与远程同步状态。GitHub 上可直接阅读 `reports/`。
