# C-track-LaGoVAD 最新交接

更新于 2026-11-25，Asia/Shanghai。

### 1. 本次任务

核对官方 UCF-Crime 复现与比赛 0–16 轮记录，落实 50 元内的云端诊断顺序。本轮只读核对并准备脚本，未运行新模型实验。

### 2. 修改的代码

- 新增 [整体方案](CLOUD_DIAGNOSTIC_PLAN.md)、[官方核查](OFFICIAL_REPRO_STATUS.md)、[比赛基线](COMPETITION_BASELINE.md)、[预算](CLOUD_COST_ESTIMATE.md) 和 [候选实验](NEXT_EXPERIMENTS.md)。
- 项目外的 `LaGoVAD-official-reproduction` 增加 `cloud/diagnostic_inputs.py`、`cloud/diagnostic_run.py` 与 `cloud/score_competition.py`。仅修改部署层 `cloud/official_entry.py` 和其 `CLOUD_SETUP.md`。官方跟踪源码及比赛代码未改。
- 追加实验日志与变更日志。现有结果、比赛代码和权重保留。原 PyCharm 环境保留。

### 3. 实验环境

- 历史 CPU 环境为 Windows 11、Python 3.14.7、PyTorch 2.15.0+cpu、Transformers 4.57.6，XPU 不可用。独立 XPU 实测为 Python 3.11.18、PyTorch 2.8.0+xpu、TorchVision 0.23.0+xpu、Transformers 4.56.0，识别 Intel Arc 140T，驱动 32.0.101.7026。先前 8 帧测试通过，峰值约 723 MiB。 [XPU_TEST.md](XPU_TEST.md)
- 云端预定 Linux x86-64、RTX 4090 24 GB、Python 3.11.9、PyTorch 2.6.0+cu124、TorchVision 0.21.0+cu124、CUDA 12.4、Transformers 4.56.0、Lightning 2.3.3、Decord 0.6.0、FFmpeg 4.3。起机与安装尚未执行。

### 4. 实验设置

- 固定源 `e2b93f859ff3077e8ce35e4ce7abae52dfe6a49b`，保存作者 LaGoVAD `best.ckpt`、配置和 OpenAI ViT-B/16 哈希。先用固定 8 段 UCF，后续完整划分 290 段。按实际视频 FPS，每 8 帧从零基帧 4 起取样，224×224、作者归一化、batch 256、随机种子 7、512 时间步。UCF 使用作者类提示及 `cls_bin_logits.sigmoid()`。
- 比赛 40 段拟采用作者图像协议及原模型的 `query_captions`，固定第 0 轮的英文映射、区间解码和评价。75 段保留。具体命令分别见独立目录 `CLOUD_SETUP.md` 第 5 节及 [比赛基线](COMPETITION_BASELINE.md)。

### 5. 实验结果

本次没有新推理、AUC/AP/F1 或费用。核对官方 ZIP 的目录与测试名单，作者 290 条无漏项或多项，其中正常 150、异常 140。测试成员约 8 GB。已有比赛第 0 轮开发 F1 0.094，第 9 轮 0.221，第 14 轮 0.230。第 14–16 轮开发和历史测试输出分别逐字节相同。论文 81.12% 为参考值。 [实验日志](EXPERIMENT_LOG.md)

### 6. 问题与分析

已实测 HTTP Range 能读目录与测试名单，视频载荷、源站向 AutoDL 的吞吐与许可仍待确认。比赛的 40／75 段原视频和标签未在本轮检查位置找到。历史折外分数的解码仍在同一 40 段选取，源数据重叠未排除。新脚本语法、固定名单与合成开发输入检查通过，云端 CUDA 执行未测。

### 7. 下一步建议

优先在权限和费用确认后做 8 段 UCF CUDA 预检，用实测更新完整 290 段预算。ChatGPT 可审查 40 段来源分组、帧对齐检查和冻结历史第 0 轮解码的公平性。 [候选实验](NEXT_EXPERIMENTS.md)

### 8. Git 信息

比赛项目 `main` 跟踪 `origin/main`，起始 `290c2e2`。本轮提交只包含报告，本地最新提交可用 `git log -1 --oneline` 查询。未推送。独立复现的部署文件保存在项目外。
