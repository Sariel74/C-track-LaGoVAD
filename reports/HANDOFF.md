# C-track-LaGoVAD 最新交接

更新于 2026-11-25，Asia/Shanghai。

### 1. 本次任务

核对并同步 Intel Arc 140T 的 XPU 兼容性结果。本轮更新交接与历史记录。上次已在比赛项目外完整克隆作者源码并固定到 e2b93f859ff3077e8ce35e4ce7abae52dfe6a49b，AutoDL 部署准备已完成。

### 2. 修改的代码

- 比赛项目仅更新 `reports/HANDOFF.md`、`reports/EXPERIMENT_LOG.md`、`reports/CHANGELOG.md`。
- 独立仓库位于 `C:/Users/13288/Documents/Codex/LaGoVAD-official-reproduction`。其中新增 `CLOUD_SETUP.md`、`REPRODUCTION_CHECKLIST.md` 与 `cloud/`。部署文件覆盖环境配置、安装、校验、数据整理、官方入口适配和一键运行。
- 独立仓库的官方跟踪文件与提交内容一致。官方模型代码、原始权重、比赛适配和 PyCharm 环境保留。权重后续直接传到私有实例，留在 Git 排除范围内。

### 3. 实验环境

本机为 Windows 11 家庭版中文版 25H2（26200.9974），Core Ultra 7 255H、Intel Arc 140T，显卡驱动 32.0.101.7026。

| 用途 | 环境 | 设备实测 |
|---|---|---|
| 原比赛项目与历史 Avenue、ShanghaiTech 实验 | 项目 `.venv`，Python 3.14.7、PyTorch 2.15.0+cpu、Transformers 4.57.6 | 历史推理使用 CPU。该 PyTorch 构建的 `torch.version.xpu=None`，`torch.xpu.is_available()=False`。 |
| Intel Arc 140T 兼容性测试 | 项目外 `xpu_test`，Python 3.11.18、PyTorch 2.8.0+xpu、TorchVision 0.23.0+xpu、Transformers 4.56.0、Lightning 2.3.3 | `torch.xpu.is_available()=True`，检测到 1 张 Intel Arc 140T。CLIP 与 LaGoVAD 均在 `xpu:0` 完成推理。 |
| AutoDL 官方复现计划 | Linux x86-64、RTX 4090、CUDA 12.4、Python 3.11.9、PyTorch 2.6.0+cu124、TorchVision 0.21.0+cu124、Transformers 4.56.0、Lightning 2.3.3、Decord 0.6.0、FFmpeg 4.3 | 尚未创建云端实例或测量结果。 |

原项目 `.venv` 继续保留，独立 XPU 测试环境没有改动原依赖。运行命令、主要依赖和权重哈希见 [XPU_TEST.md](XPU_TEST.md)。

### 4. 实验设置

- 从作者发行 ZIP 复用 `best.ckpt` 和 `config.yaml`，检查 ZIP CRC 和成员哈希。OpenAI CLIP ViT-B/16 的 TorchScript 视觉权重和同型号文本权重已就位。独立仓库 `cloud/weights.sha256` 记录各文件哈希。
- 采用作者固定的 UCF-Crime 测试标注，290 个视频，150 正常、140 异常。官方 ZIP 中央目录核对通过，整包约 103 GB，测试文件约 8 GB。正式运行保留原视频 FPS，实际 FPS 未测。
- 官方抽帧为每 8 帧，零基从第 4 帧开始，224×224 直接缩放，CLIP 归一化，批大小 256。作者评估以 `class_names=verbalizer(classes)`、随机种子 7、512 时间步块和 `cls_bin_logits.sigmoid()` 聚合全测试集。
- 云端命令顺序为 `bash cloud/install.sh "$REPRO_ENV"`、激活 conda、`python cloud/stage_ucf.py --data-root "$UCF_DATA" --source <官方ZIP或目录>`、`bash cloud/run_ucf.sh "$UCF_DATA" "$RUN"`。完整参数、上传下载及开关机流程见独立目录的 `CLOUD_SETUP.md`。

### 5. 实验结果

本次是文档同步，未运行新实验。Intel Arc 140T 的历史实测成功处理了 Avenue `01.avi` 的 8 张采样帧，输入为 224×224，CLIP 特征为 8×512，LaGoVAD 输出 1×8 的有限异常分数。CLIP 和 LaGoVAD 的单次前向耗时分别为 0.708 秒和 2.076 秒，PyTorch XPU 峰值内存分配约 723 MiB。测试日志无 CPU 回退警告。该测试未计算 AUC。 [XPU_TEST.md](XPU_TEST.md)

此前 AutoDL 准备通过脚本语法、固定提取器接入、290 条合成文件、权重哈希和本地权重加载检查。论文 **81.12% AUC** 仍是参考值，正式 UCF-Crime AUC、AP 和与论文的差距均未测。 [论文表 2](https://arxiv.org/html/2503.13160v3#S6.T2)

### 6. 问题与分析

- RTX 4090 支持 CUDA 12.4。Transformers 4.56 因 CLIP 的公开权重是 PyTorch `.bin` 而要求 Torch ≥2.6，故仅将 Torch 和匹配的 TorchVision 升至 2.6.0／0.21.0。运行包装还处理 CLIP 签名和单卡编号，模型权重和模型运算保持原样。云端依赖安装和数值影响尚未实测。
- 官方公开整包入口可访问，官方分包入口本次文件清单未能核实。公开页未说明云端及再分发许可，正式获取和上传前按 `CLOUD_SETUP.md` 查条款，必要时向作者确认。测试视频按 30–50 GB 工作盘预算，整包和 290 条测试提取同时保留时按 140–160 GB 预算。

### 7. 下一步建议

拿到团队确认后，先落实视频使用条件与获取方式，再选实例。登录先验证 CUDA、显卡与磁盘，并按部署清单执行。ChatGPT 可复核依赖变更及官方采样、类别提示和 AUC 口径。

### 8. Git 信息

- 分支 `main` 跟踪 `origin/main`。完整 XPU 报告来自 `99878f6`，本次同步只追加文档说明。
- 独立官方克隆为 detached HEAD，原作者 Git 历史保留。部署文件为本地配套。
- GitHub 同步以远程 `main` 的实际提交为准，可用 Git 查看本地与远程分支状态。
