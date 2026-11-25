# C-track-LaGoVAD 最新交接

更新于 2026-11-25，Asia/Shanghai。

### 1. 本次任务

为 RTX 4090 AutoDL 环境准备论文 UCF-Crime 复现。已在比赛项目外完整克隆作者仓库并固定 `e2b93f859ff3077e8ce35e4ce7abae52dfe6a49b`。部署准备完成，尚未租用实例或启动正式实验。

### 2. 修改的代码

- 比赛项目仅更新 `reports/HANDOFF.md`、`reports/EXPERIMENT_LOG.md`、`reports/CHANGELOG.md`。
- 独立仓库位于 `C:/Users/13288/Documents/Codex/LaGoVAD-official-reproduction`。其中新增 `CLOUD_SETUP.md`、`REPRODUCTION_CHECKLIST.md` 与 `cloud/`。部署文件覆盖环境配置、安装、校验、数据整理、官方入口适配和一键运行。
- 独立仓库的官方跟踪文件与提交内容一致。官方模型代码、原始权重、比赛适配和 PyCharm 环境保留。权重后续直接传到私有实例，留在 Git 排除范围内。

### 3. 实验环境

本地 Windows 11、Core Ultra 7 255H、Intel Arc 140T。使用独立 Python 3.11.18、PyTorch 2.8.0+xpu、Transformers 4.56.0 环境做非推理验证。云端目标是 Linux x86-64、单张 RTX 4090、兼容 CUDA 12.4 的 NVIDIA 驱动、Python 3.11.9、Torch 2.6.0+cu124、TorchVision 0.21.0+cu124、Transformers 4.56.0、Lightning 2.3.3、Decord 0.6.0 和 FFmpeg 4.3 作者构建。云端尚未创建。

### 4. 实验设置

- 从作者发行 ZIP 复用 `best.ckpt` 和 `config.yaml`，检查 ZIP CRC 和成员哈希。OpenAI CLIP ViT-B/16 的 TorchScript 视觉权重和同型号文本权重已就位。独立仓库 `cloud/weights.sha256` 记录各文件哈希。
- 采用作者固定的 UCF-Crime 测试标注，290 个视频，150 正常、140 异常。官方 ZIP 中央目录核对通过，整包约 103 GB，测试文件约 8 GB。正式运行保留原视频 FPS，实际 FPS 未测。
- 官方抽帧为每 8 帧，零基从第 4 帧开始，224×224 直接缩放，CLIP 归一化，批大小 256。作者评估以 `class_names=verbalizer(classes)`、随机种子 7、512 时间步块和 `cls_bin_logits.sigmoid()` 聚合全测试集。
- 云端命令顺序为 `bash cloud/install.sh "$REPRO_ENV"`、激活 conda、`python cloud/stage_ucf.py --data-root "$UCF_DATA" --source <官方ZIP或目录>`、`bash cloud/run_ucf.sh "$UCF_DATA" "$RUN"`。完整参数、上传下载及开关机流程见独立目录的 `CLOUD_SETUP.md`。

### 5. 实验结果

本次未运行新实验。Bash 和 Python 语法、固定提取器接入、290 条合成文件的归档筛选与特征校验、权重哈希全部通过。本地检查 CLIP 文本和 LaGoVAD 载入通过，LaGoVAD 加载 88 个键，CLIP 文本另载 196 个键，意外键 0。未运行模型前向。论文 **81.12% AUC** 仍是参考值，本次 AUC、AP 和百分点差均未测。之前的 8 帧 XPU 兼容性见 [XPU_TEST.md](XPU_TEST.md)。 [论文表 2](https://arxiv.org/html/2503.13160v3#S6.T2)

### 6. 问题与分析

- RTX 4090 支持 CUDA 12.4。Transformers 4.56 因 CLIP 的公开权重是 PyTorch `.bin` 而要求 Torch ≥2.6，故仅将 Torch 和匹配的 TorchVision 升至 2.6.0／0.21.0。运行包装还处理 CLIP 签名和单卡编号，模型权重和模型运算保持原样。云端依赖安装和数值影响尚未实测。
- 官方公开整包入口可访问，官方分包入口本次文件清单未能核实。公开页未说明云端及再分发许可，正式获取和上传前按 `CLOUD_SETUP.md` 查条款，必要时向作者确认。测试视频按 30–50 GB 工作盘预算，整包和 290 条测试提取同时保留时按 140–160 GB 预算。

### 7. 下一步建议

拿到团队确认后，先落实视频使用条件与获取方式，再选实例。登录先验证 CUDA、显卡与磁盘，并按部署清单执行。ChatGPT 可复核依赖变更及官方采样、类别提示和 AUC 口径。

### 8. Git 信息

- 比赛项目起始于 `main` 的 `99878f6`，跟踪 `origin/main`。本次只本地提交报告。
- 独立官方克隆为 detached HEAD，原作者 Git 历史保留。部署文件为本地配套。
- 本次未推送 GitHub。
