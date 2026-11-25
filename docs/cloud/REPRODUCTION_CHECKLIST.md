# RTX 3090 官方复现清单

- [x] 确认比赛仓库、作者完整克隆及固定 `e2b93f859ff3077e8ce35e4ce7abae52dfe6a49b`。比赛代码与作者源码分别保留。
- [x] 核对 LaGoVAD、配套配置、OpenAI 原始视觉 CLIP 与 HF 文本 CLIP 的本地哈希。视频和权重走私有运输。
- [x] 环境配置、版本和设备门槛更新到 RTX 3090 24 GB／SM 8.6 和 PyTorch 2.6.0+cu124。保留作者的采样和指标。
- [ ] 已租实例登录后核对驱动、显卡显示、剩余磁盘和 GitHub 私有仓库访问。安装独立环境并运行 `python cloud/preflight.py --load-models`。
- [ ] 取得可用的 8 段测试视频后做 CUDA 小规模推理。记录解码、CLIP 和 LaGoVAD 耗时，GPU 内存、磁盘和运行日志。子集 AUC/AP 仅检查链路。
- [ ] 正式 290 段须另外批准。使用作者的 150 正常＋140 异常清单、每 8 帧从零基帧 4 抽样、224×224 直接缩放、CLIP 归一化、batch 256、种子 7 和 512 步分块。将 `sigmoid(cls_bin_logits)` 用于原作者的特征步 ROC-AUC/AP。参考论文 UCF-Crime AUC 81.12%。 [论文表 2](https://arxiv.org/html/2503.13160v3#S6.T2)
- [ ] 下载日志、指标和清单，确认文件可读并在控制台停止实例。

历史归档、数据许可和 Range 验证边界见 [官方核查报告](../../reports/OFFICIAL_REPRO_STATUS.md)，本机与服务器接续命令见 [部署步骤](CLOUD_SETUP.md)。
