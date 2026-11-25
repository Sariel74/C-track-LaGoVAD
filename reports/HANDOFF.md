# C-track-LaGoVAD 最新交接

更新于 2026-11-25，Asia/Shanghai。

### 1. 本次任务

根据团队提供的实际 AutoDL RTX 3090 配置整理迁移方案，将独立官方复现所需的部署文件纳入比赛仓库。云端启动后先进行无视频的 CUDA 和权重加载验证。

### 2. 修改的代码

- 新增根目录 [CLOUD_HANDOFF.md](../CLOUD_HANDOFF.md)、[部署指南](../docs/cloud/CLOUD_SETUP.md)、[复现清单](../docs/cloud/REPRODUCTION_CHECKLIST.md)。
- `cloud/` 纳入 Conda 配置、安装、独立作者克隆、输入校验、设备与权重预检、官方评估包装及比赛开发集专用入口。官方源码从独立作者克隆读取，部署脚本由比赛仓库管理。
- 扩充 `.gitignore`，覆盖额外的模型、数据、缓存和环境路径。模型代码、权重、原比赛源码和历史结果保留。

### 3. 实验环境

- 实例配置来自用户：RTX 3090 24 GB，14 vCPU、90 GB RAM、30 GB 系统盘和 50 GB 免费数据盘，预装 Python 3.12／PyTorch 2.5.1／CUDA 12.4。
- 作者固定提交实际配置：Python 3.11.9、Torch 2.4.0、TorchVision 0.19.0、CUDA 12.4、Transformers 4.56.0、Lightning 2.3.3、Decord 0.6.0、FFmpeg 4.3。
- 迁移环境保留作者 Python、CUDA 和主要依赖，使用 Torch 2.6.0+cu124 与 TorchVision 0.21.0+cu124。Transformers 4.56.0 加载 CLIP `.bin` 需要 Torch ≥2.6。环境、数据、缓存优先放在 `/root/autodl-tmp`。
- 本地 CPU 与 Intel Arc 140T 的历史环境和实测见 [实验日志](EXPERIMENT_LOG.md) 及 [XPU_TEST.md](XPU_TEST.md)。

### 4. 实验设置

作者源码固定到 `e2b93f859ff3077e8ce35e4ce7abae52dfe6a49b`，使用作者 `best.ckpt` 与 `config.yaml`、OpenAI CLIP ViT-B/16 JIT 文件及 HF 文本权重。UCF 流程保留零基帧号 4 起、每 8 帧采样、224×224、batch 256、种子 7、512 步分块和官方 AUC/AP。本轮只准备执行 `python cloud/preflight.py --load-models`，无需视频。后续 8 段预检、40 段比赛开发集和完整 290 段入口保留。

### 5. 实验结果

未运行新模型推理或正式评估。核对 51 个源码对象、作者提交、权重与配置指纹。Python/Bash 语法、固定 8 段清单及模拟 RTX 3090 设备检查通过。云端 AUC、AP、实际显存和速度未测。

### 6. 问题与分析

服务器的真实驱动、剩余空间、依赖解析和 CUDA 加载尚需 SSH 验证。50 GB 数据盘按约 8 GB 的测试视频集规划，103 GB UCF 整包不能放入该数据盘。UCF 云端使用条件与比赛原始数据仍待确认。 [官方核查](OFFICIAL_REPRO_STATUS.md) · [比赛基线](COMPETITION_BASELINE.md)

### 7. 下一步建议

在已租实例从 GitHub 获取比赛代码，用私有传输准备已校验的权重，执行无视频预检。ChatGPT 后续可审查驱动、实际环境、设备及权重加载日志，再决定是否做 8 段测试。

### 8. Git 信息

比赛仓库为 `Sariel74/C-track-LaGoVAD`，分支 `main`，本轮起始于本地 `c25c4df` 与远程 `290c2e2`。同步结果以 GitHub 分支显示的提交为准。独立作者仓库保持固定的 detached HEAD。

### AutoDL SSH 当前状态

终端握手通过，用户已确认完成密码登录。当前交互会话未启用复用，已收到基础环境检查输出。VS Code 曾在下载服务器组件时重置。尚无云端推理结果。小规模试跑包装已补充逐块异常分数日志，代码提交为 2fd17b9。 [连接排查](AUTODL_SSH_STATUS.md)

### AutoDL 云端实测

2026-11-25（北京时间）用户从已认证 SSH 会话返回实测：NVIDIA GeForce RTX 3090，24,576 MiB 显存，截屏时使用 1 MiB。驱动为 595.91.07，nvidia-smi 标注驱动支持 CUDA 13.2。基础镜像 Python 3.12.3、torch 2.5.1+cu124，torch.version.cuda=12.4，torch.cuda.is_available()=True。nproc 为 14，系统盘与数据盘分别约 30 GiB、50 GiB 可用。free -h 显示总量 755 GiB，不能据此确认容器可用配额，实例约定为 90 GB。数据盘列出的可见目录为空。

独立环境安装、权重加载及下载测速仍待执行。本次未跑视频。
