# C-track-LaGoVAD 最新交接

更新于 2026-11-26，Asia/Shanghai。

### 1. 本次任务

从已有的 AutoDL RTX 3090 实例继续 LaGoVAD 部署。交互 SSH 曾成功，SCP 在密码提示后断开。通过同一实例的 JupyterLab 上传并验证部署包，使用网页 Linux 终端检查 CUDA 并建立独立 Python 环境。模型依赖下载过慢，已停止本次安装。

### 2. 修改的代码

更新 [云端交接](../CLOUD_HANDOFF.md)、[连接排查和部署进度](AUTODL_SSH_STATUS.md)、本文件和两份项目日志。部署使用已提交的比赛仓库脚本。作者源码、原始权重和比赛代码无修改。

### 3. 实验环境

- AutoDL 实测 RTX 3090 24,576 MiB（SM 8.6）、驱动 595.91.07、14 vCPU、90 GiB 容器内存上限、50 G 数据盘、Conda 24.4.0。
- 基础镜像为 Python 3.12.3、PyTorch 2.5.1+cu124、CUDA 12.4。实测 CUDA 矩阵乘法通过。驱动支持的 CUDA 版本见历史环境核验。
- 独立环境已安装 Python 3.11.9 和 FFmpeg／FFprobe 4.3。其余固定依赖仍待完成，包括 PyTorch 2.6.0+cu124、TorchVision 0.21.0+cu124、Transformers 4.56.0、Lightning 2.3.3 和 Decord 0.6.0。PyTorch 升级用于兼容 Transformers 的 CLIP `.bin` 加载要求。
- 本地 CPU 与 Intel Arc 140T XPU 历史见 [实验日志](EXPERIMENT_LOG.md) 和 [XPU 报告](XPU_TEST.md)。

### 4. 实验设置

云端两个独立目录分别包含比赛提交 `8273cec` 与作者提交 `e2b93f859ff3077e8ce35e4ce7abae52dfe6a49b`。使用作者 `best.ckpt`、`config.yaml`、OpenAI CLIP ViT-B/16 JIT 与 Hugging Face 文本编码文件。执行 `python -u cloud/preflight.py --load-models` 前先装独立环境。此预检输入视频数为 0，不使用查询或标注。官方视频协议仍为零基第 4 帧起每 8 帧采样、224×224、batch 256、种子 7 和 512 步分块。

### 5. 实验结果

1,185,424,896 字节的部署包通过 SHA-256 校验，11 个权重和配置文件逐个校验通过。基础镜像在 `cuda:0` 的 8×8 矩阵乘法通过。PyTorch 官方 cu124 索引返回 HTTP 200，46,640 字节小请求的传输速率为 20,406 B/s。这项检查仅验证可达性，无法估算大文件速度。作者指定版本的 FFprobe 4.3 从合成 MPEG-4 样本读到 48 帧、24 FPS、320×180。未加载 LaGoVAD，未跑模型推理。无 ROC-AUC、AP 或 IoU-mF1。 [部署进度](AUTODL_SSH_STATUS.md)

### 6. 问题与分析

默认 SCP 和传统 SCP 探针都在密码提示后关闭。日志无认证成功或传输开始的证据，断开位置无法单独归因于密码或 SFTP。JupyterLab 已完成私有上传。首选软件源下载 cuDNN 约 40 KB/s，已停止。替代节点的 8 MiB 试读约 1.0–1.3 MB/s。OpenH264 切到作者固定构建后，FFmpeg 与 FFprobe 可启动，OpenH264 编码仍报库版本不匹配。UCF 云端索引试读返回 HTTP 206，素材的云端使用条件仍待核实。完整数据集与正式评估保持未启动。

### 7. 下一步建议

先用速度更稳定的软件源或预先校验过的 Linux Python 3.11 CUDA 12.4 离线安装包补齐环境，再跑无视频模型加载和合成视频推理，验证抽帧、官方 CLIP、LaGoVAD 与时间轴输出。取得可用于私有云的测试素材后，再按已固定的 8 段清单测试耗时、显存和异常分数。

### 8. Git 信息

本轮在 `Sariel74/C-track-LaGoVAD` 的 `main`（起点 `8273cec`）整理交接。独立作者克隆保持 detached HEAD。云端归档、原始日志、权重、数据集、缓存和凭据保留在 Git 之外。

## 历史记录

### AutoDL SSH 当前状态

终端握手通过，用户已确认完成密码登录。当前交互会话未启用复用，已收到基础环境检查输出。VS Code 曾在下载服务器组件时重置。尚无云端推理结果。小规模试跑包装已补充逐块异常分数日志，代码提交为 2fd17b9。 [连接排查](AUTODL_SSH_STATUS.md)

### AutoDL 云端实测

2026-11-25（北京时间）用户从已认证 SSH 会话返回实测：NVIDIA GeForce RTX 3090，24,576 MiB 显存，截屏时使用 1 MiB。驱动为 595.91.07，nvidia-smi 标注驱动支持 CUDA 13.2。基础镜像 Python 3.12.3、torch 2.5.1+cu124，torch.version.cuda=12.4，torch.cuda.is_available()=True。nproc 为 14，系统盘与数据盘分别约 30 GiB、50 GiB 可用。free -h 显示总量 755 GiB，不能据此确认容器可用配额，实例约定为 90 GB。数据盘列出的可见目录为空。

独立环境安装、权重加载及下载测速仍待执行。本次未跑视频。
