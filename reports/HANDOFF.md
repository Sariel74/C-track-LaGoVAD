# C-track-LaGoVAD 最新交接

更新于 2026-11-26，Asia/Shanghai。

### 1. 本次任务

在现有 AutoDL RTX 3090 实例完成独立环境安装、官方权重加载和合成视频推理。两份云端仓库和权重沿用上次部署。已核对上次的安装进程完全退出，当前实例保持运行。

### 2. 修改的代码

更新 [云端交接](../CLOUD_HANDOFF.md)、[连接与部署状态](AUTODL_SSH_STATUS.md)、本文件、[实验日志](EXPERIMENT_LOG.md) 和 [变更日志](CHANGELOG.md)。云端运行目录包含合成验证脚本、真实日志和结果 JSON。作者与比赛的跟踪源码、模型结构和权重保持原样。

### 3. 实验环境

- RTX 3090 24,576 MiB，SM 8.6，驱动 595.91.07。独立前缀为 `/root/autodl-tmp/envs/lagovad-cu124`。
- 实测 Python 3.11.9、PyTorch 2.6.0+cu124、TorchVision 0.21.0+cu124、CUDA 12.4、cuDNN 9.1.0.70、Triton 3.2.0。
- Transformers 4.56.0、Lightning 2.3.3、TorchMetrics 1.4.0.post0、Decord 0.6.0、FFmpeg 与 FFprobe 4.3、NumPy 1.26.4、SciPy 1.14.0。完整依赖版本保存在云端 `21-pip-freeze.txt`。
- 本地 CPU 和 Intel Arc 140T 的既有记录见 [实验日志](EXPERIMENT_LOG.md) 和 [XPU 报告](XPU_TEST.md)。

### 4. 实验设置

作者固定提交 `e2b93f859ff3077e8ce35e4ce7abae52dfe6a49b`，云端比赛脚本来自 `8273cec`。使用作者 `best.ckpt`、`config.yaml`、OpenAI CLIP ViT-B/16 JIT 和 HF CLIP 文本权重，11 个文件通过 SHA-256 校验。

执行 `python -m pip check`、`python -u cloud/preflight.py --load-models` 和云端运行目录中的 `smoke.py`。样本是既有的 2 秒合成灰色视频，320×180、24 FPS、48 帧。种子 7，从零基第 4 帧起每 8 帧采样，缩放到 224×224。CLIP 特征为 FP16，按作者 eval 转成 FP32 后送入 LaGoVAD，以 UCF 默认类别的作者 verbalizer 作文本输入，读取 `cls_bin_logits.sigmoid()`。没有真实标签。

### 5. 实验结果

- `pip check` 输出 `No broken requirements found.`。官方预检加载 CLIP 和 LaGoVAD 到 CUDA，峰值分配 666.98 MiB。checkpoint 88 个键，196 个 CLIP 文本参数键由单独的原版权重补齐，意外键为 0。
- 合成视频抽取 6 帧并在 `cuda:0` 推理，编号为 4、12、20、28、36、44，时间戳与 24 FPS 帧号对应。特征 `[6,512]`、异常分数 `[1,6]`、类别相似度 `[1,6,14]` 均为有限值。6 个异常分数均为 0.0676774234。
- 单次冷启动测量，模型加载 2.635605 秒，解码 0.017878 秒，CLIP 前向 0.433414 秒，LaGoVAD 前向 0.241956 秒，除模型加载外的整段处理 0.741028 秒。Torch 显存峰值分配 691.752 MiB、保留 710.0 MiB。解码和预处理沿用作者的 CPU 路径，模型参数和两个分数分支都在 CUDA。
- 此测试验证环境、数据流和输出正常。灰色视频分数不衡量识别质量，ROC-AUC、AP 和 IoU-mF1 均未测。UCF-Crime 视频未下载。

### 6. 问题与分析

第一次 pip 安装在 cuBLAS 下载阶段达到 13 分钟上限。续装用南京大学镜像的固定链接，核对了 PyTorch、TorchVision 及 14 个 NVIDIA／Triton wheel 的官方哈希，并复用了原缓存。Decord 的发布 wheel 内部标签与文件名冲突，且 `top_level.txt` 原记录哈希有误。校验原始 wheel 的 PyPI 整包哈希、检查原生库并实测解码后，修正 `WHEEL` 与 `RECORD`，其余文件逐字节一致。 [命令、日志与指标](AUTODL_SSH_STATUS.md)

### 7. 下一步建议

下一轮先选择明确可用于私有云的短视频，检查真实视频的帧对齐、异常分数和显存。优先用 40 段比赛开发集建立对照，UCF-Crime 妥善核实云上数据使用条件后再做固定样本预检。

### 8. Git 信息

比赛仓库 `Sariel74/C-track-LaGoVAD`，分支 `main`，本轮文档工作起点 `e7d43c2`。云端作者仓库保持固定的 detached HEAD，跟踪文件检查干净。提交范围为脱敏 Markdown。日志和结果仍可从现有云端数据盘读取。

## 历史记录

### AutoDL SSH 当前状态

终端握手通过，用户已确认完成密码登录。当前交互会话未启用复用，已收到基础环境检查输出。VS Code 曾在下载服务器组件时重置。尚无云端推理结果。小规模试跑包装已补充逐块异常分数日志，代码提交为 2fd17b9。 [连接排查](AUTODL_SSH_STATUS.md)

### AutoDL 云端实测

2026-11-25（北京时间）用户从已认证 SSH 会话返回实测：NVIDIA GeForce RTX 3090，24,576 MiB 显存，截屏时使用 1 MiB。驱动为 595.91.07，nvidia-smi 标注驱动支持 CUDA 13.2。基础镜像 Python 3.12.3、torch 2.5.1+cu124，torch.version.cuda=12.4，torch.cuda.is_available()=True。nproc 为 14，系统盘与数据盘分别约 30 GiB、50 GiB 可用。free -h 显示总量 755 GiB，不能据此确认容器可用配额，实例约定为 90 GB。数据盘列出的可见目录为空。

独立环境安装、权重加载及下载测速仍待执行。本次未跑视频。
