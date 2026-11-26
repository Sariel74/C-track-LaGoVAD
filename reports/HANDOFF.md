# C-track-LaGoVAD 最新交接

更新于 2026-11-26，Asia/Shanghai。

### 1. 本次任务

恢复 LaGoVAD 官方 UCF-Crime 复现。完成发布 ZIP、290 段测试清单、标注、Range、AutoDL 磁盘及费用核验。第一阶段停在真实视频下载前。

### 2. 修改的代码

新增 [UCF 官方复现接续](UCF_OFFICIAL_RESUME.md)，更新实验日志、本文件和变更记录。沿用既有 `cloud/official_entry.py`、`cloud/run_ucf.sh` 和 11 文件校验表。源码、权重和环境保持原样。

### 3. 实验环境

AutoDL RTX 3090 24,576 MiB，Python 3.11.9、PyTorch 2.6.0+cu124、CUDA 12.4、Transformers 4.56.0、Lightning 2.3.3、TorchMetrics 1.4.0.post0、Decord 0.6.0 和 FFmpeg 4.3。数据盘剩余 38,075,625,472 字节，足够选择提取的测试视频工作集。沿用此前已验证的模型加载环境。

### 4. 实验设置

作者提交 `e2b93f859ff3077e8ce35e4ce7abae52dfe6a49b`、原权重和配置。作者 290 段测试集含 150 正常、140 异常。采样和评估锁定为作者每 8 帧从零基第 4 帧抽样、224×224、batch 256、种子 7、512 步分块、UCF verbalizer、`cls_bin_logits.sigmoid()` 与特征步 ROC-AUC 和 AP。命令和来源见 [接续报告](UCF_OFFICIAL_RESUME.md)。

### 5. 实验结果

三方名单和 156 个异常区间已核验。AutoDL 对 ZIP 实测 HTTP 206。本地用 Range 抽取 ZIP 内部名单并通过 CRC。选中 290 段的解压量 7.99 GB。UCF 真实推理、ROC-AUC、AP、论文差距和 VadCLIP 对照均待完成。

### 6. 问题与分析

发布说明和官方下载页未明确原视频可用于第三方私有云。按用户约束暂停视频下载。真实视频成员的传输和解码仍待预检。源站及命令的完整错误、修复与证据见 [接续报告](UCF_OFFICIAL_RESUME.md)。

### 7. 下一步建议

取得发布方许可或提供适用条款后，先读取最小的官方正常测试视频，核对 CRC、视频哈希、抽帧与 GPU 分数。成功后执行 10–20 段、完整 290 段，最后用同批视频进行 VadCLIP 对照。

### 8. Git 信息

私有仓库 `Sariel74/C-track-LaGoVAD`，基于 `29ab8372a35a8dd8e859b09b2d07fd9556a5af34` 的 `exp/real-video-20261126` 分支。当前阶段只提交脱敏 Markdown。报告提交 SHA 与同步状态以推送回执为准。

## 历史记录

### 上一轮 · 真实视频迁移诊断

### 1. 本次任务

在已部署的 AutoDL RTX 3090 上完成四段真实视频预检，并跑完 CUHK Avenue 的 21 段官方测试划分，还完成 UR Fall 8 段正常与跌倒预检及 Avenue 纯 CLIP 缓存对照。核查 UCF-Crime 使用条件和比赛历史数据来源。没有重跑合成验证或重新安装环境。

### 2. 修改的代码

新增 [Avenue 迁移诊断脚本](../cloud/avenue_transfer.py) 、[UR Fall 预检](../cloud/urfall_transfer.py)、[纯 CLIP 对照](../cloud/avenue_clip_control.py) 和 [真实视频报告](REAL_VIDEO_EVALUATION.md)，更新 [实验日志](EXPERIMENT_LOG.md)、[变更记录](CHANGELOG.md) 和本文件。新入口调用作者的原模型与已有加载器，没有修改作者或比赛模型结构、权重和既有实验结果。

### 3. 实验环境

AutoDL RTX 3090 24,576 MiB、驱动 595.91.07、Python 3.11.9、PyTorch 2.6.0+cu124、CUDA 12.4、cuDNN 9.1.0.70、Transformers 4.56.0、Lightning 2.3.3、TorchMetrics 1.4.0.post0、Decord 0.6.0、FFmpeg 4.3、NumPy 1.26.4、SciPy 1.14.0。CPU 和 Intel Arc 140T 历史见原有日志及 [XPU 报告](XPU_TEST.md)。

### 4. 实验设置

作者提交 `e2b93f859ff3077e8ce35e4ce7abae52dfe6a49b`，沿用官方 `best.ckpt`、`config.yaml` 与 CLIP ViT-B/16 权重。四段预检后覆盖 21 段，25 FPS，从零基第 4 帧起每 8 帧抽样，224×224、batch 256、种子 7、512 时间步。UR Fall 固定四段 ADL 和四段跌倒，按序列最大值评估。Avenue 纯 CLIP 对照复用同一批特征与帧标注。文本、帧映射和命令见 [真实视频报告](REAL_VIDEO_EVALUATION.md)。

### 5. 实验结果

全测试划分 15,324 帧，3,712 阳性帧，1,913 采样步。原权重 UCF 类别分支帧级 ROC-AUC 0.4906、AP 0.2669；开放查询分支为 0.4802、0.2612。后者单视频宏 AUC 0.5783。异常减正常相似度的四段 AUC 0.7055，全划分 0.4787。三步平滑没有提高开放查询结果。CUDA 峰值已分配显存 1,446.473 MiB。纯 CLIP 单异常描述的 Avenue 帧级 ROC-AUC/AP 为 0.6245/0.4306，正常描述对照减法为 0.5419/0.3825。UR Fall 八段的六种方法视频级 AUC/AP 均为 1.0000。未测比赛区间 F1、正式 UCF AUC 或论文差距。

### 6. 问题与分析

Avenue 的 94.92% 正负帧对跨视频，开放查询头的同视频和跨视频帧对加权 AUC 分别为 0.5307、0.4775。当前无法分离文本编码、时序模型与检测头的影响。Avenue 的原始测试划分没有全正常视频。UCF-Crime 官方发布包与作者 290 段清单匹配，第三方云端使用条件及批量 Range 下载吞吐仍未确认。历史 40+75 归档缺少当前可核验素材与标签，不作为官方划分。

### 7. 下一步建议

恢复或整理小批量有来源和明确正常、异常标签的比赛自建数据，按来源分组并留出复核，再以同一批 CLIP 特征做纯 CLIP 单异常相似度与两路 LaGoVAD 的分组留出对照。取得 UCF 使用条件后，先测固定 8 段。VadCLIP 保留为固定类别备选，尚无同条件结果。

### 8. Git 信息

比赛仓库 `Sariel74/C-track-LaGoVAD`，本轮从 `main` 的 `c5c23b5` 开始，使用分支 `exp/real-video-20261126` 发布脚本和文档。Avenue 初版已验证推送 `13ea6afc94056679bb1ac864f42993e69e31813e`。追加对照代码提交 `49c3e642b36e8a1fcabdacee86e2bb08b5bccf76`，最终报告 SHA 以分支提交及本轮推送回执为准。视频、权重、缓存、账户或 SSH 资料均留在各自存储。

## 历史记录

### 上一轮 · RTX 3090 部署与合成视频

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
