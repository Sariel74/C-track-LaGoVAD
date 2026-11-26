# C-track-LaGoVAD 最新交接

更新于 2026-11-26，Asia/Shanghai。

### 1. 本次任务

完成作者 UCF-Crime 全部 290 段的正式评估，独立重算作者指标，完成 KTH 的跨数据集动作定位与文本对照。完成 X-CLIP 同视频对照和中心帧消融，核对 VadCLIP 官方名单及帧口径，增加比赛自建数据审计。

### 2. 修改的代码

UCF 分段下载、作者入口及审计位于 `cloud/stage_ucf_ranges.py`、`cloud/official_entry.py`、`cloud/run_ucf.sh`、`cloud/ucf_alignment.py`、`cloud/ucf_audit.py`，源提交 `794d1bb`。KTH 运行入口为 `kth_stage.py`、`kth_query_control.py` 和 `kth_xclip.py`，调用共享 `kth_query_metrics.py`。新增 `ucf_rank_diagnostic.py`、`audit_vadclip_split.py` 和 `audit_competition_split.py`，并记录核验摘要。独立作者工作树未变更。 [正式复现](UCF_OFFICIAL_RESULTS.md) [C 题对照](C_TRACK_MODEL_RESEARCH.md)

### 3. 实验环境

AutoDL RTX 3090 24,576 MiB，Python 3.11.9、Torch 2.6.0+cu124、CUDA 12.4、TorchVision 0.21.0+cu124、Transformers 4.56.0、Lightning 2.3.3、TorchMetrics 1.4.0.post0、Decord 0.6.0、FFmpeg 4.3。X-CLIP 本机 CPU 为 Python 3.14.7、Torch 2.15.0+cpu、TorchMetrics 1.9.0、Transformers 4.57.6、PyAV 19.0.2。保留之前 CPU、Intel XPU 和 RTX 部署记录。 [XPU 环境](XPU_TEST.md)

### 4. 实验设置

作者固定提交 `e2b93f859ff3077e8ce35e4ce7abae52dfe6a49b`，11 份配置和权重核对 SHA-256。UCF 290 段，150 正常、140 异常、156 个异常区间。第 4 帧起每 8 帧，224×224，batch 256，种子 7，512 步分块，作者 UCF verbalizer 与 `cls_bin_logits.sigmoid()`，按作者特征步标签聚合。KTH d1 原片 25 FPS，人员分组 24 开发／27 留出，沿用同帧采样与特征，比较 walking/running 的两条查询及 jogging 难负例，开发集锁定阈值。X-CLIP 同组同标注，固定发布模型、224×224、八帧窗口与相同中心帧重复对照，本机 8 线程、batch 2。 [设置、提示词与命令](C_TRACK_MODEL_RESEARCH.md)

### 5. 实验结果

- UCF 独立重算 ROC-AUC 80.834335%、AP 26.410607%，与作者程序输出的 0.8083 和 0.2641 一致。比论文 AUC 低 0.285665 个百分点。全程 290 段与采样时间戳完全对齐，未解决的视频失败数为 0。模型同步前向累计 7.95 秒，Torch 峰值分配 353.77 MiB，整条流程设备峰值 4,032 MiB。
- KTH 留出集 LaGoVAD 开放查询 ROC-AUC/AP 0.6056/0.3722，P/R/F1 0.3529/0.9167/0.5097，30/36 无目标查询误报。单帧 CLIP 为 0.4528/0.3733，区间 F1 0.5017，36/36 误报。竞争文本和三步均值未带来稳定提升。19.64 秒，Torch 峰值 1,062.94 MiB。
- UCF 同视频配对 AUC 0.6488，跨视频 0.8090。VadCLIP 290 段名单及二值标签完全重合，只有 58 个条目在同一位置，官方帧真值长度差异已记录。
- X-CLIP 八帧区间 F1 0.4746，重复中心帧为 0.5000。竞争文本版本分别为 0.5035、0.5017。四路无目标查询误报均 36/36。两轮 CPU 耗时 426.79 秒和 425.15 秒。
- 当前无可验证的电信杯正式成绩。VadCLIP 的权重和逐段特征长度待获得，暂无该模型实测指标。

### 6. 问题与分析

UCF 首轮一个大成员超出单请求限额，96 MB 连续区间恢复后通过 ZIP CRC32 和完整解码。同一 RTX 3090 上出现 UCF 稳定排序和 Avenue 近随机结果。把低分完全归于设备缺乏证据。公开测试的任务、数据分布、查询分支和帧口径仍须分别检验。旧 40+75 缺可核验原件，缺数据使正式比赛比较无法成立。已下载保存 UCF 完整分值和审计包；前一轮云端同源 CLIP 对照已提交运行，读取动作被电脑操作服务的额度检查拦截，结果待核验。最后核对时数据盘约 28 GiB 可用。此后没有发起新的付费实验。云端原视频与特征待完成对照后按运行目录清理。

### 7. 下一步建议

获取 VadCLIP 作者权重和逐视频特征长度后按视频 ID 对齐，在固定原帧标签上完成同协议对照。比赛用已有审计入口核验带无目标查询的实际标注开发集。以 LaGoVAD 开放查询为基线，优先按固定误报目标检验拒绝门控。KTH 阈值专用于 KTH。 [候选与评分协议](C_TRACK_MODEL_RESEARCH.md)

### 8. Git 信息

仓库 `Sariel74/C-track-LaGoVAD`，分支 `exp/real-video-20261126`。UCF 全量和初版 KTH 报告已推送 `6f311ebcfb02b022b084c147d9c1db2e14172652`；本轮更新的提交 SHA 以该分支推送回执为准。同步范围为源码、脱敏摘要与报告。

## 历史记录

### UCF 下载前核验

原始接续记录保留数据来源、三方名单、时间标注、许可确认和 Range 技术验证。 [预检档案](UCF_OFFICIAL_RESUME.md)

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
