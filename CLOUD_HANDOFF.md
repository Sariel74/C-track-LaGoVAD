# LaGoVAD AutoDL 交接

实际实例硬件已通过 SSH 与 JupyterLab 终端核验。GPU 为 **RTX 3090 24 GB（Ampere，SM 8.6）**，14 vCPU、90 GB 内存、30 GB 系统盘和免费 50 GB 数据盘。镜像为 PyTorch 2.5.1、Python 3.12、CUDA 12.4。此配置替代历史诊断文档中的 RTX 4090 计划。

## 环境结论

3090 支持 CUDA 12.4。镜像可用于确认 NVIDIA 驱动、GPU、磁盘和基本 CUDA 运算。Transformers 4.56.0 对公开 CLIP 的 `.bin` 加载要求 PyTorch ≥2.6，因此预装 2.5.1 无法直接运行这条权重加载路径。保留基础镜像，在数据盘配置以下独立环境。 [NVIDIA GPU 架构](https://developer.nvidia.com/cuda/gpus) · [Transformers 加载要求](https://raw.githubusercontent.com/huggingface/transformers/v4.56.0/src/transformers/utils/import_utils.py)

| 环节 | 作者固定提交 | AutoDL 独立环境 |
|---|---|---|
| Python | 3.11.9 | 3.11.9 |
| PyTorch / TorchVision | 2.4.0 / 0.19.0，CUDA 12.4 | 2.6.0+cu124 / 0.21.0+cu124 |
| Transformers / Lightning | 4.56.0 / 2.3.3 | 同作者 |
| TorchMetrics / Decord | 1.4.0.post0 / 0.6.0 | 同作者 |
| FFmpeg / FFprobe | FFmpeg 4.3，构建 `hf484d3e_0` | 同作者构建 |
| CLIP 与模型 | OpenAI ViT-B/16 和作者发布 `best.ckpt` | 同款原始文件，启动前校验 SHA-256 |

作者 `environment.yaml` 包含训练、Notebook 和 FlashAttention 等依赖。本流程只装推理需要的包。部署包装使用本地 HF 权重和分词器，并适配 Transformers 4.56 已移除的 CLIPEncoder 参数。未修改作者模型结构、权重或评估算法。不同 PyTorch 内核的数值一致性仍待 CUDA 实测。 [作者原环境](https://github.com/Kamino666/LaGoVAD-PreVAD/blob/e2b93f859ff3077e8ce35e4ce7abae52dfe6a49b/environment.yaml) · [PyTorch 2.6 CUDA 轮子](https://pytorch.org/get-started/previous-versions/#v260)

## 源码与目录

- 比赛私有仓库为 `Sariel74/C-track-LaGoVAD`，默认分支 `main`。外层 `infer.py`、`lago.py`、`encoder.py`、`benchmark.py`、`data.py`、`metrics.py` 是比赛适配和评价入口，`RUN.md` 与根目录 `requirements.txt` 原属比赛工作流。
- 比赛仓库的 `upstream/` 中 51 个 Git 文件对象与作者固定提交一致。正式 UCF 流程从独立作者仓库执行 `tools/extract_feat_clip.py` 和 `src/full_length_eval.py`，由比赛仓库的 `cloud/` 启动。作者 `src/end2end_inference.py` 是单视频演示入口。

| 云端内容 | 路径 |
|---|---|
| 比赛仓库及共享脚本 | `/root/autodl-tmp/C-track-LaGoVAD` |
| 独立官方仓库 | `/root/autodl-tmp/LaGoVAD-official-reproduction` |
| 官方权重、配置及 CLIP | 独立官方仓库 `ckpts/`，本次经私有 JupyterLab 上传并校验 |
| 独立环境、包缓存与 HF 缓存 | `/root/autodl-tmp/envs/lagovad-cu124`、`/root/autodl-tmp/cache/` |
| 私有数据与结果 | `/root/autodl-tmp/datasets/`、`/root/autodl-tmp/lagovad-runs/` |

50 GB 数据盘适合先做环境、权重、预检和仅测试视频工作集，实际容量以安装后 `df -h` 为准。UCF-Crime 290 段约 8 GB，整包约 103 GB，默认数据盘装不下整包。正式复制数据前确认来源及云端许可。视频、数据、模型、缓存、虚拟环境和登录材料留在 Git 之外。

## 当前部署状态

CUDA 独立运行环境已安装并通过 `pip check`。作者 LaGoVAD 与 CLIP 权重完整加载到 RTX 3090。合成视频 48 帧抽取 6 帧，六个分数均有限。LaGoVAD 前向 0.242 秒，显存峰值分配 691.8 MiB。本次保持原实例运行。 [连接、安装与实测](reports/AUTODL_SSH_STATUS.md)

运行记录保存在 `/root/autodl-tmp/lagovad-3090-resume-20261126.RB96fi/`。首次下载超时后以校验过的软件源续装。Decord 0.6.0 的本地 wheel 仅修正了包装标签和校验清单。UCF-Crime 290 段官方评估和归档均已完成，ROC-AUC 80.8343%、AP 26.4106%。本地和私有 GitHub 均有核验摘要。后续云端复查受电脑操作服务额度拦截，原视频和特征清理待确认。 [正式评估与证据](reports/UCF_OFFICIAL_RESULTS.md) [最新交接](reports/HANDOFF.md) · [部署步骤](docs/cloud/CLOUD_SETUP.md)
