# LaGoVAD 真实视频验证与比赛基线

2026-11-26，Asia/Shanghai。实测环境为现有 AutoDL RTX 3090 24 GiB、Python 3.11.9、PyTorch 2.6.0+cu124、CUDA 12.4、cuDNN 9.1.0.70、Transformers 4.56.0、Lightning 2.3.3、TorchMetrics 1.4.0.post0、Decord 0.6.0、FFmpeg 4.3。沿用已通过 11 项 SHA-256 校验的权重和配置。

## 复现进度与数据使用

| 阶段 | 状态 | 可用证据 |
| --- | --- | --- |
| 合成视频冒烟 | 上一轮完成 | 6 个 CUDA 有限分数。无识别指标。 |
| 少量真实视频推理 | 完成 | Avenue 固定 01、04、08、15 四段，3,423 帧、627 阳性帧、427 个采样点。 |
| Avenue 完整官方测试划分 | 完成 | 21 段、15,324 帧、3,712 阳性帧、1,913 采样点。19 段同时有两类帧，2 段全为阳性帧。没有全正常的测试视频。 |
| UCF-Crime 官方测试集及论文复现 | 未运行 | 论文 Table 2 的 81.12% ROC-AUC 暂无可比实测。Avenue 和 UCF 的结果不可直接相减。 |

作者仓库和论文提供 UCF 数据来源、归一化时间标注与评估脚本。作者的 290 段清单与发布 ZIP 目录全部匹配，150 段正常、140 段异常。此前 Range 实测读到了目录索引，完整 ZIP 为 102,957,372,377 字节。清单对应约 7.84 GB 压缩视频、7.99 GB 解压视频。此前末尾 64 KiB 读速约 7 KB/s，不足以估出有效的批量吞吐量。发布者仓库的 SampleVideos 是 C3D 文本特征，无法代替原始帧和 CLIP ViT-B/16 特征。暂未找到由数据发布者提供的独立 290 段下载入口，也未确认原始视频用于第三方云端的条款。本轮没有下载 UCF 视频。取得合适的数据使用条件后，先用仓库内固定的 8 段清单验证小范围读取、文件 CRC、时长和分数，再以实测速度估算 290 段。 [论文 Table 2](https://arxiv.org/html/2503.13160v3#S6.T2) · [作者项目](https://github.com/Kamino666/LaGoVAD-PreVAD) · [UCF 官方发布页](https://www.crcv.ucf.edu/research/real-world-anomaly-detection-in-surveillance-videos/) · [数据作者仓库](https://github.com/WaqasSultani/AnomalyDetectionCVPR2018)

Avenue 使用发布者提供的测试视频和人工掩码，按学术用途在现有私有实例内处理。只传输了现有的测试资料和实验脚本，测试包约 175 MB。没使用 16 段训练视频，视频、标签和特征均留在实验存储。 [CUHK Avenue 发布页](https://www.cse.cuhk.edu.hk/leojia/projects/detectabnormal/dataset.html)

## 官方协议和 Avenue 对照

固定作者提交 `e2b93f859ff3077e8ce35e4ce7abae52dfe6a49b`，沿用原模型、配置、作者 VideoLoader 和 OpenAI CLIP JIT ViT-B/16。种子 7，从零基第 4 帧开始每 8 帧取一帧，直接缩放 224×224，使用作者归一化，特征提取 batch 256。CLIP 特征在 CUDA 上提取并以 FP16 缓存，送入 LaGoVAD 前转为 FP32，按每 512 个时间步切成不重叠的块。UCF 官方评估使用 UCF 类别 verbalizer、`cls_bin_logits.sigmoid()`、归一化标注按特征步取整，再汇总计算 TorchMetrics ROC-AUC 和 AP。AP 是 average precision，报告中没有另外计算梯形积分 PR-AUC。 [固定提交的评估代码](https://github.com/Kamino666/LaGoVAD-PreVAD/blob/e2b93f859ff3077e8ce35e4ce7abae52dfe6a49b/src/full_length_eval.py)

Avenue 的人工掩码按原帧判断是否存在阳性像素。逐段核对解码帧数与标签数和时间戳单调性，采样分数映射到最近原帧，中点归后一个采样格。表内汇总指标使用所有原始帧。单视频宏平均只纳入两类帧都出现的 19 段，逐段结果保留在 JSON。评估是 Avenue 上的迁移诊断，使用同一权重和作者推理组件。Avenue 发布者的空间定位评分是另外的任务。

冻结查询为 `Unusual activity on a campus walkway, such as running, walking in the wrong direction, or throwing an object.`。另用 `People are walking normally along a campus walkway.` 做正常提示对照。文本、平滑窗口和计分方法在运行前固定。没有用任何测试标签选阈值、训练模型或选择要部署的变体。

| 方式 | 4 段 ROC-AUC | 21 段 ROC-AUC | 21 段 AP | 单视频宏平均 ROC-AUC |
| --- | ---: | ---: | ---: | ---: |
| 原权重 UCF 类别二分类头 | 0.3683 | 0.4906 | 0.2669 | 0.5796 |
| 开放查询二分类头 | 0.3456 | 0.4802 | 0.2612 | 0.5783 |
| 异常描述相似度 | — | 0.3958 | 0.2322 | 0.4614 |
| 异常相似度减正常相似度 | 0.7055 | 0.4787 | 0.2368 | 0.5956 |
| 开放查询三步均值 | — | 0.4790 | 0.2600 | 0.5727 |

固定 4 段上，原 UCF 类别头 AP 为 0.1427，开放查询头 AP 为 0.1376，减正常描述 AP 为 0.2938。破折号表示未在本表摘录，原始指标保存在 pilot.json。从 4 段扩大到 21 段复用了 4 段的缓存。全部 21 段为 25 FPS，各分支输出均通过有限值检查。21 段的累计解码时间 12.689 秒，CLIP GPU 前向累计 15.226 秒，两项包含预检四段的缓存计时。Torch 峰值已分配显存 1,446.473 MiB。预处理包含作者原有 CPU 解码，CLIP 和 LaGoVAD 在 CUDA 上执行。

## 对比赛效果的诊断

- 开放查询头在正常帧和阳性帧的均分分别为 0.007857 和 0.008889。视频均分的标准差 0.007854，明显高于两类帧均值差 0.001032。单视频宏平均高于混合汇总，也支持跨视频分数偏移值得检验。该比较尚不能隔离相机、动作语义和视频长度的影响。
- 历史 Avenue ROC-AUC 约 0.507，历史 ShanghaiTech 通用查询汇总约 0.470。完整 Avenue 上沿用作者预处理、CLIP 和 CUDA 后，原类别头仍接近随机排序。旧适配和硬件差异无法解释全部低分，数据分布、查询语义和跨视频校准都是可能因素。是否在 UCF 官方任务本身下降仍未测得。
- 减正常描述在预检四段上表现较高，扩大到 21 段后，汇总 AUC 和 AP 都低于原类别头。三步均值也没有改善开放查询汇总。保留这些结果，暂不据此选择比赛模型或继续重复这两项。
- 项目中的 40+75 仅为历史归档口径。当前本机仓库、相关项目目录和云端比赛目录未找到与之对应的可核验原视频、`queries.txt`、`groundtruth.txt` 和来源分组清单。归档 F1 能证明曾有记录，无法确认该数据为官方划分或重新评估。历史 0–16 轮中第 9 轮区间去碎片的误报减少值得复核，第 7 轮校准和第 11–13 轮手调分支权重没有稳定获益。历史上报告过多轮测试成绩，同时改过多项参数，也限制了因果归因和独立测试资格。 [历史版本审查](COMPETITION_BASELINE.md)

## 当前可交付基线与候选

保留冻结的 LaGoVAD 原权重作为可运行的参照。目前没有可靠的比赛数据支持认定一个最佳模型。下一次优先用独立来源、含明确正常与异常且有人工区间标签的小批量视频，按来源和摄像头分组隔离，在同一缓存、同一标签对齐下对比原类别头、开放查询头与不需要新权重的 CLIP 文本对照。按长度、FPS 和异常类型分层报告，保留独立留出集。确认稳健差异后，才在开发组测试一个时序去碎片或分数校准方案。

VadCLIP 是固定异常类别任务的替代候选，作者发布了源码和权重，论文报告 UCF-Crime 88.02% AUC。该成绩处于 VadCLIP 自己的监督条件，无法直接与开放世界的 LaGoVAD 81.12% 比较。目前没有在本项目实跑 VadCLIP。 [VadCLIP 官方仓库](https://github.com/nwpu-zxr/VadCLIP) · [AAAI 论文](https://ojs.aaai.org/index.php/AAAI/article/view/28423)

## 队友复核与运行

1. 保留作者仓库和比赛仓库分开，在比赛仓库切换到 `exp/real-video-20261126`。准备发布者提供的 Avenue 视频和掩码，保留下面的目录名，然后使用已有 RTX 3090 环境和权重。
2. 先执行四段预检，检查 `pilot.json`，再去掉 `--pilot` 运行全测试划分。输出目录与此前实验隔离，原视频、标签、配置和缓存的哈希变化时会中断。
3. 把实际比赛素材按 `video_id、原始来源、许可、来源或摄像头分组、FPS、帧数、是否含目标、区间起止及编号约定、标注人` 整理。全段正常视频也显式标注。先验证一个分组留出，再合入正式诊断。

```bash
base=/root/autodl-tmp
project=$base/C-track-LaGoVAD
export LAGOVAD_OFFICIAL_ROOT="$base/LaGoVAD-official-reproduction"
export PATH="$base/envs/lagovad-cu124/bin:$PATH"
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 MPLBACKEND=Agg PYTHONPATH="$project/cloud"
# AVE_ROOT 包含 Avenue Dataset/testing_videos 和 ground_truth_demo/testing_label_mask
python -u "$project/cloud/avenue_transfer.py" "$AVE_ROOT" "$NEW_RUN_DIR" --pilot
python -u "$project/cloud/avenue_transfer.py" "$AVE_ROOT" "$NEW_RUN_DIR"
```

本轮私有数据盘目录记录 `01-inventory.log`、`02-avenue-pilot.log`、`03-avenue-all.log`、`04-avenue-summary.log`，以及 `avenue-results/{pilot,complete}.json` 和每段视频的分数、时间戳、特征及耗时。本次费用估算按观察到的 ¥1.48/小时计算，实际账单以 AutoDL 为准。沿用了已开实例，没有购买服务或下载 UCF 完整数据。
