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

## 额外对照：用相同特征直接运行 CLIP

Avenue 使用同一个 ViT-B/16、同一批已校验的 1,913 个视觉特征、同一条异常查询与正常描述、同一帧映射和原标签。直接对标准化图像和文本嵌入计算余弦相似度，不再调用 LaGoVAD。没有再次解码、选阈值或调提示。这个对照是在看过第一轮 Avenue 结果后加入的，因此属于探索性结果，需用独立来源验证。

| 方法 | 21 段帧级 ROC-AUC | AP | 单视频宏 AUC |
| --- | ---: | ---: | ---: |
| LaGoVAD 原类别头 | 0.4906 | 0.2669 | 0.5796 |
| LaGoVAD 开放查询二分类头 | 0.4802 | 0.2612 | 0.5783 |
| CLIP 单异常描述余弦相似度 | **0.6245** | **0.4306** | **0.6650** |
| CLIP 异常相似度减正常相似度 | 0.5419 | 0.3825 | 0.5926 |

纯 CLIP 单异常余弦相似度比原类别头高 13.39 个百分点，比开放查询头高 14.43 个百分点，使用同一特征说明差距至少涉及特征后的打分流程。CLIP 文本编码、时序建模和异常检测头在这项对照中同时不同，不能将差距单独归因于某一个模块。正常文本减法对 CLIP 的提升也没有跨数据成立。靠高分阈值定位区间的有效性尚未测得。

进一步把 Avenue 的所有阳性-阴性帧对按是否同视频分解，94.92% 来自不同视频。LaGoVAD 开放查询分支，同视频的帧对加权 AUC 为 0.5307，跨视频为 0.4775。原类别头分别为 0.5324、0.4884。异常减正常相似度分别为 0.6086、0.4718。汇总 AUC 主要由跨视频排序决定，这比直接比较宏平均和汇总 AUC 更能定位待核验的现象。

## 独立正常视频对照：UR Fall Detection

使用发布方 UR Fall Detection 的前四个 `adl-01..04` 和 `fall-01..04` 的 cam0 RGB 序列。作者许可为 CC BY-NC-SA 4.0，供非商业学术使用。只保留私有副本和分数摘要。数据来源 Kwolek 与 Kepski，论文发表于 Computer Methods and Programs in Biomedicine，117(3)，2014，489–501。 [发布页、数据和许可](https://fenix.ur.edu.pl/mkepski/ds/uf.html)

按原序号把 RGB PNG 序列封装为 30 FPS MPEG-4，30 FPS 是统一的容器设置。仍按作者第 4 帧起每 8 帧、224×224 输入提特征。原作者的序列级 fall/ADL 标签用于评估，视频得分预先固定为采样分数最大值。没有使用真实时间戳定位跌倒，也没有赋予全段帧级阳性。固定英文查询为 `An unusual activity is happening in the room.`、`A person suddenly falls onto the floor.` 和 `A person performs ordinary daily activities indoors.`。

| 序列 | 类别 | 原帧 | 抽样 | LaGoVAD 类别头 | LaGoVAD 通用异常 | LaGoVAD 跌倒文本 | CLIP 跌倒减日常 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| adl-01 | 日常 | 150 | 19 | 0.00432 | 0.01062 | 0.00704 | 0.00608 |
| adl-02 | 日常 | 180 | 22 | 0.00474 | 0.01249 | 0.00788 | 0.00461 |
| adl-03 | 日常 | 180 | 22 | 0.00421 | 0.01052 | 0.00687 | -0.00841 |
| adl-04 | 日常 | 150 | 19 | 0.00479 | 0.01203 | 0.00791 | 0.00364 |
| fall-01 | 跌倒 | 160 | 20 | 0.04270 | 0.13709 | 0.04164 | 0.02816 |
| fall-02 | 跌倒 | 110 | 14 | 0.01490 | 0.06682 | 0.02413 | 0.01362 |
| fall-03 | 跌倒 | 215 | 27 | 0.02445 | 0.08961 | 0.03225 | 0.03231 |
| fall-04 | 跌倒 | 96 | 12 | 0.03735 | 0.15486 | 0.04602 | 0.02099 |

8 段合计 1,241 真帧、155 个采样点，六种方法的**视频级** ROC-AUC 和 AP 均为 1.0000，只有 16 对正负视频可比较。原类别分支、泛异常、具体跌倒与纯 CLIP 均达到上限，这批样本无法区分模型优劣，也没有提供异常定位证据。CLIP 前向累计 7.479 秒，峰值已分配显存 763.458 MiB，端到端 26 秒。两个实验共用现有环境和权重，所有分数通过有限值检查。Avenue 双前向分支的 LaGoVAD 运行累计 1.270 秒。

## 复核顺序和费用

当前先把纯 CLIP 单异常描述作为廉价的比赛对照，原权重 LaGoVAD 同时保留。VadCLIP 暂作为固定类别备选。新比赛数据按来源或摄像头预先分组，标注至少两类和异常时间区间，锁定一组留出。先对比帧级 ROC-AUC、AP、视频级误报率及区间 F1，再决定是否在开发组单独测试时序去碎片。对视频时长、FPS、镜头和动作类型分层。如只有公开视频数据，保持为公开数据迁移结果。

已有云端结果可直接复查，不需要推理重跑。以下是同一环境和已有权重下的复现命令。UR Fall 的 `UR_ARCHIVES` 中保留原压缩包内容，将 8 个发布包分别命名为 `adl-01.zip` 至 `adl-04.zip`，`fall-01.zip` 至 `fall-04.zip`。

```bash
python -u "$project/cloud/avenue_clip_control.py" "$NEW_RUN_DIR" "$NEW_CLIP_JSON"
python -u "$project/cloud/urfall_transfer.py" "$UR_ARCHIVES" "$NEW_UR_OUTPUT_DIR"
```

云端实验目录为 `/root/autodl-tmp/lagovad-real-20261126.unNspl/`。新增可复核记录 `05-urfall-download.log`、`06-urfall-download.log`、`07-urfall-eval.log`、`08-real-video-summary.log`、`09-avenue-clip-control.log`、`urfall-results/summary.json`、`avenue-clip-control.json`。UR Fall 首次下载上限为 42 MB，接收两项。另六项以 140 MB 的单文件硬上限及单次超时补齐，合计 524.23 MB。纯 CLIP 两次因云端实验脚本导入路径不完整退出，修正路径后 8 秒内完成，复用了全部图像缓存。运行结束时实验目录约 707 MiB，数据盘约 36 GiB 可用。从本轮首次云端检查到最后一次推理完成约 34 分钟，按观察到的 ¥1.48/小时估算 **约 ¥0.84**，不含本轮前的开机时间或后续空闲。现有实例保持运行，无新实例、扩容或额外收费服务。
