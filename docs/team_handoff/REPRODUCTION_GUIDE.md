# 队友工程运行指南

## 1. 检出代码和环境

在 [GitHub 实验分支](https://github.com/Sariel74/C-track-LaGoVAD/tree/exp/c-track-optimization-20261127) 检出 `exp/c-track-optimization-20261127`，用 PyCharm 打开克隆后的仓库根目录。在终端使用项目的虚拟环境解释器。下面的 `python` 指向该虚拟环境，PowerShell 可用 `.\.venv\Scripts\python.exe` 替代。

| 用途 | 已验证版本 | 说明 |
| --- | --- | --- |
| 当前比赛统一入口 | Windows，Python 3.14.7，PyTorch 2.15.0+cpu，Transformers 4.57.6，PyAV 19.0.2，NumPy 2.5.5，SciPy 1.18.1 | 入口显式使用 CPU；本机 CUDA 不可用。其他 Python／平台组合待单独验证。 [交付环境](../../final_delivery/README.md) |
| UCF 作者历史复现 | Linux，RTX 3090，Python 3.11.9，PyTorch 2.6.0+cu124，CUDA 12.4，Transformers 4.56.0，Lightning 2.3.3，Decord 0.6.0，FFmpeg 4.3 | 独立作者流程，参数以复现档案为准。 [环境与完整结果](../../reports/UCF_OFFICIAL_RESULTS.md) · [作者复现环境配置](../../cloud/environment.autodl.yaml) |

从 [交付 README](../../final_delivery/README.md) 的实际 CPU 依赖命令开始。PyCharm 里可先创建项目虚拟环境，再在该解释器运行这些命令。CPU 安装命令从对应索引解析可用版本，复跑时记录实际安装版本。根 [requirements.txt](../../requirements.txt) 包含历史脚本的 Decord、Matplotlib。Python 3.14 如遇 Decord 无适配轮子，先用下列 PyAV 路径。离线绘图另需 Matplotlib。

~~~powershell
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install "transformers==4.57.6" "lightning>=2.5,<3" torchmetrics einops PyYAML numpy scipy av Pillow tqdm
$env:PYTHONPATH="$PWD;$PWD/phase2;$PWD/phase3;$PWD/phase5;$PWD/phase45;$PWD/optimization"
python final_delivery/infer.py --help
~~~

## 2. 准备权重、视频和缓存

模型文件和数据从团队已有副本或清单发布方获取，准备好完整模型目录。保持各发布版本一致。用 PowerShell `Get-FileHash -Algorithm SHA256` 对照 [来源、路径和完整哈希](../../final_delivery/evidence/model_manifest.json)。

| 必需模型 | 程序要求的位置 | 核对内容 |
| --- | --- | --- |
| 作者 LaGoVAD | `upstream/ckpts/best.ckpt` 与 `upstream/ckpts/config.yaml` | 两个文件均对照清单。作者固定源提交见 [原版复现](../../reports/UCF_OFFICIAL_RESULTS.md) |
| HF CLIP ViT-B/16 | 仓库根目录的 `clip16/` | `pytorch_model.bin` 与同发布版本的配置、分词文件；和作者 UCF 流程的 JIT 变体对应不同文件 |
| X-CLIP B/32 | 仓库外模型目录，传作 `$XCLIP` | `model.safetensors`、处理器、配置和分词资源 |
| SigLIP 2 B/16-224 | 仓库外模型目录，传作 `$SIGLIP2` | `model.safetensors`、处理器、配置和分词资源 |

独立运行单视频只需要视频和以上四套文件。已归档的指标和图表可直接阅读。需要重放公开数据实验时，先确认数据使用权限并按清单 `file` 字段恢复媒体根目录。

| 数据／产物 | 路径和要求 |
| --- | --- |
| Avenue | `data_external/avenue/Avenue Dataset/training_videos/`、`data_external/avenue/Avenue Dataset/testing_videos/`，标注在 `data_external/avenue/ground_truth_demo/testing_label_mask/`。Avenue 小样本以 [真实文件与区间清单](../../phase4/evidence/avenue.json) 为准。 |
| UR Fall | 本地媒体根目录由 `$URFALL_MEDIA` 指定。需 RGB cam0 转换视频和原姿态 CSV，按 [样本文件及 SHA-256](../../reports/evidence/phase3-final-manifest.json) 核对；[数据说明](../../reports/DATASET_MANIFEST.md) 记录生成和排除规则。 |
| ComplexVAD | 本地媒体根目录由 `$COMPLEX_MEDIA` 指定。沿用 [视频、查询、来源和时间标注](../../reports/evidence/phase2-complex-manifest.json)，准备位置按 [源数据说明](../../phase2/README.md)。 |
| 曲线、候选和缓存 | 仓库内保存结果 JSON／JSONL、图表与清单；前期特征缓存与下载媒体放仓库外或已忽略目录。缓存变量与恢复步骤见 [最终对照](../../final_delivery/README.md) 与 [优化回放](../../optimization/README.md)。共享盘具体目录待团队确认。 |
| 作者 UCF | 独立目录、官方清单和 Range 记录见 [正式复现记录](../../reports/UCF_OFFICIAL_RESULTS.md)。单视频比赛入口无需 UCF 数据。 |

## 3. 跑中文或英文查询

从仓库根目录执行。将 `$VIDEO` 指向本地视频，`$XCLIP` 和 `$SIGLIP2` 指向完整权重目录，`$OUT` 指向尚不存在的输出目录。路径带空格时保留引号。

~~~powershell
python final_delivery/infer.py "$VIDEO" "$XCLIP" "$SIGLIP2" "$OUT" --query "检测有人跌倒在地并且没有立刻起身" --category "摔倒"
~~~

换英文只需改 `--query`，例如 `"A person falls down and does not get up immediately."`。省略 `--category` 时类别字段使用原查询。实际默认是 `--strategy frozen --mode raw`；种子 7、8 CPU 线程，从零基第 4 帧起每隔 8 帧，X-CLIP 用八帧近邻。调整 CPU 线程用 `--threads`。帧级分数以采样中心之间的中点映射回原帧。

- **默认锁定。** `score_source=fusion_temporal`，使用 `selected_hysteresis` 条件，最终高阈值 `0.4602560777474721`；低阈值为高阈值减 `0.35 × 本视频帧分数标准差`。最短 7 帧、连接最多 5 帧的内部缺口。复跑直接读取锁文件。 [第五阶段锁](../../phase5/evidence/lock.json) · [交付锁](../../final_delivery/evidence/lock.json) · [区间逻辑](../../phase2/competition_metrics.py) · [解码默认值](../../phase2/fit_compare.py)
- **翻译。** 需要时追加 `--mode direct --translator "$MARIAN"`；也可把模式改为 `normalized` 或 `dual`。本地 Marian 目录与 SentencePiece 依赖见 [可选设置](../../optimization/README.md)。双路合并原句与规范后英译，程序在 `prompts` 中返回实际文本，建议先核对含义。
- **更换融合策略。** `--strategy weighted` 直接使用正常参照重打分。`rerank`、`cascade`、`final_union` 需要 QD-DETR 和 UniVTG 权重、共享 CLIP B/32 和作者 `opt.json`。按 [第六阶段](../../phase6/README.md) 和 [最终交付](../../final_delivery/README.md) 增加 `phase6` 与指定 Lighthouse、UniVTG、OpenAI CLIP 源码到 `PYTHONPATH`。第三方提交和检查点见 [模型清单](../../final_delivery/evidence/model_manifest.json)。基础权重经过哈希检查，更换权重属于另开实验。
- **可选策略命令。** 下列命令使用上面准备的同一基础环境，额外变量为已校验的单个权重或配置文件路径。

~~~powershell
python final_delivery/infer.py "$VIDEO" "$XCLIP" "$SIGLIP2" "$OUT" --query "检测有人跌倒" --strategy cascade --clip-b32 "$CLIP_B32" --qd "$QD" --uni "$UNI" --uni-config "$UNI_OPT"
~~~

## 4. 看输出或对照指标

- `result.json` 看 `found`、`events`、`prompts` 和 `models`。事件 `frames=[start,end)` 为零基半开，秒数以首帧为起点。`found=false` 时 `events=[]`。`confidence_type` 表明来源，置信分用于排序。可选模型运行时也会给出未过滤候选 `raw_proposals`。
- `scores.csv` 一行一原始帧，含 `frame`、`seconds`、`frozen`、`lagovad` 和 `anomaly_prior`，可选策略增加相应分数。`model_seconds`、`grounding_seconds` 与 `elapsed_seconds` 用于区分组件耗时和入口实测时间。
- 看最新 [原始指标](../../optimization/evidence/results.json)、[预测](../../optimization/evidence/predictions.jsonl)、[图表](../../optimization/evidence/comparison.png) 与 [真实视频入口验证](../../optimization/evidence/live.json)。文件中的 `cached_decision_seconds` 只测离线决策，端到端速度参考 `live.json` 和报告。
- 有前期缓存时，复跑按 [可执行回放命令](../../optimization/README.md) 先补普通活动参照，再跑 `optimization/replay_opt.py`。Avenue 的帧核对和可视化可照 [第四阶段半复核](../../phase45/README.md) 执行。保持旧归档输出，给新运行选新目录。

## 5. 常见错误

| 现象 | 处理 |
| --- | --- |
| `No module named extract_scores`、`system`、`optimize` 或 `ground` | 在仓库根确认 PyCharm 终端解释器，重新设置 `PYTHONPATH`。外部定位器额外加入 `phase6` 和对应第三方目录。 |
| `Unexpected … weights`、权重文件找不到或处理器加载失败 | 确认传的是模型目录或规定文件，校验 SHA-256，同时检查配置、分词资源及格式。避免把作者 JIT 文件放入 HF CLIP 目录。 |
| `Translated modes need --translator` 或 SentencePiece 相关错误 | 原句模式可直接运行；翻译模式补齐 Marian 本地目录与 SentencePiece，对照实际 `prompts` 字段。 |
| `Choose a fresh output directory` | 选择尚不存在的输出目录，另保留旧结果。 |
| `Need five or more frames with finite monotonic timestamps` | 用可正常解码且至少五帧的视频，检查容器 FPS 和重复或缺失的 PTS。重新封装或转码时另存副本并核对标注对齐。 |
| 大分辨率长视频吃满内存 | 当前入口整段解码到内存。先按有记录的片段运行，人工核对原时间偏移。自动跨片拼接与比赛提交适配待验证。 |
| 输出区间为空或误报 | 检查文本含义、`scores.csv` 的采样点、时间轴、峰值和高阈值，按 [错例库](../../optimization/evidence/error_cases.json) 复核；用开发集验证改动。 |

原作者实验和比赛入口使用不同评估对象和依赖。团队复核 UCF 时参照 [官方运行脚本](../../cloud/run_ucf.sh) 和 [复现记录](../../reports/UCF_OFFICIAL_RESULTS.md)。比赛功能验收从 [下一步任务](NEXT_STEPS.md) 的 P0 开始。
