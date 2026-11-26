# C 题模型对照与跨场景验证

2026-11-26，Asia/Shanghai。UCF-Crime 官方评估已经完成。LaGoVAD 获得 ROC-AUC 80.8343%、AP 26.4106%，距论文 81.12% 差 0.2857 个百分点。原模型在官方条件下能提供有区分度的异常排序。后续测试把异常排序和按自然语言定位行为分开计分。 [UCF 官方复现](UCF_OFFICIAL_RESULTS.md)

## 同源帧特征的动作查询实验

用 KTH 原始 d1 场景的 walking、jogging、running 视频做可重复的查询匹配验证。每个视频分别输入 walking 和 running 两条查询，jogging 同时是两条查询的难负例。测试目标是找出查询指定行为的时间段。场景中所有动作都是普通活动，因此这是 C 题时序查询能力的代理测试。原发布站提供视频与起止标注，使用范围为本次非商业研究。 [KTH 数据](https://www.csc.kth.se/cvap/actions/) [发布帧标注及原始划分](https://www.csc.kth.se/cvap/actions/00sequences.txt)

- 保留 KTH 的人员划分。开发用原验证组 8 人、24 段。留出用原测试组 9 人、27 段。只用开发组选择阈值与候选；没有拟合模型。51 段均来自发布 ZIP，校验 HTTP 206、字节数、成员 CRC32 和媒体 SHA-256，共 98,246,656 字节。
- 原片 25 FPS，验证并解码 22,527 帧。使用作者 CLIP ViT-B/16，每 8 帧从零基第 4 帧取一帧、直接缩放 224×224、官方归一化、batch 上限 256，共 2,812 个特征步。原 1 基闭区间转换为 0 基半开区间，未标注帧屏蔽。11,820 已知原帧用于两条查询，以采样中点映射回帧。
- 三个定型描述为 “A person is walking at an ordinary pace.”、“A person is jogging at a moderate pace.” 和 “A person is running quickly.”。依次比较 CLIP 单帧余弦、作者开放查询头 `cap_bin_logits.sigmoid()`、CLIP 目标减最强竞争描述、三步均值，以及最后两项组合。LaGoVAD 按原来 512 步分块。
- 开发阈值候选是每路分值的 41 个等分位点加全拒绝。按区间 micro F1、Precision 和更高阈值依次定值。区间 IoU 阈值 0.5，按 IoU 贪心一对一匹配。选择开发 F1 最好的方法后，以同一阈值报告留出数据。表内 AUC/AP 汇总已知原帧，并非 UCF 的特征步指标。
- RTX 3090，Python 3.11.9，Torch 2.6.0+cu124，Transformers 4.56.0，Decord 0.6.0。19.64 秒包含模型加载及 51 段推理和计分，主阶段已分配显存峰值 1,062.94 MiB。逐段解码累计 1.76 秒，CLIP 前向累计 9.99 秒，五路计分累计 1.44 秒。媒体下载与启动耗时另计。

| 方法 | 开发 F1 | 留出 ROC-AUC | 留出 AP | 留出 Precision | 留出 Recall | 留出区间 F1 | 无目标查询误报 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 单帧 CLIP | 0.5000 | 0.4528 | 0.3733 | 0.3349 | 1.0000 | 0.5017 | 36/36 |
| 原版 LaGoVAD 开放查询头 | 0.5081 | 0.6056 | 0.3722 | 0.3529 | 0.9167 | 0.5097 | 30/36 |
| CLIP 减最强竞争描述 | 0.5000 | 0.4782 | 0.3340 | 0.3288 | 1.0000 | 0.4948 | 36/36 |
| CLIP 三步均值 | 0.5000 | 0.4536 | 0.3564 | 0.3364 | 1.0000 | 0.5035 | 36/36 |
| CLIP 竞争描述与三步均值 | 0.5000 | 0.5007 | 0.3441 | 0.3243 | 1.0000 | 0.4898 | 36/36 |

原版 LaGoVAD 是这次开发组规则选中的候选，阈值为 0.0716912225，仅适用于本协议。它的留出帧 AUC 高于单帧 CLIP，区间 F1 只高 0.0080。18 段带目标动作的留出视频中，按已知帧均值在两条查询间选择的准确率，五种方法均为 50%。正常／异常输出需要加入可信的拒绝机制，尤其是“视频里有动作，查询的动作却没出现”的情况。三步均值和减竞争文本未给出稳定提升。早先同一 RTX 3090 上的 Avenue 纯 CLIP AUC 0.6245 高于 LaGoVAD 类别头 0.4906，KTH 在新的查询任务下排序相反。整体证据支持同时保留两条基线。 [既有 Avenue 和 UR Fall 对照](REAL_VIDEO_EVALUATION.md)

## X-CLIP 同数据对照

使用 Microsoft `xclip-base-patch32` 固定版本 `a2e27a78a2b5d802e894b8a1ef14f3a8ce490963`，模型 SHA-256 `abf286e8cdd0612761c3e42d3a55eca998382dfa67a04a0f3fdcdfa4f150cdbb`。51 段文件 SHA-256、人员组、区间和原帧数全部与 RTX 3090 上的 KTH 原对照核对一致。输入中心帧保持 4＋8k，八帧窗口原帧偏移为 −9、−6、−3、0、3、6、9、12，边界重复最近原帧，按发布预处理到 224×224。分别计算原文本 logit 与目标减最强竞争文本的 logit。参数与三条英文文本冻结。阈值只由同一开发组选择，定位评价复用同一共享实现。 [X-CLIP 发布模型](https://huggingface.co/microsoft/xclip-base-patch32/tree/a2e27a78a2b5d802e894b8a1ef14f3a8ce490963)

| 方法 | 开发 F1 | 留出 ROC-AUC | 留出 AP | 留出 Precision | 留出 Recall | 留出区间 F1 | 正确查询胜出 | 无目标误报 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| X-CLIP 八帧 | 0.5000 | 0.4641 | 0.3276 | 0.3139 | 0.9722 | 0.4746 | 10/18 | 36/36 |
| X-CLIP 八帧、竞争文本对照 | 0.5000 | 0.5201 | 0.3523 | 0.3364 | 1.0000 | 0.5035 | 10/18 | 36/36 |
| X-CLIP 同中心帧重复八次 | 0.5000 | 0.4709 | 0.3315 | 0.3333 | 1.0000 | 0.5000 | 12/18 | 36/36 |
| X-CLIP 同中心帧重复、竞争文本对照 | 0.5000 | 0.5319 | 0.3763 | 0.3349 | 1.0000 | 0.5017 | 10/18 | 36/36 |

对照只把八个时间位置换成同一中心帧，各自沿用相同的开发组选阈值规则。两组都用相同权重、人员、帧中心、文本和数值流程。八帧使竞争文本方案的区间 F1 只提高 0.0018，AUC/AP 下降。原 logit 方案的 F1 从 0.5000 降为 0.4746。四路无目标查询均 36/36 误报。这批静态背景的走跑数据未显示八帧窗口有稳定收益，X-CLIP 暂留作对照。LaGoVAD 开放查询头仍是按开发区间 F1 选出的起点，留出的 30/36 误报也要求先解决无目标判定。两次 CPU 运行各处理 2,812 个窗口，整轮分别为 426.79 秒和 425.15 秒。

比较条件记录在两个 JSON 摘要，原始视频、权重均在实验目录。使用本地 Windows CPU，Python 3.14.7、Torch 2.15.0+cpu、TorchMetrics 1.9.0、Transformers 4.57.6、PyAV 19.0.2，8 线程，batch 2。首次冒烟遇到 Transformers 处理器未提供 `pixel_values`，改用模型原配图像处理器后通过。在 CPU 上运行 51 段，两个实验均显式选择 CPU，与 RTX 3090 上的 LaGoVAD 耗时不可直接比较。 [X-CLIP 八帧结果](evidence/kth-xclip-20261126-summary.json) [单帧重复消融](evidence/kth-xclip-repeated-20261126-summary.json)

~~~bash
hf download microsoft/xclip-base-patch32 \
  --revision a2e27a78a2b5d802e894b8a1ef14f3a8ce490963 --local-dir "$XCLIP_WEIGHTS" \
  --include 'model.safetensors' '*config.json' '*token*.json' 'vocab.json' 'merges.txt'
python -u "$project/cloud/kth_xclip.py" "$KTH_DATA" \
  "$project/reports/evidence/kth-query-20261126-summary.json" "$XCLIP_WEIGHTS" "$XCLIP_RUN" \
  --device cpu --threads 8 --batch-size 2
python -u "$project/cloud/kth_xclip.py" "$KTH_DATA" \
  "$project/reports/evidence/kth-query-20261126-summary.json" "$XCLIP_WEIGHTS" "$XCLIP_REPEAT_RUN" \
  --device cpu --threads 8 --batch-size 2 --repeat-center
~~~

## 候选与采用条件

| 候选 | 对 C 题的用途 | 当前证据与限制 |
| --- | --- | --- |
| 单帧 CLIP ViT-B/16 | 成本较低的可解释文本相似度基线 | 已在 Avenue、KTH 测过。相近动作误报高。 |
| LaGoVAD 类别头、开放查询头 | 分别提供通用异常候选、查询定位候选 | 类别头的 290 段 UCF 官方成绩已验证。开放查询头在 KTH 的误报仍高。两路输出应分别保留。 |
| VadCLIP | 采用弱视频标签训练的 UCF 类别异常检测对照 | 发布方的 OneDrive 权重下载导向 Microsoft 登录，另列百度盘入口。未取得、加载或评估权重。官方 A 分支为 sigmoid，B 分支用 1 减正常类 softmax，分数重复 16 次再对作者帧真值评估。先获得原权重与完整特征配方，才做同批视频对照。 [发布仓库](https://github.com/nwpu-zxr/VadCLIP) [UCF 评估源码](https://github.com/nwpu-zxr/VadCLIP/blob/main/src/ucf_test.py) |
| Microsoft X-CLIP ViT-B/32 | 以 8 帧窗口提供动作语义匹配 | 公开权重基于 Kinetics-400 动作监督。已完成 KTH 八帧与中心帧重复对照，未见稳定窗口收益。 [作者实现](https://github.com/microsoft/VideoX/tree/master/X-CLIP) [发布模型](https://huggingface.co/microsoft/xclip-base-patch32) |
| Alert-CLIP | 异常表征方向的文献候选 | 已找到论文和作者公开的标注仓库，未核验可复跑权重。 [CVPR 论文](https://openaccess.thecvf.com/content/CVPR2026/html/Zhu_Alert-CLIP_Abnormality-aware_Latent-Enhanced_Representation_Tuning_of_CLIP_for_Video_Anomaly_Detection_CVPR_2026_paper.html) [发布仓库](https://github.com/ClarkZhu216/Alert-CLIP_dataset) |

UBnormal 有明确分开的异常类别和模拟场景，发布仓库列 CC BY-NC-ND 4.0 及 Google Drive 数据入口。本轮未核实小范围直接下载，未拉取整包。KTH 提供人员隔离、最小传输量和可量化的查询对照。 [UBnormal 发布仓库](https://github.com/lilygeorgescu/UBnormal)

## 比赛开发协议

现有实现可以读视频和文本查询，进行多帧匹配并输出零基闭区间。原赛题材料尚未从当前项目或共享记录核实，允许的输入格式、查询语言、交付格式、起止帧约定和正式评分仍待逐条对照。历史 40+75 没有原视频和来源清单，暂作历史记录。 [代码与旧结果诊断](COMPETITION_BASELINE.md)

暂以 **LaGoVAD 开放查询头为定位基线，单帧 CLIP 为对照**。LaGoVAD 类别分只保留为辅助信号，文本分独立衡量普通动作或异常动作是否符合查询。下一轮用有明确使用许可和帧标注的比赛场景开发样本，让同一视频配对正确查询、语义接近的错误查询、普通动作与无目标查询。按原素材来源分组，先选择固定方法和阈值，再一次运行独立留出。报告区间 F1、无目标误报率、正确查询胜出率和延迟。用有足够样本的视频分组置信区间判断变化。优先测拒绝门控，再做异常分和文本分融合；在开发失败时回退。UCF 官方结果与阈值保持冻结。

## 复跑

在现有云端环境中，安装和权重路径沿用 [正式复现](UCF_OFFICIAL_RESULTS.md)。工作目录在比赛仓库外。首次运行 KTH 制备按成员读取，无须下载整个 ZIP。

~~~bash
base=/root/autodl-tmp
project=$base/C-track-LaGoVAD
export PATH="$base/envs/lagovad-cu124/bin:$PATH"
export LAGOVAD_OFFICIAL_ROOT="$base/LaGoVAD-official-reproduction"
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1
python -u "$project/cloud/kth_stage.py" "$KTH_DATA"
python -u "$project/cloud/kth_query_control.py" "$KTH_DATA" "$KTH_RUN"
~~~

[实际阈值、统计与逐段摘要](evidence/kth-query-20261126-summary.json)。视频、裁剪帧和权重留在数据路径。
