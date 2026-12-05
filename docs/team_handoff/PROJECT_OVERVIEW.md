# 电信杯 C 题项目总览

## 这个程序做什么

输入一段视频和一句中文或英文，例如「检测有人跌倒在地并且没有立刻起身」。系统先给每个时间位置打分，再判断有没有符合描述的行为，输出可能发生的起止时间。如果分数不足，输出空区间。程序还能给出逐帧得分和不同模型各自的判断，便于检查错报和漏报。

赛题要求将视频和具体查询配对，提供连续帧分数和区间首尾帧。顶层指标包含全量帧 ROC-AUC 和多档 IoU 下的区间 mF1。IoU 是预测区间与真实区间的重叠长度除以并集长度。项目用自己整理的公开样本检查机制，主办方最终测试文件、提交格式与程序输出的换算仍需现场核对。 [赛题与数据核对](../../reports/DATASET_MANIFEST.md) · [评分代码](../../phase2/competition_metrics.py)

## 默认流程

1. **视频供给画面和时间。** PyAV 解码 RGB 与原始时间戳，从零基第 4 帧开始每隔 8 帧取一个中心。X-CLIP 在中心附近读取八帧，CLIP 和 SigLIP 2 对采样画面提取信息。
2. **查询指定要找的动作。** 默认保持中文或英文原句。模型分别打分，例如「某人跌倒」与「某人正坐着」在同段视频上可以得到不同曲线。中文直译、规范后翻译和中英双路是可选对照。
3. **异常检测与语义匹配提供各自线索。** LaGoVAD 给出异常先验和查询相关分数，CLIP、X-CLIP、SigLIP 2 补充图文或多帧证据。第五阶段冻结多尺度融合把已锁定的得分规则应用到这些曲线上。
4. **时序定位输出区间。** 高阈值负责启动区间，低阈值负责延续，短缺口和最短长度按既有设置处理，这就是滞回。区间以零基半开帧号与相对首帧秒数同时返回。连续分数另存 CSV。 [统一入口](../../final_delivery/infer.py) · [原始打分](../../phase2/extract_scores.py) · [融合与区间](../../final_delivery/fusion.py)

| 模型 | 在工程里的作用 | 默认调用 |
| --- | --- | --- |
| LaGoVAD + CLIP ViT-B/16 | CLIP 提供外观特征和图文匹配，LaGoVAD 结合时间上下文给出固定异常先验与查询线索 | 是 |
| X-CLIP ViT-B/32 | 用八帧视频片段与查询匹配，补充连续动作线索 | 是 |
| SigLIP 2 B/16-224 | 补充画面与中文、英文描述的匹配分 | 是 |
| Marian zh-en | 本地翻译中文，支持直译、规范后翻译和双路 | 可选 |
| QD-DETR、UniVTG | 按查询提出秒级窗口，组合实验中可用于补充、重排和去重 | 可选 |
| 第三、四期轻量头及 Moment-DETR | 用于高维特征、跨注意力或时间定位的对照，结果见历史 | 实验入口 |

## 当前可交付程度

- 本地 Windows CPU 已有真实视频运行记录。默认走 [统一入口](../../final_delivery/infer.py)，使用 `--strategy frozen --mode raw`，可接收新视频和自然语言查询并返回 `result.json` 与 `scores.csv`。`category` 来自调用者提供的标签或查询原文，比赛提交前需按官方类别规则映射。
- 当前保留**第五阶段冻结多尺度融合＋滞回**。街景英文诊断集综合分 S 为 .5477、mF1 .2667，无目标查询误报 3/11。新加权策略改善了室内中文的部分指标，但在街景英文的 mF1 降到 .0667。Avenue 六个短事件仍未命中。
- UCF-Crime 290 段原版复现已完成，ROC-AUC 80.834335%。这是作者数据与协议的复现，比赛查询定位应看 Avenue、UR Fall、ComplexVAD 各自的记录。三个诊断集已有多轮分析历史，新机位独立验收仍待做。 [真实入口记录](../../optimization/evidence/live.json) · [最新原始指标](../../optimization/evidence/results.json) · [UCF 复现](../../reports/UCF_OFFICIAL_RESULTS.md)

## 看代码和文档的顺序

| 顺序 | 去哪里 | 看什么 |
| --- | --- | --- |
| 1 | [运行指南](REPRODUCTION_GUIDE.md) | 用队友自己的视频验证入口、权重和输出 |
| 2 | [实验沿革](EXPERIMENT_HISTORY.md) | 哪些方案值得留，哪些结果只是局部收益 |
| 3 | [下一步任务](NEXT_STEPS.md) | 接手先做什么、改哪些文件、如何验收 |
| 4 | [推理](../../final_delivery/infer.py) · [冻结参数](../../phase5/evidence/lock.json) · [交付参数](../../final_delivery/evidence/lock.json) | 跟踪查询、分数、阈值和输出 |
| 5 | [优化版](../../optimization/optimize.py) · [评分](../../phase2/competition_metrics.py) · [数据清单说明](../../reports/DATASET_MANIFEST.md) | 做同数据、同查询、同口径的改动和比较 |
| 6 | [阶段索引](../../reports/EXPERIMENT_LOG.md) · [维护者交接](../../reports/HANDOFF.md) · [根目录旧流程](../../RUN.md) | 查历史运行、作者复现与比赛适配的来源 |

`upstream/` 保存作者代码。根目录的 [lago.py](../../lago.py)、[encoder.py](../../encoder.py)、[infer.py](../../infer.py) 是早期适配路径。比赛目前从 `final_delivery/infer.py` 进入，作者 UCF 评估从 `cloud/` 下的独立流程进入。GitHub 内有代码、锁定配置、权重清单与脱敏结果。队友需按来源单独获取有权限使用的视频和模型文件，或从团队已有副本校验后复用。 [权重来源与 SHA-256](../../final_delivery/evidence/model_manifest.json) · [作者复现入口](../../cloud/run_ucf.sh)
