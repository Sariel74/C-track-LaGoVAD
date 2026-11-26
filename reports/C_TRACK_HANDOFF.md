# 电信杯 C 题第二阶段 · Codex 工作交接

2026-11-26，北京时间。可直接把本文或附带 ZIP 交给接手的 Codex。

> 请接管已经运行的 C 题第二阶段工作。先读本文件和 GitHub 研发分支的 `reports/HANDOFF.md`，检查当前进程和已有结果，复用下载、权重和分数缓存。用原赛题的逐帧 ROC-AUC 与五阈值 IoU-mF1 汇总。只在开发集选模型和阈值，冻结配置后读留出指标。原官方基线和已有记录均保留。先确认现有 AutoDL 状态与费用，再考虑是否提交新 GPU 作业。项目账面上限 ¥50，已有实例费率 ¥1.48/小时。

## 从哪里接手

- GitHub 私有仓库 `Sariel74/C-track-LaGoVAD`，当前分支 `exp/c-track-phase2-20261126`。旧分支 `exp/real-video-20261126` 保留 UCF 原版记录。阶段二首个提交 `71588a3574d294369506466be0ba538ec9365a73`。以研发分支最新 SHA 为准。 [研发分支](https://github.com/Sariel74/C-track-LaGoVAD/tree/exp/c-track-phase2-20261126) [GitHub 交接](https://github.com/Sariel74/C-track-LaGoVAD/blob/exp/c-track-phase2-20261126/reports/HANDOFF.md)
- Windows 项目 `D:/repositories/C_track_LaGoVAD`，已有虚拟环境 `.venv/Scripts/python.exe`。实际阶段二实验、视频、权重和完整输出在 `C:/Users/13288/Documents/Codex/LaGoVAD-phase2`。新账号同一台电脑时检查本地目录；换电脑时先确保新账号有私有仓库访问权限。ZIP 供离线了解代码和实测进展。
- 题面原件 `C:/Users/13288/OneDrive/Desktop/2026电信杯赛C题(1).docx`，SHA-256 `01c4366ef8991f47dc4cb1deee05475429d35d613e011bb5159e6d983b566a39`。题面示例给帧号；现场格式尚待实物验证。已实现每个查询的全帧 AUC、每个 GT 独立找最大 IoU、0.1–0.5 五个 F1 及 `S=(AUC+mF1)/2`。
- 本轮使用 Windows CPU，Python 3.14.7、Torch 2.15.0+cpu、Transformers 4.57.6、PyAV 19.0.2。AutoDL 浏览器连接报 `Debugger unattached`，当前实例运行状态及账单无法复核。本轮没有提交新的付费作业。

## 已确认的结果

- UCF-Crime 原版 LaGoVAD 的 290 段正式 ROC-AUC **0.808343**、AP **0.264106**，与论文 0.8112 差 0.002857。全部记录已在旧分支。VadCLIP 的官方视频名单相同，仍缺作者权重和数值对齐所需的逐段特征长度，暂无实测。
- UR Fall 首轮用 10 段真实录制视频，4 段独立序列留出。官方 LaGoVAD 查询分支 S **0.9933**，训练的多尺度融合 S **0.9983**。比较模型还包括 CLIP、八帧 X-CLIP、SigLIP 2。小规模室内结果暂无统计优势或竞赛泛化结论。
- UR Fall 11–14 新留出 7 段，相对背景校准只提高英文改写的 mF1（0.3333 → 0.6667），英文主句下降，中文 mF1 仍为 0。
- 中英文联合训练已在 8 段进一步留出视频测完（fall-15–18 和 adl-22–25）。中文主句 mF1 0 → 0.08，综合 S 0.4558 → 0.4984，4 个无目标查询误报仍 0。中文改写 mF1 仍 0，英文改写 S 降低。具体数字见 `reports/evidence/phase2-urfd-bilingual-summary.json`。仅说明中英文校准仍值得定向研究。
- ComplexVAD 已完成公开包里固定 **10 个**原始视频成员下载与 CRC 校验，组装 **13 段**自然街景实拍片段（另含 3 段无标注异常的同源上下文）。同源按视频分组，5 训练、3 开发、5 留出，滑板车只进入留出。查询由发布方对象轨迹生成，中英文是项目模板。15:22 确认全部 13 段推理、留出评估、冻结跨域对照和本地视频叠字已完成。 [MERL 公开数据及 CC BY-SA 许可](https://zenodo.org/records/15707073)

## 街景实测

多尺度融合头加滞回解码，街景留出 AUC 0.8288、AP 0.3303、mF1 0.2667、S 0.5477，原版 LaGoVAD S 0.2446。无目标误报 10/11 → 3/11。滑板车未见类 mF1 0.1333。冻结迁移到 7 段室内视频，英文主句 S 0.9172；中文定位仍为 0。只用于阶段二原型判断，主办方正式数据仍缺。GitHub 的报告和模型指向最新实测。

## 先检查这些文件

整个街景任务在阶段二实验目录。先确认下列结果文件是否已经产生，再决定是否续跑。

| 文件 | 用途 |
| --- | --- |
| `complex-run.log` | 逐段运行和帧数，首个失败会有错误 |
| `complex-pilot/manifest.json` | 13 段媒体哈希、帧号、类别和固定划分 |
| `complex-phase2-scores/` | 完成后有 13 个 `.npz`，已有的可复用 |
| `complex-phase2-comparison/summary.json` | 已锁定的开发选择与 5 个留出视频的指标 |
| `complex-phase2-comparison/locked.json` | 轻量学习参数和固定阈值 |
| `complex-to-urfd-frozen/summary.json` | 街景模型不调参推到室内 11–14 的对照，已完成 |
| `complex-skateboard-visual/` | 滑板例子的曲线和本地叠字演示，已完成 |
| `urfd-bilingual-complete/` | 已完成的独立中英文结果、指标和帧分数 |

同一电脑且没有现有进程在写入时，可按下列方式续跑。保持原 `extract_scores.py` 字节不变，它的文件 SHA 参与缓存验证。若最终结果目录已有半成品，用一个新结果目录。模型、标准化参数、提示词和测试划分均须记录。

~~~powershell
$project = 'D:/repositories/C_track_LaGoVAD'
$work = 'C:/Users/13288/Documents/Codex/LaGoVAD-phase2'
$py = "$project/.venv/Scripts/python.exe"
$xclip = 'C:/Users/13288/Documents/Codex/LaGoVAD-AutoDL-session/ucf-official-20261126/xclip-model'
$env:PYTHONPATH = $project
$env:HF_HUB_OFFLINE = '1'
Set-Location $work
& $py -u extract_scores.py complex-pilot complex-pilot/manifest.json $xclip siglip2-weights complex-phase2-scores --device cpu
& $py -u fit_compare.py complex-pilot/manifest.json complex-phase2-scores complex-phase2-comparison
& $py -u competition_metrics.py complex-phase2-comparison/predictions.jsonl complex-phase2-comparison/frame-scores.npz
~~~

结果确认后，首先补好 `reports/HANDOFF.md`、`EXPERIMENT_LOG.md` 和 `CHANGELOG.md`，并同步经检查的实验分支。完整视频、原始大权重、缓存、账号材料和原题文件保持在本地或原获准存储。下一项实验优先验证新摄像机和完全不同的异常种类，同时加入存在其他异常却不命中当前查询的负例。主办方实际数据尚未取得，当前没有正式比赛成绩。

中文原句、自动英译和预写英文参考已在同一锁定模型上核验。自动英译恢复了室内定位，街景误报增加并出现对象误译。 [中文对照](TRANSLATION_ABLATION.md)
